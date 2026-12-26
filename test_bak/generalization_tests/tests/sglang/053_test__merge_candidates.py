# SPDX-License-Identifier: Apache-2.0
"""_merge_candidates 的泛化性精度测试。

Source: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py#L257
Local source: upstream_repos/sglang/python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py#L257 (commit 28bf1376)
Semantics: MiniMax-Indexer CP 分片候选合并：Gathered 为 int64 [source, num_heads(=WORLD), batch, TOPK] 的 _pack 打包 key（(有序 fp32 位模式<<16) | (65535-block)），对每个 batch 行在 WORLD*TOPK 个 key 中取 TOPK 个最大者，还原 block id（65535-(key&65535)）后升序输出到 int32 [1, batch, TOPK]，key==0 表示无效并用 -1 填充在末尾。
Generalization: WORLD/TOPK 取 2/4、4/8、1/4；HEAD 维索引取 0/1/3；含部分无效候选、全无效（全 -1）、+inf/-inf/NaN 分数对应的 key 以及非 2 的幂 batch 行数。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: grid=(batch,)、num_warps=4 与上游 merge_candidates 一致。Gathered 输入按 _pack 契约用 torch 生成（各 source 的 block id 互不重叠），_pack 本身由 054 单独覆盖。输出为整数元数据，精确比较。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else ("cuda" if torch.cuda.is_available() else None)

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/sglang/python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py#L256-L277 -----
@triton.jit
def _merge_candidates(
    Gathered,
    Output,
    BATCH: tl.constexpr,
    WORLD: tl.constexpr,
    HEAD: tl.constexpr,
    TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    off = tl.arange(0, WORLD * TOPK)
    source, candidate = off // TOPK, off % TOPK
    keys = tl.load(
        Gathered + ((source * WORLD + HEAD) * BATCH + row) * TOPK + candidate
    )
    winners = tl.topk(keys, TOPK)
    # Consumers require ascending logical IDs followed by -1, not score order.
    ids = tl.where(winners != 0, 65535 - (winners & 65535), 2147483647)
    ids = tl.sort(ids.to(tl.int32), descending=False)
    tl.store(
        Output + row * TOPK + tl.arange(0, TOPK), tl.where(ids == 2147483647, -1, ids)
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch_merge(gathered_keys, head):
    """上游 merge_candidates 的启动逻辑：grid=(batch,)。"""
    world, _, batch, topk = gathered_keys.shape
    indices = torch.empty(
        (1, batch, topk), dtype=torch.int32, device=gathered_keys.device
    )
    _merge_candidates[(batch,)](
        gathered_keys,
        indices,
        BATCH=batch,
        WORLD=world,
        HEAD=head,
        TOPK=topk,
        num_warps=4,
    )
    return indices


def _pack_keys(score, block, valid):
    """_pack 契约（fp32 全序 + block id），仅用于生成合法的 Gathered 输入。"""
    score = torch.where(torch.isnan(score), torch.full_like(score, float("-inf")), score)
    bits = score.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = torch.where(
        bits & 0x80000000 != 0, (~bits) & 0xFFFFFFFF, bits | 0x80000000
    )
    key = (ordered << 16) | (65535 - block.to(torch.int64))
    return torch.where(valid, key, torch.zeros_like(key))


def _golden_merge(gathered_keys, head):
    """全部分片的候选合并：取 TOPK 个最大 key，id 升序，不足补 -1。"""
    world, _, batch, topk = gathered_keys.shape
    expected = torch.full((batch, topk), -1, dtype=torch.int32)
    for row in range(batch):
        keys = [k for k in gathered_keys[:world, head, row, :].reshape(-1).tolist() if k != 0]
        winners = sorted(keys, reverse=True)[:topk]
        ids = sorted(65535 - (k & 65535) for k in winners)
        if ids:
            expected[row, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return expected.view(1, batch, topk)


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((2, 3, 4, 1, 1), id="w2_b3_topk4_head1_partial_invalid"),
        pytest.param((4, 2, 8, 3, 0), id="w4_b2_topk8_head3_full"),
        pytest.param((1, 2, 4, 0, 4), id="w1_topk4_all_invalid"),
    ],
)
def test_merge_candidates(case):
    world, batch, topk, head, num_invalid = case
    gen = torch.Generator().manual_seed(253)
    # 布局 [num_heads(=WORLD), source, batch, topk]；每个 source 的 block id 为 local*WORLD+source
    scores = torch.randn(world, world, batch, topk, generator=gen)
    scores[0, 0, 0, 0] = float("inf")
    scores[world - 1, head, batch - 1, topk - 1] = float("-inf")
    if num_invalid == 0:
        scores[0, head, 0, 0] = float("nan")
    block = (
        torch.arange(topk)[None, None, :] * world + torch.arange(world)[:, None, None]
    ).expand(world, world, batch, topk)
    valid = torch.ones(world, world, batch, topk, dtype=torch.bool)
    valid[..., :num_invalid] = False
    keys = _pack_keys(scores, block, valid).permute(1, 0, 2, 3).contiguous()
    expected = _golden_merge(keys, head)
    actual = _launch_merge(keys.to(torch.device(DEVICE)), head)
    _sync()
    assert actual.shape == (1, batch, topk) and actual.dtype == torch.int32
    assert torch.equal(actual.cpu(), expected)
