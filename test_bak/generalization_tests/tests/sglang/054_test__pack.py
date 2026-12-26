# SPDX-License-Identifier: Apache-2.0
"""_pack 的泛化性精度测试。

Source: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py#L195
Local source: upstream_repos/sglang/python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py#L195 (commit 28bf1376)
Semantics: MiniMax-Indexer 候选打包 helper：score(fp32, NaN 视为 -inf) 按 ROCm TopKTrait::pack_score_id 的 fp32 全序转成保序 32 位整数（负数取反、非负数置最高位），左移 16 位后与 (65535-block) 拼成 int64 key；valid 为假时输出 0。
Generalization: 元素数 37/33（尾部 mask）与 64（2 的幂）；随机分数、+inf/-inf/NaN、-0.0/+0.0/次正规数；block id 覆盖 0 与 65535 边界；全部 valid 与全部无效两种分支。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: _pack 是被 _local_candidates 调用的 @triton.jit helper，不能单独启动，因此测试体内按 _local_candidates 的实参类型（fp32 score / int32 block / int1 valid）编写最小启动壳 _pack_launch 逐元素调用，被测函数本体逐行来自源码切片。输出为整数 key，精确比较。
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
# ----- upstream_repos/sglang/python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py#L194-L202 -----
@triton.jit
def _pack(score, block, valid):
    # Same fp32 total order as ROCm TopKTrait::pack_score_id. 16 ID bits
    # suffice for the supported <=16384 blocks; signed int64 top-k is safe.
    score = tl.where(score != score, float("-inf"), score)
    bits = score.to(tl.uint32, bitcast=True)
    ordered = tl.where(bits & 0x80000000 != 0, ~bits, bits | 0x80000000)
    key = (ordered.to(tl.int64) << 16) | (65535 - block).to(tl.int64)
    return tl.where(valid, key, 0)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
@triton.jit
def _pack_launch(Scores, Blocks, Valid, Keys, numel, BLOCK: tl.constexpr):
    """最小启动壳：_pack 是 jit helper，这里按 _local_candidates 的调用方式逐元素调用。"""
    off = tl.arange(0, BLOCK)
    mask = off < numel
    keys = _pack(
        tl.load(Scores + off, mask=mask, other=float("-inf")),
        tl.load(Blocks + off, mask=mask, other=0),
        tl.load(Valid + off, mask=mask, other=0) != 0,
    )
    tl.store(Keys + off, keys, mask=mask)


def _golden_pack(score, block, valid):
    """_pack 契约：NaN 视为 -inf，fp32 位模式转成保序 uint32，再与 (65535-block) 打包。"""
    score = torch.where(torch.isnan(score), torch.full_like(score, float("-inf")), score)
    bits = score.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = torch.where(
        bits & 0x80000000 != 0, (~bits) & 0xFFFFFFFF, bits | 0x80000000
    )
    key = (ordered << 16) | (65535 - block.to(torch.int64))
    return torch.where(valid, key, torch.zeros_like(key))


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=10)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((37, "mixed"), id="random_mixed_tail37"),
        pytest.param((64, "all_invalid"), id="all_invalid_pow2_64"),
        pytest.param((33, "boundaries"), id="block_id_boundaries"),
    ],
)
def test_pack(case):
    numel, mode = case
    gen = torch.Generator().manual_seed(254)
    score = torch.randn(numel, generator=gen) * 1000.0
    block = (torch.arange(numel, dtype=torch.int64) * 991) % 65536
    valid = torch.rand(numel, generator=gen) > 0.3
    score[0], score[1], score[2] = float("inf"), float("-inf"), float("nan")
    score[3], score[4], score[5] = -0.0, 0.0, 1e-40
    if mode == "all_invalid":
        valid[:] = False
    elif mode == "boundaries":
        block[::2], block[1::2] = 65535, 0
        score = torch.where(
            torch.arange(numel) % 3 == 0, torch.full_like(score, float("-inf")), score
        )
    expected = _golden_pack(score, block, valid)
    dev = torch.device(DEVICE)
    keys = torch.empty(numel, dtype=torch.int64, device=dev)
    _pack_launch[(1,)](
        score.to(dev),
        block.to(torch.int32).to(dev),
        valid.to(torch.int32).to(dev),
        keys,
        numel,
        BLOCK=triton.next_power_of_2(numel),
        num_warps=4,
    )
    _sync()
    actual = keys.cpu()
    assert actual.shape == (numel,) and actual.dtype == torch.int64
    assert torch.equal(actual, expected)
