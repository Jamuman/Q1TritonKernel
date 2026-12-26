# SPDX-License-Identifier: Apache-2.0
"""_suffix_local_scan_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L74
Local source: upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L74 (commit 59e27f2)
Semantics: suffix 草稿局部扫描：对每个 (batch 行, block)，在请求自身历史 token_ids[req, :seq_len] 中，为 block 内每个候选结束位置 pos 统计其前 MAX_DEPTH 个 token 与请求末尾 token（从新到旧）的最长连续匹配 match_len，取 match_len*Lp1+pos 的最大值（长匹配优先，同长取靠后位置）写入 int64 scratch[b, blk]；block 起点 >= seq_len 时写 0，num_sampled==0 时全为 0。
Generalization: seq_len 含尾部 block（37/12/1）、64/20 与 100/7/7；MAX_DEPTH=4/8/3（含非 2 的幂）；BLOCK=16/64/32；num_sampled=0 分支；非恒等 idx_mapping 与带行步长的 token_ids；重复模式历史产生多次匹配。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 启动参数与上游 propose 一致（grid=(B, n_blocks)，Lp1=max_model_len+1，num_warps=4），为控制运行时间用较小的 max_model_len（48/64/128）与 BLOCK。输出为整数打包值，精确比较。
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
# ----- upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L73-L119 -----
@triton.jit
def _suffix_local_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32  [B]  batch_idx -> req_state_idx
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]  (output)
    scratch_stride,
    Lp1,  # int64 packing radix (> any position)
    MAX_DEPTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per (request, block): best (match_len, end_pos) packed into one int64.

    end_pos is the exclusive end of an earlier occurrence of the request's
    suffix in its own history; the draft continues from end_pos. Longer
    matches win, then later positions.
    """
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    row = token_ids_ptr + req * token_ids_stride

    scratch_off = b * scratch_stride + blk
    # Blocks past the last candidate (an occurrence must leave a token).
    if blk * BLOCK >= seq_len:
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    pos = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = (pos >= 1) & (pos < seq_len) & (num_sampled > 0)
    match_len = tl.zeros([BLOCK], dtype=tl.int64)
    for t in range(MAX_DEPTH):
        # Request token t back from its end (newest first).
        tail_pos = seq_len - 1 - t
        tail_tok = tl.load(row + tail_pos, mask=tail_pos >= 0, other=-2)
        src_pos = pos - 1 - t
        ok = active & (src_pos >= 0) & (tail_pos >= 0)
        tok = tl.load(row + src_pos, mask=ok, other=-1)
        active = ok & (tok == tail_tok)
        match_len += active.to(tl.int64)

    score = tl.where(match_len > 0, match_len * Lp1 + pos, 0)
    tl.store(scratch_ptr + scratch_off, tl.max(score, axis=0))



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch_local_scan(token_ids, idx_mapping, total_len, num_sampled, max_model_len, max_depth, block):
    """上游 propose 的启动逻辑：grid=(B, n_blocks)，Lp1=max_model_len+1。"""
    batch = idx_mapping.shape[0]
    n_blocks = triton.cdiv(max_model_len, block)
    scratch = torch.empty((batch, n_blocks), dtype=torch.int64, device=token_ids.device)
    _suffix_local_scan_kernel[(batch, n_blocks)](
        token_ids,
        token_ids.stride(0),
        idx_mapping,
        total_len,
        num_sampled,
        scratch,
        scratch.stride(0),
        max_model_len + 1,
        MAX_DEPTH=max_depth,
        BLOCK=block,
        num_warps=4,
    )
    return scratch


def _golden_scan(token_ids, idx_mapping, total_len, num_sampled, max_model_len, max_depth, block):
    """每个候选结束位置 pos 的最长后缀匹配（长优先、同长取靠后位置），按 block 取最大值。"""
    batch, lp1 = len(idx_mapping), max_model_len + 1
    scores = torch.zeros((batch, triton.cdiv(max_model_len, block) * block), dtype=torch.int64)
    for b, req in enumerate(idx_mapping.tolist()):
        seq = token_ids[req, : int(total_len[req])].tolist()
        for pos in range(1, len(seq)):
            match = 0
            for t in range(max_depth):
                if pos - 1 - t < 0 or len(seq) - 1 - t < 0 or seq[pos - 1 - t] != seq[len(seq) - 1 - t]:
                    break
                match += 1
            if match > 0 and int(num_sampled[b]) > 0:
                scores[b, pos] = match * lp1 + pos
    return scores.view(batch, triton.cdiv(max_model_len, block), block).amax(dim=2)


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(([37, 12, 1], 48, 4, 16, [2, 0, 1], [2, 1, 3]), id="tail_block_depth4"),
        pytest.param(([64, 20], 64, 8, 64, [0, 1], [0, 1]), id="block64_depth8_zero_sampled"),
        pytest.param(([100, 7, 7], 128, 3, 32, [1, 2, 0], [2, 2, 2]), id="nonpow2_depth3_block32"),
    ],
)
def test_suffix_local_scan_kernel(case):
    seq_lens, max_model_len, max_depth, block, idx_map, num_sampled = case
    gen = torch.Generator().manual_seed(258)
    token_ids = torch.randint(0, 8, (len(seq_lens), max_model_len + 5), dtype=torch.int32, generator=gen)
    token_ids[len(seq_lens) - 1, :7] = torch.tensor([1, 2, 1, 2, 1, 2, 1], dtype=torch.int32)
    total_len = torch.tensor(seq_lens, dtype=torch.int32)
    idx_mapping = torch.tensor(idx_map, dtype=torch.int32)
    sampled = torch.tensor(num_sampled, dtype=torch.int32)
    expected = _golden_scan(token_ids, idx_mapping, total_len, sampled, max_model_len, max_depth, block)
    dev = torch.device(DEVICE)
    actual = _launch_local_scan(
        token_ids.to(dev), idx_mapping.to(dev), total_len.to(dev), sampled.to(dev),
        max_model_len, max_depth, block,
    )
    _sync()
    assert actual.shape == expected.shape and actual.dtype == torch.int64
    assert torch.equal(actual.cpu(), expected)
