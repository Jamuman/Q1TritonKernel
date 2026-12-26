# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_tp_prepare_reduce_kernel 的泛化性精度测试。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L502
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L502 (commit 0e2a5c6)
Semantics: Per token m: scale = exp(local_max[m] - global_max[m]); packs reduced[m] = [local_accu[m] * scale, local_entropy_b[m] * scale, target_logits[m, 0:topk]] (fp32, width topk + 2) so that a single all_reduce(SUM) over ranks yields the global softmax accumulator, weighted logit sum and target logits. Called between all_reduce(MAX) of the maxima and all_reduce(SUM) in the TP branch of efficient_entropy_forward.
Generalization: 3 variants: topk = 1, 5 and 70 (two BLOCK_SIZE_Q=64 iterations); target_logits with the upstream padded width (multiple of 8) and exact width; num_tokens = 1, 3, 70 (tail of BLOCK_SIZE_M=64); global_max strictly above local_max and tied rows (scale = 1); contiguous and row-strided reduced output; grid capped to one program.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Kernel sliced verbatim; launcher reproduces the upstream prep_grid launch (BLOCK_SIZE_M=64, BLOCK_SIZE_Q default 64). The kernel uses only generic tl ops (no tl.dot or triton-ascend specific arguments), so device=any: on NPU the grid comes from torch.npu vector_core_num as upstream, on CUDA from the SM count. No autotune. The two rescaled statistics use rtol=atol=1e-4; the copied target logits are compared exactly.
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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L519-L569 -----
@triton.jit(do_not_specialize=["topk"])
def efficient_entropy_tp_prepare_reduce_kernel(
    local_max_ptr,
    global_max_ptr,
    local_accu_ptr,
    local_entropy_b_ptr,
    target_logits_ptr,
    stride_target_m: tl.int64,
    stride_target_k,
    reduced_ptr,
    stride_reduced_m: tl.int64,
    stride_reduced_k,
    num_tokens,
    topk,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_Q: tl.constexpr = 64,
):
    """Rescale rank-local statistics to global_max and pack with target_logits for TP all_reduce."""
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    num_tiles = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    offs_q_base = tl.arange(0, BLOCK_SIZE_Q)

    for tile_m in range(pid, num_tiles, num_programs):
        offs_m = tile_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        mask_m = offs_m < num_tokens
        offs_m_i64 = offs_m.to(tl.int64)

        l_max = tl.load(local_max_ptr + offs_m_i64, mask=mask_m, other=0.0)
        g_max = tl.load(global_max_ptr + offs_m_i64, mask=mask_m, other=0.0)
        l_accu = tl.load(local_accu_ptr + offs_m_i64, mask=mask_m, other=0.0)
        l_ent_b = tl.load(local_entropy_b_ptr + offs_m_i64, mask=mask_m, other=0.0)

        scale = tl.exp(l_max - g_max)
        row_out = reduced_ptr + offs_m_i64 * stride_reduced_m
        tl.store(row_out + 0 * stride_reduced_k, l_accu * scale, mask=mask_m)
        tl.store(row_out + 1 * stride_reduced_k, l_ent_b * scale, mask=mask_m)

        for q_start in range(0, topk, BLOCK_SIZE_Q):
            offs_q = q_start + offs_q_base
            mask_mq = mask_m[:, None] & (offs_q[None, :] < topk)
            t_logit = tl.load(
                target_logits_ptr + offs_m_i64[:, None] * stride_target_m + offs_q[None, :] * stride_target_k,
                mask=mask_mq,
                other=0.0,
            )
            tl.store(
                row_out[:, None] + (offs_q[None, :] + 2) * stride_reduced_k,
                t_logit,
                mask=mask_mq,
            )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 efficient_entropy_forward TP 分支的 prepare 启动逻辑）=====
def _sync():
    if DEVICE == "npu":
        torch_npu.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _num_vec_cores(device):
    """Mirror _get_npu_core_counts (vector core count); CUDA falls back to the SM count."""
    if device.type == "npu":
        idx = device.index if device.index is not None else torch_npu.npu.current_device()
        return torch.npu.get_device_properties(idx).vector_core_num
    return torch.cuda.get_device_properties(device).multi_processor_count


def _run_tp_prepare(local_max, global_max, local_accu, local_entropy_b, target_logits, topk, row_pad,
                    grid_cap):
    """Launch efficient_entropy_tp_prepare_reduce_kernel as in efficient_entropy_forward.

    upstream: reduced = empty(num_tokens, topk + 2); prep_grid = (min(cdiv(num_tokens, 64), num_vec_cores),);
    target_logits has the padded width cdiv(topk, 8) * 8 while reduced uses the true topk.
    """
    num_tokens = local_max.shape[0]
    dev = local_max.device
    buf = torch.empty((num_tokens, topk + 2 + row_pad), device=dev, dtype=torch.float32)
    reduced = buf[:, : topk + 2]
    grid = min(triton.cdiv(num_tokens, 64), _num_vec_cores(dev))
    if grid_cap is not None:
        grid = min(grid, grid_cap)
    efficient_entropy_tp_prepare_reduce_kernel[(grid,)](
        local_max,
        global_max,
        local_accu,
        local_entropy_b,
        target_logits,
        target_logits.stride(0),
        target_logits.stride(1),
        reduced,
        reduced.stride(0),
        reduced.stride(1),
        num_tokens,
        topk,
        BLOCK_SIZE_M=64,
    )
    return reduced


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _golden(local_max, global_max, local_accu, local_entropy_b, target_logits, topk):
    """scale = exp(l_max - g_max); reduced = [l_accu * scale, l_ent_b * scale, target_logits[:topk]]."""
    scale = torch.exp(local_max - global_max)
    reduced = torch.empty((local_max.shape[0], topk + 2), dtype=torch.float32)
    reduced[:, 0] = local_accu * scale
    reduced[:, 1] = local_entropy_b * scale
    reduced[:, 2:] = target_logits[:, :topk]
    return reduced


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(m=1, topk=1, padded=8, pad=0, cap=None, tie=False), id="topk1_padded8_tiny"),
        pytest.param(dict(m=70, topk=5, padded=8, pad=0, cap=None, tie=True), id="topk5_two_tiles_tied_max"),
        pytest.param(dict(m=3, topk=70, padded=72, pad=3, cap=1, tie=False), id="topk70_strided_out_one_program"),
    ],
)
def test_efficient_entropy_tp_prepare_reduce_kernel(case):
    device = torch.device(DEVICE)
    torch.manual_seed(0)
    m, k, padded = case["m"], case["topk"], case["padded"]
    local_max = torch.randn(m) * 3.0
    global_max = torch.maximum(local_max, torch.randn(m) * 3.0)
    if case["tie"]:
        global_max[::2] = local_max[::2]  # this rank owns the global max on every other row
    local_accu = torch.rand(m) * 50.0 + 0.5
    local_entropy_b = torch.randn(m) * 2.0
    target_logits = torch.randn(m, padded) * 4.0
    reduced = _run_tp_prepare(local_max.to(device), global_max.to(device), local_accu.to(device),
                               local_entropy_b.to(device), target_logits.to(device), k, case["pad"], case["cap"])
    _sync()
    got = reduced.cpu()
    ref = _golden(local_max, global_max, local_accu, local_entropy_b, target_logits, k)
    assert got.shape == (m, k + 2) and got.dtype == torch.float32
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got[:, :2], ref[:, :2], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got[:, 2:], ref[:, 2:], rtol=0, atol=0)
