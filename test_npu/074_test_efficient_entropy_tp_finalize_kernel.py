# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_tp_finalize_kernel 的泛化性精度测试。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L547
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L547 (commit 0e2a5c6)
Semantics: Unpacks the TP-reduced buffer reduced[m] = [g_accu, g_ent_b_sum, target logits (topk)]: accumulate[m] = g_accu, entropy_b[m] = g_ent_b_sum / g_accu, entropy[m] = log(g_accu) + global_max[m] - entropy_b[m], logprobs[m, q] = (t_logit[q] - global_max[m]) - log(g_accu). All inputs and outputs are fp32; called after all_reduce(SUM) in the TP branch of efficient_entropy_forward.
Generalization: 3 variants: topk = 1, 5 and 70 (two BLOCK_SIZE_Q=64 iterations); num_tokens = 1, 3, 70 (tail of BLOCK_SIZE_M=64); contiguous and row-strided reduced input; grid capped to one program so the tile loop iterates.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Kernel sliced verbatim; launcher reproduces the upstream prep_grid launch (BLOCK_SIZE_M=64, BLOCK_SIZE_Q default 64). The kernel uses only generic tl ops (no tl.dot or triton-ascend specific arguments), so device=any: on NPU the grid comes from torch.npu vector_core_num as upstream, on CUDA from the SM count. No autotune. entropy / entropy_b / logprobs use rtol=atol=1e-4; accumulate is compared exactly.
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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L572-L626 -----
@triton.jit(do_not_specialize=["topk"])
def efficient_entropy_tp_finalize_kernel(
    global_max_ptr,
    reduced_ptr,
    stride_reduced_m: tl.int64,
    stride_reduced_k,
    accumulate_ptr,
    entropy_b_ptr,
    entropy_ptr,
    logprobs_ptr,
    stride_logprobs_m: tl.int64,
    stride_logprobs_k,
    num_tokens,
    topk,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_Q: tl.constexpr = 64,
):
    """Unpack TP-reduced statistics and produce global logprobs, entropy, accumulate, entropy_b."""
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    num_tiles = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    offs_q_base = tl.arange(0, BLOCK_SIZE_Q)

    for tile_m in range(pid, num_tiles, num_programs):
        offs_m = tile_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        mask_m = offs_m < num_tokens
        offs_m_i64 = offs_m.to(tl.int64)

        g_max = tl.load(global_max_ptr + offs_m_i64, mask=mask_m, other=0.0)
        row_in = reduced_ptr + offs_m_i64 * stride_reduced_m
        g_accu = tl.load(row_in + 0 * stride_reduced_k, mask=mask_m, other=1.0)
        g_ent_b_sum = tl.load(row_in + 1 * stride_reduced_k, mask=mask_m, other=0.0)

        safe_accu = tl.where(mask_m, g_accu, 1.0)
        log_accu = tl.log(safe_accu)
        mean_logits = g_ent_b_sum / safe_accu
        entropy = log_accu + (g_max - mean_logits)

        tl.store(accumulate_ptr + offs_m_i64, g_accu, mask=mask_m)
        tl.store(entropy_b_ptr + offs_m_i64, mean_logits, mask=mask_m)
        tl.store(entropy_ptr + offs_m_i64, entropy, mask=mask_m)

        for q_start in range(0, topk, BLOCK_SIZE_Q):
            offs_q = q_start + offs_q_base
            mask_mq = mask_m[:, None] & (offs_q[None, :] < topk)
            t_logit = tl.load(
                row_in[:, None] + (offs_q[None, :] + 2) * stride_reduced_k,
                mask=mask_mq,
                other=0.0,
            )
            tl.store(
                logprobs_ptr + offs_m_i64[:, None] * stride_logprobs_m + offs_q[None, :] * stride_logprobs_k,
                (t_logit - g_max[:, None]) - log_accu[:, None],
                mask=mask_mq,
            )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 efficient_entropy_forward TP 分支的 finalize 启动逻辑）=====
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


def _run_tp_finalize(global_max, reduced, topk, grid_cap):
    """Launch efficient_entropy_tp_finalize_kernel as in efficient_entropy_forward.

    upstream: prep_grid = (min(cdiv(num_tokens, 64), num_vec_cores),); reduced is the all_reduce(SUM) result.
    """
    num_tokens = global_max.shape[0]
    dev = global_max.device
    accumulate = torch.empty((num_tokens,), device=dev, dtype=torch.float32)
    entropy_b = torch.empty_like(accumulate)
    entropy = torch.empty_like(accumulate)
    logprobs = torch.empty((num_tokens, topk), device=dev, dtype=torch.float32)
    grid = min(triton.cdiv(num_tokens, 64), _num_vec_cores(dev))
    if grid_cap is not None:
        grid = min(grid, grid_cap)
    efficient_entropy_tp_finalize_kernel[(grid,)](
        global_max,
        reduced,
        reduced.stride(0),
        reduced.stride(1),
        accumulate,
        entropy_b,
        entropy,
        logprobs,
        logprobs.stride(0),
        logprobs.stride(1),
        num_tokens,
        topk,
        BLOCK_SIZE_M=64,
    )
    return accumulate, entropy_b, entropy, logprobs


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _golden(global_max, reduced, topk):
    """log_accu = log(g_accu); entropy = log_accu + g_max - g_ent_b_sum / g_accu; logprobs = t_logit - g_max - log_accu."""
    accu = reduced[:, 0]
    log_accu = torch.log(accu)
    mean_logits = reduced[:, 1] / accu
    entropy = log_accu + (global_max - mean_logits)
    logprobs = (reduced[:, 2 : 2 + topk] - global_max[:, None]) - log_accu[:, None]
    return accu, mean_logits, entropy, logprobs


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(m=1, topk=1, pad=0, cap=None), id="topk1_tiny"),
        pytest.param(dict(m=70, topk=5, pad=0, cap=1), id="topk5_two_tiles_one_program"),
        pytest.param(dict(m=3, topk=70, pad=3, cap=None), id="topk70_strided_in"),
    ],
)
def test_efficient_entropy_tp_finalize_kernel(case):
    device = torch.device(DEVICE)
    torch.manual_seed(0)
    m, k = case["m"], case["topk"]
    g_max = (torch.randn(m) * 3.0).to(device)
    buf = torch.empty((m, k + 2 + case["pad"]), device=device, dtype=torch.float32)
    reduced = buf[:, : k + 2]
    reduced[:, 0] = (torch.rand(m) * 50.0 + 0.5).to(device)
    reduced[:, 1] = (torch.randn(m) * 2.0).to(device)
    reduced[:, 2:] = torch.randn(m, k, device=device) * 4.0
    outs = _run_tp_finalize(g_max, reduced, k, case["cap"])
    _sync()
    ref = _golden(g_max.cpu(), reduced.cpu(), k)
    for got, exp in zip(outs, ref):
        got = got.cpu()
        assert got.shape == exp.shape and got.dtype == torch.float32
        assert torch.isfinite(got).all()
    torch.testing.assert_close(outs[0].cpu(), ref[0], rtol=0, atol=0)
    for got, exp in zip(outs[1:], ref[1:]):
        torch.testing.assert_close(got.cpu(), exp, rtol=1e-4, atol=1e-4)
