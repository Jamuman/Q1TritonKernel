# SPDX-License-Identifier: Apache-2.0
"""moe_router_topk 的泛化性精度测试。

Source: https://github.com/XPU-Forces/mojo_opset/pull/576
Local source: upstream_repos/mojo_opset_prs/pr576_mojo_opset_kernels_npu_a2_triton_moe_router_topk.py#L21 (commit mojo_opset PR 576 head (snapshot pr576_*); helper from main fb0ff78)
Semantics: Per row of router_logits [num_tokens, num_experts] (bf16/fp16): fp32 softmax over num_experts, select the top_k largest probabilities (ties: descending value, ascending index), renormalize the selected probabilities to sum 1 in fp32, cast back to the logits dtype. Returns (topk_weights [num_tokens, top_k] in logits dtype, topk_indices [num_tokens, top_k] in indices_type int32/int64). Rows may be strided (unit column stride); num_rows == 0 returns empty tensors without a launch.
Generalization: 4 variants: (5,100,k10) bf16 + int64 indices = non-pow2 expert tail (BLOCK_E=128); (33,512,k10) bf16 row-strided view (stride 528) = multi-row tile with a row tail; (7,16,k16) fp16 with exact tie groups = top_k == num_experts runtime loop over 16 iterations and tie contract; (4,1,k1) bf16 = minimum BLOCK_E/BLOCK_K. Indices compared exactly; weights via assert_close; empty-batch branch checked.
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: Only the A2 (910B) kernel _moe_router_topk_kernel and its launcher (_rows_per_block, _moe_router_topk_impl) are sliced; the A5 file defines a same-named kernel so it is not included. No autotune. libentry (triton.runtime.libentry, no-op fallback) and get_num_cores (num_vectorcore device property) are sliced from the main-branch helper _npu_triton_utils.py: Ascend-specific Triton features (persistent grid sized by vector cores). The torch.library.custom_op wrapper is not needed and not copied. The snapshot kernel line with a stray comment fragment is kept verbatim. Golden is an independent torch implementation (fp32 softmax + iterative argmax with first-occurrence ties + fp32 renormalization), not the upstream torch file. Tolerances: bf16 rtol=atol=5e-3 and fp16 rtol=atol=1e-3 (tighter than the defaults) because all math is fp32 and the output error is dominated by the final bf16/fp16 cast. Not run locally: no accelerator.
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
from functools import lru_cache

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/mojo_opset/mojo_opset/kernels/_npu_triton_utils.py#L14-L22 -----
try:
    from triton.runtime.libentry import libentry
except ImportError:

    def libentry():
        """No-op fallback when triton.runtime.libentry is unavailable."""
        def _decorator(fn):
            return fn



# ----- upstream_repos/mojo_opset/mojo_opset/kernels/_npu_triton_utils.py#L29-L37 -----
@lru_cache(maxsize=1)
@torch.compiler.assume_constant_result
def get_num_cores(op_type="vector"):
    assert op_type in ["vector", "cube", "mix"], f"op_type {op_type} must in ['vector', 'cube', 'mix']."
    return (
        triton.runtime.driver.active.utils.get_device_properties("npu")["num_vectorcore"]
        if op_type == "vector"
        else triton.runtime.driver.active.utils.get_device_properties("npu")["num_aicore"]
    )


# ----- upstream_repos/mojo_opset_prs/pr576_mojo_opset_kernels_npu_a2_triton_moe_router_topk.py#L21-L54 -----
@libentry()
@triton.jit
def _moe_router_topk_kernel(logits_ptr, stride_row, weights_ptr, stride_w, indices_ptr, stride_i,
                            num_rows, num_experts, top_k, R: tl.constexpr, BLOCK_E: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_E)
    lmask = cols < num_experts
    kcols = tl.arange(0, BLOCK_K)
    for blk in range(pid, tl.cdiv(num_rows, R), nprog):
        rows = blk * R + tl.arange(0, R)
        rmask = rows < num_rows
                # (e.g. 65536 rows x 4096 experts), which wraps int32 addressing.
        x = tl.load(logits_ptr + rows[:, None] * stride_row + cols[None, :],
                    mask=rmask[:, None] & lmask[None, :], other=float("-inf")).to(tl.float32)
        m = tl.max(x, axis=1)
        e = tl.where(lmask[None, :], tl.exp(x - m[:, None]), 0.0)
        p = e / tl.sum(e, axis=1)[:, None]
        sel_v = tl.zeros([R, BLOCK_K], dtype=tl.float32)
        sel_i = tl.zeros([R, BLOCK_K], dtype=tl.int32)
        for k in range(top_k):
            v = tl.max(p, axis=1)
            i = tl.min(tl.where(p == v[:, None], cols[None, :], BLOCK_E), axis=1)
            sel_v = tl.where(kcols[None, :] == k, v[:, None], sel_v)
            sel_i = tl.where(kcols[None, :] == k, i[:, None], sel_i)
            p = tl.where(cols[None, :] == i[:, None], float("-inf"), p)
        s = tl.sum(sel_v, axis=1)
        kmask = kcols < top_k
        tl.store(weights_ptr + rows[:, None] * stride_w + kcols[None, :],
                 (sel_v / s[:, None]).to(weights_ptr.dtype.element_ty),
                 mask=rmask[:, None] & kmask[None, :])
        tl.store(indices_ptr + rows[:, None] * stride_i + kcols[None, :],
                 sel_i.to(indices_ptr.dtype.element_ty), mask=rmask[:, None] & kmask[None, :])


# ----- upstream_repos/mojo_opset_prs/pr576_mojo_opset_kernels_npu_a2_triton_moe_router_topk.py#L57-L92 -----
def _rows_per_block(block_e, block_k, indices_type, num_rows, cores):
    # UB budget: 3 * BLOCK_E + 2 * BLOCK_K fp32 values per row, multi-buffered by the compiler; stay <= 110 KiB.
    per_row = 3 * block_e * 4 + 2 * block_k * 4
    r_max = 1
    for r in (16, 8, 4, 2, 1):
        if r * per_row <= 110 * 1024:
            r_max = r
            break
    # int64 indices add an int64 cast tile to the working set: cap R there
    if indices_type == torch.int64:
        r_max = min(r_max, 8)
    r = 1
    while r < r_max and r * cores < num_rows:
        r *= 2
    return r


def _moe_router_topk_impl(router_logits: torch.Tensor, top_k: int, indices_type: torch.dtype):
    num_rows, num_experts = router_logits.shape
    weights = torch.empty(num_rows, top_k, dtype=router_logits.dtype, device=router_logits.device)
    indices = torch.empty(num_rows, top_k, dtype=indices_type, device=router_logits.device)
    if num_rows == 0:
        return weights, indices
    block_e = triton.next_power_of_2(num_experts)
    block_k = triton.next_power_of_2(top_k)
    cores = get_num_cores("vector")
    r = _rows_per_block(block_e, block_k, indices_type, num_rows, cores)
    grid = min((num_rows + r - 1) // r, cores)
    # The kernel indexes rows by stride_row, so a row-strided view launches directly; a
    # .contiguous() call here silently funnels every strided input through a re-pack copy.
    _moe_router_topk_kernel[(grid,)](
        router_logits, router_logits.stride(0), weights, weights.stride(0), indices, indices.stride(0),
        num_rows, num_experts, top_k,
        R=r, BLOCK_E=block_e, BLOCK_K=block_k,
    )
    return weights, indices



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _golden(logits: torch.Tensor, top_k: int, indices_type: torch.dtype):
    """Row-wise fp32 softmax; pick top_k by descending probability with ties broken by the
    smallest index (first occurrence of the max); renormalize the picks in fp32, cast back."""
    work = torch.softmax(logits.to(torch.float32), dim=-1).clone()
    num_rows = logits.shape[0]
    weights = torch.empty(num_rows, top_k, dtype=torch.float32)
    indices = torch.empty(num_rows, top_k, dtype=torch.int64)
    for k in range(top_k):
        pick = work.argmax(dim=-1)
        indices[:, k] = pick
        weights[:, k] = work.gather(1, pick.unsqueeze(1)).squeeze(1)
        work.scatter_(1, pick.unsqueeze(1), float("-inf"))
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(logits.dtype), indices.to(indices_type)


def _make_logits(num_tokens, num_experts, dtype, kind, generator):
    # "tied": only a few distinct values -> large exact tie groups (exact in bf16/fp16)
    if kind == "tied":
        base = torch.randint(0, 3, (num_tokens, num_experts), generator=generator).to(torch.float32)
    else:
        base = torch.randn(num_tokens, num_experts, generator=generator)
    return base.to(dtype)


def _run(logits, top_k, indices_type):
    weights, indices = _moe_router_topk_impl(logits, top_k, indices_type)
    torch.npu.synchronize()
    return weights.cpu(), indices.cpu()


# ===== launcher / PyTorch golden / 泛化性测试 =====

# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((5, 100, 10, torch.bfloat16, torch.int64, "randn"), id="t5_e100_k10_bf16_int64"),
        pytest.param((33, 512, 10, torch.bfloat16, torch.int32, "strided"), id="t33_e512_k10_bf16_strided"),
        pytest.param((7, 16, 16, torch.float16, torch.int32, "tied"), id="t7_e16_k16_fp16_tied"),
        pytest.param((4, 1, 1, torch.bfloat16, torch.int32, "randn"), id="t4_e1_k1_bf16"),
    ],
)
def test_moe_router_topk(case):
    num_tokens, num_experts, top_k, dtype, indices_type, kind = case
    logits = _make_logits(num_tokens, num_experts, dtype, kind, torch.Generator().manual_seed(17))
    if kind == "strided":
        # Row-strided view with unit column stride: launched directly with its real row stride.
        backing = torch.zeros(num_tokens, num_experts + 16, dtype=dtype)
        backing[:, :num_experts] = logits
        logits = backing[:, :num_experts]
    assert logits.stride(1) == 1 and 1 <= top_k <= num_experts
    logits_dev = logits.to(DEVICE)
    assert logits_dev.stride(0) == logits.stride(0)
    exp_weights, exp_indices = _golden(logits, top_k, indices_type)
    weights, indices = _run(logits_dev, top_k, indices_type)
    assert weights.shape == (num_tokens, top_k) and weights.dtype == dtype
    assert indices.shape == (num_tokens, top_k) and indices.dtype == indices_type
    assert torch.isfinite(weights.float()).all()
    # Indices are metadata: exact match, which also pins the tie contract (descending value,
    # ascending index).
    assert torch.equal(indices, exp_indices)
    rtol, atol = (1e-3, 1e-3) if dtype == torch.float16 else (5e-3, 5e-3)
    torch.testing.assert_close(weights.float(), exp_weights.float(), rtol=rtol, atol=atol)
    # Empty batch: the launcher returns empty outputs without launching the kernel.
    empty_w, empty_i = _moe_router_topk_impl(logits_dev[:0], top_k, indices_type)
    assert empty_w.shape == (0, top_k) and empty_w.dtype == dtype
    assert empty_i.shape == (0, top_k) and empty_i.dtype == indices_type
