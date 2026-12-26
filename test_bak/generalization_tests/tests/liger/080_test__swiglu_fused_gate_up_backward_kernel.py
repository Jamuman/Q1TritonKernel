# SPDX-License-Identifier: Apache-2.0
"""_swiglu_fused_gate_up_backward_kernel 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py#L347
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/swiglu.py#L347 (commit b8acbbe)
Semantics: Gradient of the fused gate-up SwiGLU with respect to the fused [..., 2*ffn_size] input: one program per row recomputes sig = sigmoid(gate), silu = gate * sig from the saved input and writes d_gate = dc * (silu * (1 - sig) + sig) * up into columns [0, ffn_size) and d_up = dc * silu into columns [ffn_size, 2*ffn_size). Output has the input shape and dtype; with in_place the gradient overwrites y (all loads precede all stores within a row).
Generalization: 3 variants: fp16 [7,512] out-of-place (ffn 256 power-of-2, odd rows); bf16 [3,200] in-place (ffn 100, masked tail); fp32 3-D [2,5,390] in-place (ffn 195, masked tail).
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Launcher copies upstream swiglu_fused_gate_up_backward; the saved activation y and the incoming gradient dc are given directly instead of running the autograd Function. Tolerance fp32 1e-4, fp16 1e-2, bf16 5e-3 (output rounded once to the input dtype).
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
# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/utils.py#L29-L30 -----
def is_hip() -> bool:
    return torch.version.hip is not None


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/utils.py#L69-L86 -----
def calculate_settings(n):
    # reference: https://github.com/unslothai/unsloth/blob/fd753fed99ed5f10ef8a9b7139588d9de9ddecfb/unsloth/kernels/utils.py#L43

    MAX_FUSED_SIZE = 65536
    BLOCK_SIZE = triton.next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(
            f"Cannot launch Triton kernel since n = {n} exceeds the recommended Triton blocksize = {MAX_FUSED_SIZE}."
        )

    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32 if not is_hip() else 16
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/swiglu.py#L51-L53 -----
@triton.jit
def silu(x):
    return x * tl.sigmoid(x)


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/swiglu.py#L346-L372 -----
@triton.jit
def _swiglu_fused_gate_up_backward_kernel(
    dc_ptr, y_ptr, dy_ptr, in_stride, out_stride, ffn_size: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    program_id = tl.program_id(0).to(tl.int64)

    dc_ptr += program_id * out_stride
    y_ptr += program_id * in_stride
    dy_ptr += program_id * in_stride

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < ffn_size

    dc = tl.load(dc_ptr + col_offsets, mask=mask, other=0)
    gate = tl.load(y_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(y_ptr + ffn_size + col_offsets, mask=mask, other=0)

    # Recompute silu from saved input. When dy_ptr aliases y_ptr (in_place=True), all
    # loads precede all stores and each program owns one row, so aliasing is safe here.
    # Caller-level safety is enforced in swiglu_fused_gate_up_backward.
    sig = tl.sigmoid(gate)
    silu_gate = gate * sig
    d_gate = dc * (silu_gate * (1 - sig) + sig) * up
    d_up = dc * silu_gate

    tl.store(dy_ptr + col_offsets, d_gate, mask=mask)
    tl.store(dy_ptr + ffn_size + col_offsets, d_up, mask=mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _sync():
    getattr(torch, DEVICE).synchronize()


def _launch(y, dc, in_place):
    """Upstream swiglu_fused_gate_up_backward launch logic (dy aliases y when in_place)."""
    ori_shape = y.shape
    fused_size = ori_shape[-1]
    ffn_size = fused_size // 2
    y = y.view(-1, fused_size)
    dc = dc.view(-1, ffn_size)
    n_rows = dc.shape[0]
    dy = y if in_place else torch.empty_like(y)
    BLOCK_SIZE, num_warps = calculate_settings(ffn_size)
    _swiglu_fused_gate_up_backward_kernel[(n_rows,)](
        dc,
        y,
        dy,
        y.stride(-2),
        dc.stride(-2),
        ffn_size=ffn_size,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return dy.view(*ori_shape[:-1], fused_size)


def _golden(y, dc):
    """d_gate = dc * (silu(g) * (1 - sig) + sig) * up, d_up = dc * silu(g); concatenated."""
    ffn_size = y.shape[-1] // 2
    gate = y[..., :ffn_size].float()
    up = y[..., ffn_size:].float()
    d = dc.float()
    sig = torch.sigmoid(gate)
    silu_gate = gate * sig
    d_gate = d * (silu_gate * (1 - sig) + sig) * up
    d_up = d * silu_gate
    return torch.cat([d_gate, d_up], dim=-1).to(y.dtype)


# ===== 泛化性测试 =====
_TOL = {"float16": (1e-2, 1e-2), "bfloat16": (5e-3, 5e-3), "float32": (1e-4, 1e-4)}


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(((7, 512), "float16", False), id="fp16_ffn256_odd_rows"),
        pytest.param(((3, 200), "bfloat16", True), id="bf16_ffn100_tail_in_place"),
        pytest.param(((2, 5, 390), "float32", True), id="fp32_3d_ffn195_tail_in_place"),
    ],
)
def test_swiglu_fused_gate_up_backward_kernel(case):
    shape, dtype, in_place = case
    dev = torch.device(DEVICE)
    dt = getattr(torch, dtype)
    torch.manual_seed(1080)
    y = torch.randn(*shape, device=dev).to(dt)
    dc = torch.randn(*shape[:-1], shape[-1] // 2, device=dev).to(dt)
    ref = _golden(y, dc)
    act = _launch(y, dc, in_place)
    _sync()
    rtol, atol = _TOL[dtype]
    assert act.shape == shape and act.dtype == dt
    if in_place:
        assert act.data_ptr() == y.data_ptr()
    assert torch.isfinite(act).all()
    torch.testing.assert_close(act, ref, rtol=rtol, atol=atol)
