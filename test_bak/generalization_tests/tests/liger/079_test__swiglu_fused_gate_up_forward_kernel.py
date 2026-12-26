# SPDX-License-Identifier: Apache-2.0
"""_swiglu_fused_gate_up_forward_kernel 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py#L325
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/swiglu.py#L325 (commit b8acbbe)
Semantics: SwiGLU over a fused [..., 2*ffn_size] gate-up tensor: one program per row reads gate = y[..., :ffn_size] and up = y[..., ffn_size:] from the same buffer via a column offset, multiplies silu(gate) * up in fp32 and rounds once to the input dtype. Output shape [..., ffn_size]. Input trailing dim must be even; fp32/fp16/bf16 supported.
Generalization: 3 variants: fp16 [7,512] (ffn 256 power-of-2, odd row count); bf16 [3,200] (ffn 100, masked tail of BLOCK_SIZE=128); fp32 3-D [2,5,390] (ffn 195, masked tail).
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Launcher copies upstream swiglu_fused_gate_up_forward (calculate_settings from liger utils sliced verbatim). Tolerance fp32 1e-4, fp16 1e-2, bf16 5e-3 (output rounded once to the input dtype).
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


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/swiglu.py#L324-L343 -----
@triton.jit
def _swiglu_fused_gate_up_forward_kernel(
    y_ptr, c_ptr, in_stride, out_stride, ffn_size: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    program_id = tl.program_id(0).to(tl.int64)

    y_ptr += program_id * in_stride
    c_ptr += program_id * out_stride

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < ffn_size

    # Gate occupies columns [0, ffn_size), up occupies [ffn_size, 2 * ffn_size) of the same row.
    gate = tl.load(y_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(y_ptr + ffn_size + col_offsets, mask=mask, other=0)
    # Multiply in fp32 and round once, as Megatron's native and Transformer Engine SwiGLU do.
    # Rounding silu(gate) to bf16/fp16 first (the HF-parity rule of LigerSiLUMulFunction)
    # roughly doubles the forward error for low-precision activations.
    c = silu(gate) * up.to(tl.float32)
    tl.store(c_ptr + col_offsets, c.to(up.dtype), mask=mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _sync():
    getattr(torch, DEVICE).synchronize()


def _launch(y):
    """Upstream swiglu_fused_gate_up_forward launch logic."""
    ori_shape = y.shape
    fused_size = ori_shape[-1]
    if fused_size % 2 != 0:
        raise ValueError(f"fused gate-up input must have an even trailing dim; got {fused_size}.")
    ffn_size = fused_size // 2
    y = y.view(-1, fused_size)
    n_rows = y.shape[0]
    c = torch.empty(n_rows, ffn_size, dtype=y.dtype, device=y.device)
    BLOCK_SIZE, num_warps = calculate_settings(ffn_size)
    _swiglu_fused_gate_up_forward_kernel[(n_rows,)](
        y,
        c,
        y.stride(-2),
        c.stride(-2),
        ffn_size=ffn_size,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return c.view(*ori_shape[:-1], ffn_size)


def _golden(y):
    """gate = y[..., :ffn], up = y[..., ffn:]; c = silu(gate) * up in fp32, rounded once."""
    ffn_size = y.shape[-1] // 2
    gate = y[..., :ffn_size].float()
    up = y[..., ffn_size:].float()
    return (gate * torch.sigmoid(gate) * up).to(y.dtype)


# ===== 泛化性测试 =====
_TOL = {"float16": (1e-2, 1e-2), "bfloat16": (5e-3, 5e-3), "float32": (1e-4, 1e-4)}


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(((7, 512), "float16"), id="fp16_ffn256_odd_rows"),
        pytest.param(((3, 200), "bfloat16"), id="bf16_ffn100_tail_block"),
        pytest.param(((2, 5, 390), "float32"), id="fp32_3d_ffn195_tail_block"),
    ],
)
def test_swiglu_fused_gate_up_forward_kernel(case):
    shape, dtype = case
    dev = torch.device(DEVICE)
    dt = getattr(torch, dtype)
    torch.manual_seed(1079)
    y = torch.randn(*shape, device=dev).to(dt)
    ref = _golden(y)
    act = _launch(y)
    _sync()
    rtol, atol = _TOL[dtype]
    assert act.shape == (*shape[:-1], shape[-1] // 2) and act.dtype == dt
    assert torch.isfinite(act).all()
    torch.testing.assert_close(act, ref, rtol=rtol, atol=atol)
