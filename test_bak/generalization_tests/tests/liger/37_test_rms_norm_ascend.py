# SPDX-License-Identifier: Apache-2.0
"""_rms_norm_forward_row / _rms_norm_forward_tiled / _rms_norm_forward_fused_2d 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/backends/_ascend/ops/rms_norm.py#L42
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/backends/_ascend/ops/rms_norm.py#L42 (also #L110, #L190) (commit b8acbbe)
Semantics: RMSNorm forward: rstd = rsqrt(mean(x^2 over the last dim) + eps). casting_mode none (-1) computes everything in the X dtype; llama (0) rounds x*rstd back to the X dtype before multiplying by (offset + W); gemma (1) keeps fp32 until the final cast. With W = None the output is x_hat. _rms_norm_forward_row loads one full row per program with a grid-stride row loop; _rms_norm_forward_fused_2d loads ROWS_PER_BLOCK rows times the full width; _rms_norm_forward_tiled is the two-pass column-tiled path used when a row does not fit one block.
Generalization: Per function 3 variants: bf16 llama with weight, fp16 gemma with offset=1.0, fp32 none without weight. Hidden sizes 200 / 56 / 130 / 48 are not powers of two, so every kernel masks a column tail; 3-12 rows exercise row tails, several programs per grid and a single-program grid; the tiled kernel uses column blocks of 32 / 64 and the fused kernel ROWS_PER_BLOCK of 2 / 4 / 8.
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: Tiling (BLOCK_SIZE, ROWS_PER_BLOCK, grid) is passed explicitly instead of the upstream UB heuristic (_fused_tile depends on the liger_kernel package). casting none is only run with fp32 inputs because the kernel then computes in the X dtype. fp32 Y and RSTD tolerances are relaxed to 1e-3: row reductions are reordered and rsqrt is evaluated by the NPU math library. fp16 uses 2e-2 and bf16 3e-2. Not executed locally (no accelerator).
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
from triton.language.math import rsqrt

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
# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/backends/_ascend/ops/rms_norm.py#L24-L26 -----
_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/backends/_ascend/ops/rms_norm.py#L41-L262 -----
@triton.jit
def _rms_norm_forward_row(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols: tl.constexpr,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    X_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Grid-stride full-width row forward. One vector load of X per row."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < n_cols
    n_cols_inv = 1.0 / n_cols
    # Python float scalars can specialize to fp64 (#1358). Pin so rsqrt / W+offset stay fp32.
    if casting_mode == _CASTING_MODE_NONE:
        eps = eps.to(X_DTYPE)
        offset = offset.to(X_DTYPE)
    else:
        eps = eps.to(tl.float32)
        offset = offset.to(tl.float32)

    if elementwise_affine:
        W_row = tl.load(W_ptr + col_offsets, mask=col_mask, other=0.0)

    row_chunk = (n_rows + num_progs - 1) // num_progs
    row_start = pid * row_chunk
    row_end = tl.minimum(row_start + row_chunk, n_rows)

    for row_idx in tl.range(row_start, row_end):
        row_X_ptr = X_ptr + row_idx * X_row_stride
        row_Y_ptr = Y_ptr + row_idx * Y_row_stride

        X_row = tl.load(row_X_ptr + col_offsets, mask=col_mask, other=0.0)
        if casting_mode == _CASTING_MODE_LLAMA or casting_mode == _CASTING_MODE_GEMMA:
            X_f32 = X_row.to(tl.float32)
        else:
            X_f32 = X_row

        sum_sq = tl.sum(tl.where(col_mask, X_f32 * X_f32, 0.0), axis=0)
        rstd = rsqrt(sum_sq * n_cols_inv + eps)
        tl.store(RSTD_ptr + row_idx * RSTD_row_stride, rstd)

        X_hat = X_f32 * rstd
        if casting_mode == _CASTING_MODE_LLAMA:
            X_hat = X_hat.to(X_DTYPE)
        if elementwise_affine:
            if casting_mode == _CASTING_MODE_GEMMA:
                Y_row = X_hat * (offset + W_row.to(tl.float32))
            else:
                Y_row = X_hat * (offset + W_row)
        else:
            Y_row = X_hat
        if casting_mode == _CASTING_MODE_GEMMA:
            Y_row = Y_row.to(X_DTYPE)
        tl.store(row_Y_ptr + col_offsets, Y_row, mask=col_mask)


@triton.jit
def _rms_norm_forward_fused_2d(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols: tl.constexpr,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    """2D fused forward: ROWS_PER_BLOCK rows x full n_cols in one load."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    row_offsets = tl.arange(0, ROWS_PER_BLOCK)
    col_mask = col_offsets < n_cols
    n_cols_inv = 1.0 / n_cols
    # constexpr scalars have no .to(); read the tensor dtype from the pointer.
    x_dtype = X_ptr.dtype.element_ty
    if casting_mode == _CASTING_MODE_NONE:
        eps = tl.cast(eps, x_dtype)
        offset = tl.cast(offset, x_dtype)
    else:
        eps = tl.cast(eps, tl.float32)
        offset = tl.cast(offset, tl.float32)

    if elementwise_affine:
        W_row = tl.load(W_ptr + col_offsets, mask=col_mask, other=0.0)

    n_row_blocks = tl.cdiv(n_rows, ROWS_PER_BLOCK)
    blocks_per_prog = (n_row_blocks + num_progs - 1) // num_progs
    block_start = pid * blocks_per_prog
    block_end = tl.minimum(block_start + blocks_per_prog, n_row_blocks)

    for block_i in tl.range(block_start, block_end):
        row_idx = block_i * ROWS_PER_BLOCK + row_offsets
        row_mask = row_idx < n_rows
        block_mask = row_mask[:, None] & col_mask[None, :]

        X_rows = tl.load(
            X_ptr + row_idx[:, None] * X_row_stride + col_offsets[None, :],
            mask=block_mask,
            other=0.0,
        )
        if casting_mode == _CASTING_MODE_LLAMA or casting_mode == _CASTING_MODE_GEMMA:
            X_f32 = X_rows.to(tl.float32)
        else:
            X_f32 = X_rows

        sum_sq = tl.sum(tl.where(block_mask, X_f32 * X_f32, 0.0), axis=1)
        rstd = rsqrt(sum_sq * n_cols_inv + eps)
        tl.store(RSTD_ptr + row_idx * RSTD_row_stride, rstd, mask=row_mask)

        X_hat = X_f32 * rstd[:, None]
        if casting_mode == _CASTING_MODE_LLAMA:
            X_hat = X_hat.to(x_dtype)
        if elementwise_affine:
            if casting_mode == _CASTING_MODE_GEMMA:
                Y_rows = X_hat * (offset + W_row.to(tl.float32))[None, :]
            else:
                Y_rows = X_hat * (offset + W_row)[None, :]
        else:
            Y_rows = X_hat
        if casting_mode == _CASTING_MODE_GEMMA:
            Y_rows = Y_rows.to(x_dtype)
        tl.store(
            Y_ptr + row_idx[:, None] * Y_row_stride + col_offsets[None, :],
            Y_rows,
            mask=block_mask,
        )


@triton.jit
def _rms_norm_forward_tiled(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols: tl.constexpr,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    X_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Two-pass column-tiled forward when a full row does not fit UB."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_col_blocks = tl.cdiv(n_cols, BLOCK_SIZE)
    offsets = tl.arange(0, BLOCK_SIZE)
    n_cols_inv = 1.0 / n_cols
    if casting_mode == _CASTING_MODE_NONE:
        eps = eps.to(X_DTYPE)
        offset = offset.to(X_DTYPE)
    else:
        eps = eps.to(tl.float32)
        offset = offset.to(tl.float32)

    row_chunk = (n_rows + num_progs - 1) // num_progs
    row_start = pid * row_chunk
    row_end = tl.minimum(row_start + row_chunk, n_rows)

    for row_idx in tl.range(row_start, row_end):
        Y_row_ptr = Y_ptr + row_idx * Y_row_stride
        X_row_ptr = X_ptr + row_idx * X_row_stride

        sum_square = 0.0
        for col_block_idx in range(num_col_blocks):
            col_offsets = col_block_idx * BLOCK_SIZE + offsets
            mask = col_offsets < n_cols
            X_block = tl.load(X_row_ptr + col_offsets, mask=mask, other=0.0)
            if casting_mode == _CASTING_MODE_LLAMA or casting_mode == _CASTING_MODE_GEMMA:
                X_block = X_block.to(tl.float32)
            sum_square += tl.sum(tl.where(mask, X_block * X_block, 0.0))

        rstd = rsqrt(sum_square * n_cols_inv + eps)
        tl.store(RSTD_ptr + row_idx * RSTD_row_stride, rstd)

        for col_block_idx in range(num_col_blocks):
            col_offsets = col_block_idx * BLOCK_SIZE + offsets
            mask = col_offsets < n_cols
            X_block = tl.load(X_row_ptr + col_offsets, mask=mask, other=0.0)
            if elementwise_affine:
                W_block = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
            if casting_mode == _CASTING_MODE_GEMMA:
                X_block = X_block.to(tl.float32)
                if elementwise_affine:
                    W_block = W_block.to(tl.float32)
            elif casting_mode == _CASTING_MODE_LLAMA:
                X_block = X_block.to(tl.float32)

            X_block = X_block * rstd
            if casting_mode == _CASTING_MODE_LLAMA:
                X_block = X_block.to(X_DTYPE)
            if elementwise_affine:
                Y_block = X_block * (offset + W_block)
            else:
                Y_block = X_block
            if casting_mode == _CASTING_MODE_GEMMA:
                Y_block = Y_block.to(X_DTYPE)
            tl.store(Y_row_ptr + col_offsets, Y_block, mask=mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 rms_norm_forward 的启动逻辑，tiling 由测试显式给出）=====
_TRITON_DTYPES = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}
_CASTING = {"none": -1, "llama": 0, "gemma": 1}


def _rms_forward(X, W, eps, offset, casting_mode, which, BLOCK_SIZE, ROWS_PER_BLOCK=1, num_programs=1):
    """Launch one forward kernel: which in row / tiled / fused."""
    shape = X.shape
    X2 = X.view(-1, shape[-1])
    n_rows, n_cols = X2.shape
    Y = torch.empty_like(X2)
    rstd_dtype = torch.float32 if casting_mode in (0, 1) else X2.dtype
    RSTD = torch.empty(n_rows, dtype=rstd_dtype, device=X2.device)
    common = dict(
        Y_ptr=Y,
        Y_row_stride=Y.stride(0),
        X_ptr=X2,
        X_row_stride=X2.stride(0),
        W_ptr=X2 if W is None else W,
        RSTD_ptr=RSTD,
        RSTD_row_stride=RSTD.stride(0),
        n_rows=n_rows,
        n_cols=n_cols,
        eps=eps,
        offset=offset,
        casting_mode=casting_mode,
        elementwise_affine=W is not None,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    if which == "fused":
        grid = (min(num_programs, triton.cdiv(n_rows, ROWS_PER_BLOCK)),)
        _rms_norm_forward_fused_2d[grid](**common, ROWS_PER_BLOCK=ROWS_PER_BLOCK)
    else:
        kernel = _rms_norm_forward_row if which == "row" else _rms_norm_forward_tiled
        kernel[(num_programs,)](**common, X_DTYPE=_TRITON_DTYPES[X2.dtype])
    return Y.view(shape), RSTD


def _randn(shape, dtype):
    return torch.randn(shape, dtype=torch.float32).to(dtype).to(DEVICE)


# ===== PyTorch golden reference =====
def _golden_rms(X, W, eps, offset, casting_mode):
    """Mirror the per-casting-mode contract of the kernels; returns (Y, RSTD)."""
    xf = X.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_hat = xf * rstd
    if casting_mode == 0:  # llama: x_hat is rounded back to the X dtype before the weight multiply
        x_hat = x_hat.to(X.dtype).float()
    y = x_hat if W is None else x_hat * (W.float() + offset)
    return y.to(X.dtype), rstd.squeeze(-1)


def _tol(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-3, atol=1e-3)
    if dtype == torch.float16:
        return dict(rtol=2e-2, atol=2e-2)
    return dict(rtol=3e-2, atol=3e-2)


def _check(Y, RSTD, ref_y, ref_rstd, dtype):
    assert Y.shape == ref_y.shape and Y.dtype == dtype and RSTD.dtype == torch.float32
    assert torch.isfinite(Y.float()).all() and torch.isfinite(RSTD).all()
    torch.npu.synchronize()
    torch.testing.assert_close(Y.float(), ref_y.float(), **_tol(dtype))
    torch.testing.assert_close(RSTD, ref_rstd, rtol=1e-3, atol=1e-3)


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "shape, dtype, mode, affine, offset, num_programs, tile_block",
    [
        pytest.param((2, 5, 200), torch.bfloat16, "llama", True, 0.0, 3, 64, id="llama_bf16_affine_3prog"),
        pytest.param((1, 7, 56), torch.float16, "gemma", True, 1.0, 1, 32, id="gemma_fp16_affine_1prog"),
        pytest.param((5, 130), torch.float32, "none", False, 0.0, 2, 64, id="none_fp32_noaffine_2prog"),
    ],
)
def test_rms_norm_forward_row_and_tiled(shape, dtype, mode, affine, offset, num_programs, tile_block):
    X = _randn(shape, dtype)
    W = _randn((shape[-1],), dtype) if affine else None
    ref_y, ref_rstd = _golden_rms(X, W, 1e-6, offset, _CASTING[mode])
    full_width = triton.next_power_of_2(shape[-1])
    Y, RSTD = _rms_forward(X, W, 1e-6, offset, _CASTING[mode], "row", full_width, num_programs=num_programs)
    _check(Y, RSTD, ref_y, ref_rstd, dtype)
    Y, RSTD = _rms_forward(X, W, 1e-6, offset, _CASTING[mode], "tiled", tile_block, num_programs=num_programs)
    _check(Y, RSTD, ref_y, ref_rstd, dtype)


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=18)
@pytest.mark.parametrize(
    "shape, dtype, mode, affine, offset, rows_per_block, num_programs",
    [
        pytest.param((2, 6, 200), torch.bfloat16, "llama", True, 0.0, 4, 2, id="llama_bf16_rpb4_2prog"),
        pytest.param((1, 5, 56), torch.float16, "gemma", True, 1.0, 2, 1, id="gemma_fp16_rpb2_1prog_tail"),
        pytest.param((3, 48), torch.float32, "none", False, 0.0, 8, 1, id="none_fp32_rpb8_1prog_tail"),
    ],
)
def test_rms_norm_forward_fused_2d(shape, dtype, mode, affine, offset, rows_per_block, num_programs):
    X = _randn(shape, dtype)
    W = _randn((shape[-1],), dtype) if affine else None
    ref_y, ref_rstd = _golden_rms(X, W, 1e-6, offset, _CASTING[mode])
    full_width = triton.next_power_of_2(shape[-1])
    Y, RSTD = _rms_forward(
        X, W, 1e-6, offset, _CASTING[mode], "fused", full_width, rows_per_block, num_programs
    )
    _check(Y, RSTD, ref_y, ref_rstd, dtype)
