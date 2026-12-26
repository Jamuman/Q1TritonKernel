# SPDX-License-Identifier: Apache-2.0
"""_triton_rope_bnsd / _triton_rope_bnsd_qk / _triton_rope_bsnd / _triton_rope_bsnd_qk 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/backends/_ascend/ops/rope.py#L233
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/backends/_ascend/ops/rope.py#L233 (also #L294, #L394, #L498) (commit b8acbbe)
Semantics: rotate_half RoPE. left = x[..., :D/2], right = x[..., D/2:D]; forward new_left = left*cos - right*sin, new_right = right*cos + left*sin; BACKWARD_PASS flips the sign of the sin terms. cos/sin are (1|B, S, D/2) tables indexed by sequence position. _triton_rope_bnsd / _triton_rope_bnsd_qk read contiguous BNSD (B, H, S, D); _triton_rope_bsnd / _triton_rope_bsnd_qk read contiguous BSND (B, S, H, D). The qk kernels process q then k in one launch and never mask tails, so they are only launched on aligned shapes.
Generalization: Per function 3 variants. BNSD: USE_FULLROW (BLOCK_S=32, D=64, fp32), MASKED sequence tail with non-pow2 head_dim (S=40, D=48, bf16, per-batch cos table), aligned half loads with BACKWARD_PASS (fp16). BSND: USE_FLAT (pow2 heads, fp32), MASKED head loop (H=3, S=50, bf16), aligned head loop with GQA Hq=3/Hk=1 and BACKWARD_PASS (fp16).
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: BLOCK_S is chosen explicitly by the test instead of the upstream UB heuristic (compute_default_tiling_strategy lives in the liger_kernel package); get_npu_core_count is a constant stand-in that only sizes the persistent grid. cos/sin share the dtype of q/k. Tolerances follow SKILL 4.4 (fp32 1e-4, fp16 2e-2, bf16 3e-2). extract_slice / insert_slice come from triton.language.extra.cann (Ascend only). Not executed locally (no accelerator).
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
try:
    from triton.language.extra.cann.extension import extract_slice
    from triton.language.extra.cann.extension import insert_slice
except ImportError:  # non-Ascend Triton build; the NPU-only tests are skipped anyway
    extract_slice = insert_slice = None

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
# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/backends/_ascend/ops/rope.py#L39-L611 -----
@triton.jit
def _rotate_half(left, right, cos_vals, sin_vals, BACKWARD_PASS: tl.constexpr):
    """Shared rotate_half body. Specialized kernels only differ in load/store."""
    if not BACKWARD_PASS:
        new_left = left * cos_vals - right * sin_vals
        new_right = right * cos_vals + left * sin_vals
    else:
        new_left = left * cos_vals + right * sin_vals
        new_right = right * cos_vals - left * sin_vals
    return new_left, new_right


@triton.jit
def _get_work_tile_coord(tile_id, n_s_tiles, n_heads):
    seq_idx = tile_id % n_s_tiles
    tmp = tile_id // n_s_tiles
    head_idx = tmp % n_heads
    batch_idx = tmp // n_heads
    return batch_idx, head_idx, seq_idx


@triton.jit
def _load_cos_sin(
    cos_ptr,
    sin_ptr,
    cos_base,
    sin_base,
    s_off,
    d_off,
    cos_stride_s,
    sin_stride_s,
    s0,
    seq_len,
    half_hd,
    MASKED: tl.constexpr,
):
    if MASKED:
        s_mask = (s0 + s_off) < seq_len
        d_mask = d_off < half_hd
        block_mask = s_mask[:, None] & d_mask[None, :]
        cos_vals = tl.load(
            cos_ptr + cos_base + s_off[:, None] * cos_stride_s + d_off[None, :],
            mask=block_mask,
            other=0,
        )
        sin_vals = tl.load(
            sin_ptr + sin_base + s_off[:, None] * sin_stride_s + d_off[None, :],
            mask=block_mask,
            other=0,
        )
    else:
        cos_vals = tl.load(cos_ptr + cos_base + s_off[:, None] * cos_stride_s + d_off[None, :])
        sin_vals = tl.load(sin_ptr + sin_base + s_off[:, None] * sin_stride_s + d_off[None, :])
    return cos_vals, sin_vals


@triton.jit
def _apply_rope_halves(
    x_ptr,
    x_out_ptr,
    x_base,
    x_stride_s,
    s_off,
    d_off,
    half_hd,
    cos_vals,
    sin_vals,
    s0,
    seq_len,
    BACKWARD_PASS: tl.constexpr,
    MASKED: tl.constexpr,
):
    if MASKED:
        s_mask = (s0 + s_off) < seq_len
        d_mask = d_off < half_hd
        block_mask = s_mask[:, None] & d_mask[None, :]
        x_left = tl.load(
            x_ptr + x_base + s_off[:, None] * x_stride_s + d_off[None, :],
            mask=block_mask,
            other=0,
        )
        x_right = tl.load(
            x_ptr + x_base + s_off[:, None] * x_stride_s + (d_off + half_hd)[None, :],
            mask=block_mask,
            other=0,
        )
        new_left, new_right = _rotate_half(x_left, x_right, cos_vals, sin_vals, BACKWARD_PASS)
        tl.store(x_out_ptr + x_base + s_off[:, None] * x_stride_s + d_off[None, :], new_left, mask=block_mask)
        tl.store(
            x_out_ptr + x_base + s_off[:, None] * x_stride_s + (d_off + half_hd)[None, :], new_right, mask=block_mask
        )
    else:
        x_left = tl.load(x_ptr + x_base + s_off[:, None] * x_stride_s + d_off[None, :])
        x_right = tl.load(x_ptr + x_base + s_off[:, None] * x_stride_s + (d_off + half_hd)[None, :])
        new_left, new_right = _rotate_half(x_left, x_right, cos_vals, sin_vals, BACKWARD_PASS)
        tl.store(x_out_ptr + x_base + s_off[:, None] * x_stride_s + d_off[None, :], new_left)
        tl.store(x_out_ptr + x_base + s_off[:, None] * x_stride_s + (d_off + half_hd)[None, :], new_right)


@triton.jit
def _apply_rope_fullrow(
    x_ptr,
    x_out_ptr,
    x_base,
    x_stride_s,
    s_off,
    cos_vals,
    sin_vals,
    hd: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
):
    # arange(0, hd) lives here so parent kernels never see a non-pow2 hd.
    d_full = tl.arange(0, hd)
    x = tl.load(x_ptr + x_base + s_off[:, None] * x_stride_s + d_full[None, :])
    left = extract_slice(x, (0, 0), (BLOCK_S, BLOCK_D), (1, 1))
    right = extract_slice(x, (0, BLOCK_D), (BLOCK_S, BLOCK_D), (1, 1))
    new_left, new_right = _rotate_half(left, right, cos_vals, sin_vals, BACKWARD_PASS)
    y = insert_slice(x, new_left, (0, 0), (BLOCK_S, BLOCK_D), (1, 1))
    y = insert_slice(y, new_right, (0, BLOCK_D), (BLOCK_S, BLOCK_D), (1, 1))
    tl.store(x_out_ptr + x_base + s_off[:, None] * x_stride_s + d_full[None, :], y)


@triton.jit
def _apply_rope_flat(
    x_ptr,
    x_out_ptr,
    x_base,
    row,
    d_off,
    half_hd,
    hd: tl.constexpr,
    cos_vals,
    sin_vals,
    BACKWARD_PASS: tl.constexpr,
):
    x_left = tl.load(x_ptr + x_base + row[:, None] * hd + d_off[None, :])
    x_right = tl.load(x_ptr + x_base + row[:, None] * hd + (d_off + half_hd)[None, :])
    new_left, new_right = _rotate_half(x_left, x_right, cos_vals, sin_vals, BACKWARD_PASS)
    tl.store(x_out_ptr + x_base + row[:, None] * hd + d_off[None, :], new_left)
    tl.store(x_out_ptr + x_base + row[:, None] * hd + (d_off + half_hd)[None, :], new_right)


@triton.jit
def _rope_bnsd_tile(
    x_ptr,
    x_out_ptr,
    cos_ptr,
    sin_ptr,
    x_base,
    cos_base,
    sin_base,
    x_stride_s,
    cos_stride_s,
    sin_stride_s,
    s_off,
    d_off,
    half_hd,
    seq_len,
    s0,
    hd: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MASKED: tl.constexpr,
    USE_FULLROW: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
):
    cos_vals, sin_vals = _load_cos_sin(
        cos_ptr, sin_ptr, cos_base, sin_base, s_off, d_off, cos_stride_s, sin_stride_s, s0, seq_len, half_hd, MASKED
    )
    if USE_FULLROW:
        _apply_rope_fullrow(
            x_ptr, x_out_ptr, x_base, x_stride_s, s_off, cos_vals, sin_vals, hd, BLOCK_S, BLOCK_D, BACKWARD_PASS
        )
    else:
        _apply_rope_halves(
            x_ptr,
            x_out_ptr,
            x_base,
            x_stride_s,
            s_off,
            d_off,
            half_hd,
            cos_vals,
            sin_vals,
            s0,
            seq_len,
            BACKWARD_PASS,
            MASKED,
        )


@triton.jit
def _triton_rope_bnsd(
    x_ptr,
    x_out_ptr,
    cos_ptr,
    sin_ptr,
    x_stride_b,
    x_stride_h,
    x_stride_s,
    cos_stride_b,
    cos_stride_s,
    sin_stride_b,
    sin_stride_s,
    seq_len,
    n_heads,
    n_s_tiles,
    total_tiles,
    hd: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
    MASKED: tl.constexpr,
    USE_FULLROW: tl.constexpr,
):
    """BNSD single-tensor. Replaces aligned / fullrow / masked."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    s_off = tl.arange(0, BLOCK_S)
    d_off = tl.arange(0, BLOCK_D)
    half_hd = hd // 2
    for tile_id in tl.range(pid, total_tiles, num_progs):
        batch_idx, head_idx, seq_idx = _get_work_tile_coord(tile_id, n_s_tiles, n_heads)
        s0 = seq_idx * BLOCK_S
        cos_base = batch_idx * cos_stride_b + s0 * cos_stride_s
        sin_base = batch_idx * sin_stride_b + s0 * sin_stride_s
        x_base = batch_idx * x_stride_b + head_idx * x_stride_h + s0 * x_stride_s
        _rope_bnsd_tile(
            x_ptr,
            x_out_ptr,
            cos_ptr,
            sin_ptr,
            x_base,
            cos_base,
            sin_base,
            x_stride_s,
            cos_stride_s,
            sin_stride_s,
            s_off,
            d_off,
            half_hd,
            seq_len,
            s0,
            hd,
            BLOCK_S,
            BLOCK_D,
            MASKED,
            USE_FULLROW,
            BACKWARD_PASS,
        )


@triton.jit
def _triton_rope_bnsd_qk(
    q_ptr,
    q_out_ptr,
    k_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    q_stride_b,
    q_stride_h,
    q_stride_s,
    k_stride_b,
    k_stride_h,
    k_stride_s,
    cos_stride_b,
    cos_stride_s,
    sin_stride_b,
    sin_stride_s,
    n_q_heads,
    n_k_heads,
    n_s_tiles,
    q_tiles,
    k_tiles,
    hd: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
    USE_FULLROW: tl.constexpr,
):
    """Sequential q-then-k phases in one launch. Replaces aligned_qk / fullrow_qk.

    Pointers are never predicated against the other tensor, so addresses stay
    in-bounds.
    """
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    s_off = tl.arange(0, BLOCK_S)
    d_off = tl.arange(0, BLOCK_D)
    half_hd = hd // 2
    seq_len = 0
    for tile_id in tl.range(pid, q_tiles, num_progs):
        batch_idx, head_idx, seq_idx = _get_work_tile_coord(tile_id, n_s_tiles, n_q_heads)
        s0 = seq_idx * BLOCK_S
        cos_base = batch_idx * cos_stride_b + s0 * cos_stride_s
        sin_base = batch_idx * sin_stride_b + s0 * sin_stride_s
        x_base = batch_idx * q_stride_b + head_idx * q_stride_h + s0 * q_stride_s
        _rope_bnsd_tile(
            q_ptr,
            q_out_ptr,
            cos_ptr,
            sin_ptr,
            x_base,
            cos_base,
            sin_base,
            q_stride_s,
            cos_stride_s,
            sin_stride_s,
            s_off,
            d_off,
            half_hd,
            seq_len,
            s0,
            hd,
            BLOCK_S,
            BLOCK_D,
            False,
            USE_FULLROW,
            BACKWARD_PASS,
        )
    for tile_id in tl.range(pid, k_tiles, num_progs):
        batch_idx, head_idx, seq_idx = _get_work_tile_coord(tile_id, n_s_tiles, n_k_heads)
        s0 = seq_idx * BLOCK_S
        cos_base = batch_idx * cos_stride_b + s0 * cos_stride_s
        sin_base = batch_idx * sin_stride_b + s0 * sin_stride_s
        x_base = batch_idx * k_stride_b + head_idx * k_stride_h + s0 * k_stride_s
        _rope_bnsd_tile(
            k_ptr,
            k_out_ptr,
            cos_ptr,
            sin_ptr,
            x_base,
            cos_base,
            sin_base,
            k_stride_s,
            cos_stride_s,
            sin_stride_s,
            s_off,
            d_off,
            half_hd,
            seq_len,
            s0,
            hd,
            BLOCK_S,
            BLOCK_D,
            False,
            USE_FULLROW,
            BACKWARD_PASS,
        )


@triton.jit
def _triton_rope_bsnd(
    x_ptr,
    x_out_ptr,
    cos_ptr,
    sin_ptr,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    cos_stride_b,
    cos_stride_s,
    sin_stride_b,
    sin_stride_s,
    n_heads,
    seq_len,
    n_s_tiles,
    total_tiles,
    hd: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
    MASKED: tl.constexpr,
    USE_FLAT: tl.constexpr,
):
    """Contiguous BSND (B, S, H, D). Replaces bsnd / bsnd_flat / bsnd_masked.

    Three mutually exclusive tile paths (Python sets MASKED and USE_FLAT):

    * **MASKED** (``aligned=False``): ``seq_len % BLOCK_S != 0`` or
      ``BLOCK_D != head_dim // 2``. Tail sequence positions get load/store
      masks; cos/sin are loaded once per (batch, s_tile) and reused in a
      per-head ``tl.range`` loop.

    * **USE_FLAT** (``aligned and _can_flat_bsnd``): ``n_heads`` and
      ``BLOCK_S * n_heads`` are both unpadded powers of two. The
      ``(BLOCK_S, H, D)`` tile is flattened to ``(BLOCK_S * H, D)`` so each
      head row is contiguous in GM — one unmasked vector load/store per tile,
      no head loop, no tail masks. Typical training shapes (e.g. H=32/64).

    * **Head-loop** (``aligned and not USE_FLAT``): full tiles, no tail masks,
      but H is not a power of two (e.g. GQA H=8) so rows cannot be flattened;
      cos/sin load once per (batch, s_tile), then ``tl.range(0, n_heads)``.
    """
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    d_off = tl.arange(0, BLOCK_D)
    half_hd = hd // 2
    if USE_FLAT:
        BLOCK_ROWS: tl.constexpr = BLOCK_S * BLOCK_H
        row = tl.arange(0, BLOCK_ROWS)
        s_idx = row // BLOCK_H
        for tile_id in tl.range(pid, total_tiles, num_progs):
            s_tile = tile_id % n_s_tiles
            batch_idx = tile_id // n_s_tiles
            s0 = s_tile * BLOCK_S
            x_base = batch_idx * x_stride_b + s0 * x_stride_s
            cos_base = batch_idx * cos_stride_b + s0 * cos_stride_s
            sin_base = batch_idx * sin_stride_b + s0 * sin_stride_s
            cos_vals = tl.load(cos_ptr + cos_base + s_idx[:, None] * cos_stride_s + d_off[None, :])
            sin_vals = tl.load(sin_ptr + sin_base + s_idx[:, None] * sin_stride_s + d_off[None, :])
            _apply_rope_flat(x_ptr, x_out_ptr, x_base, row, d_off, half_hd, hd, cos_vals, sin_vals, BACKWARD_PASS)
    else:
        s_off = tl.arange(0, BLOCK_S)
        for tile_id in tl.range(pid, total_tiles, num_progs):
            s_tile = tile_id % n_s_tiles
            batch_idx = tile_id // n_s_tiles
            s0 = s_tile * BLOCK_S
            cos_base = batch_idx * cos_stride_b + s0 * cos_stride_s
            sin_base = batch_idx * sin_stride_b + s0 * sin_stride_s
            x_base = batch_idx * x_stride_b + s0 * x_stride_s
            cos_vals, sin_vals = _load_cos_sin(
                cos_ptr,
                sin_ptr,
                cos_base,
                sin_base,
                s_off,
                d_off,
                cos_stride_s,
                sin_stride_s,
                s0,
                seq_len,
                half_hd,
                MASKED,
            )
            for h in tl.range(0, n_heads):
                x_row = x_base + h * x_stride_h
                _apply_rope_halves(
                    x_ptr,
                    x_out_ptr,
                    x_row,
                    x_stride_s,
                    s_off,
                    d_off,
                    half_hd,
                    cos_vals,
                    sin_vals,
                    s0,
                    seq_len,
                    BACKWARD_PASS,
                    MASKED,
                )


@triton.jit
def _triton_rope_bsnd_qk(
    q_ptr,
    q_out_ptr,
    k_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    q_stride_b,
    q_stride_s,
    q_stride_h,
    k_stride_b,
    k_stride_s,
    k_stride_h,
    cos_stride_b,
    cos_stride_s,
    sin_stride_b,
    sin_stride_s,
    n_q_heads,
    n_k_heads,
    n_s_tiles,
    total_tiles,
    hd: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_HK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
    USE_FLAT: tl.constexpr,
):
    """Sequential q-then-k with one cos/sin load per (batch, s_tile). Replaces bsnd_qk / bsnd_qk_flat."""
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    d_off = tl.arange(0, BLOCK_D)
    half_hd = hd // 2
    if USE_FLAT:
        Q_ROWS: tl.constexpr = BLOCK_S * BLOCK_HQ
        K_ROWS: tl.constexpr = BLOCK_S * BLOCK_HK
        q_row = tl.arange(0, Q_ROWS)
        k_row = tl.arange(0, K_ROWS)
        q_s = q_row // BLOCK_HQ
        k_s = k_row // BLOCK_HK
        for tile_id in tl.range(pid, total_tiles, num_progs):
            s_tile = tile_id % n_s_tiles
            batch_idx = tile_id // n_s_tiles
            s0 = s_tile * BLOCK_S
            q_base = batch_idx * q_stride_b + s0 * q_stride_s
            k_base = batch_idx * k_stride_b + s0 * k_stride_s
            cos_base = batch_idx * cos_stride_b + s0 * cos_stride_s
            sin_base = batch_idx * sin_stride_b + s0 * sin_stride_s
            q_cos = tl.load(cos_ptr + cos_base + q_s[:, None] * cos_stride_s + d_off[None, :])
            q_sin = tl.load(sin_ptr + sin_base + q_s[:, None] * sin_stride_s + d_off[None, :])
            _apply_rope_flat(q_ptr, q_out_ptr, q_base, q_row, d_off, half_hd, hd, q_cos, q_sin, BACKWARD_PASS)
            k_cos = tl.load(cos_ptr + cos_base + k_s[:, None] * cos_stride_s + d_off[None, :])
            k_sin = tl.load(sin_ptr + sin_base + k_s[:, None] * sin_stride_s + d_off[None, :])
            _apply_rope_flat(k_ptr, k_out_ptr, k_base, k_row, d_off, half_hd, hd, k_cos, k_sin, BACKWARD_PASS)
    else:
        s_off = tl.arange(0, BLOCK_S)
        seq_len = 0
        for tile_id in tl.range(pid, total_tiles, num_progs):
            s_tile = tile_id % n_s_tiles
            batch_idx = tile_id // n_s_tiles
            s0 = s_tile * BLOCK_S
            cos_base = batch_idx * cos_stride_b + s0 * cos_stride_s
            sin_base = batch_idx * sin_stride_b + s0 * sin_stride_s
            cos_vals, sin_vals = _load_cos_sin(
                cos_ptr,
                sin_ptr,
                cos_base,
                sin_base,
                s_off,
                d_off,
                cos_stride_s,
                sin_stride_s,
                s0,
                seq_len,
                half_hd,
                False,
            )
            q_base = batch_idx * q_stride_b + s0 * q_stride_s
            for h in tl.range(0, n_q_heads):
                x_row = q_base + h * q_stride_h
                _apply_rope_halves(
                    q_ptr,
                    q_out_ptr,
                    x_row,
                    q_stride_s,
                    s_off,
                    d_off,
                    half_hd,
                    cos_vals,
                    sin_vals,
                    s0,
                    seq_len,
                    BACKWARD_PASS,
                    False,
                )
            k_base = batch_idx * k_stride_b + s0 * k_stride_s
            for h in tl.range(0, n_k_heads):
                x_row = k_base + h * k_stride_h
                _apply_rope_halves(
                    k_ptr,
                    k_out_ptr,
                    x_row,
                    k_stride_s,
                    s_off,
                    d_off,
                    half_hd,
                    cos_vals,
                    sin_vals,
                    s0,
                    seq_len,
                    BACKWARD_PASS,
                    False,
                )


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/backends/_ascend/ops/rope.py#L641-L645 -----
def _cos_sin_strides(cos, sin):
    cos_bs = cos.shape[0]
    cos_stride_b = 0 if cos_bs == 1 else cos.stride(0)
    sin_stride_b = 0 if cos_bs == 1 else sin.stride(0)
    return cos_stride_b, cos.stride(1), sin_stride_b, sin.stride(1)


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/backends/_ascend/ops/rope.py#L692-L863 -----
def _can_flat_bsnd(n_heads: int, block_s: int) -> bool:
    """True when the BSND tile can be flattened to (BLOCK_S * H, D) rows.

    Requires unpadded power-of-two ``n_heads`` and ``block_s * n_heads`` so
    ``tl.arange(0, BLOCK_S * BLOCK_H)`` is legal and every head row in the
    tile is contiguous in GM. When False but ``seq_len % block_s == 0``, the
    head-loop path still runs without tail masks (see ``MASKED`` in
    ``_triton_rope_bsnd``).
    """
    rows = block_s * n_heads
    return n_heads == triton.next_power_of_2(n_heads) and rows == triton.next_power_of_2(rows)


def _use_fullrow(head_dim: int, block_d: int, seq_len: int, block_s: int) -> bool:
    """Full-row DMA needs a power-of-two hd so tl.arange(0, hd) is legal.

    Tiny BLOCK_S (functional S=2) trips a vector-core exception in
    extract_slice / insert_slice; keep those shapes on the half-load kernel.
    """
    return (
        block_s >= 32
        and head_dim >= 64
        and seq_len % block_s == 0
        and head_dim == block_d * 2
        and head_dim == triton.next_power_of_2(head_dim)
    )


def _launch_one(x, x_out, cos, sin, backward: bool, block_s: int, block_d: int):
    batch_size, n_heads, seq_len, head_dim = x.shape
    n_s_tiles = triton.cdiv(seq_len, block_s)
    total_tiles = batch_size * n_heads * n_s_tiles
    aligned = seq_len % block_s == 0 and block_d == (head_dim // 2)
    use_fullrow = _use_fullrow(head_dim, block_d, seq_len, block_s)
    cos_stride_b, cos_stride_s, sin_stride_b, sin_stride_s = _cos_sin_strides(cos, sin)
    # Oversubscribing (num_cores * 2) lengthens this kernel; 48 persistent
    # programs with a grid-stride loop is the measured peak.
    grid_size = max(1, min(get_npu_core_count(), total_tiles))
    _triton_rope_bnsd[(grid_size,)](
        x,
        x_out,
        cos,
        sin,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        seq_len,
        n_heads,
        n_s_tiles,
        total_tiles,
        head_dim,
        BLOCK_S=block_s,
        BLOCK_D=block_d,
        BACKWARD_PASS=backward,
        MASKED=not aligned,
        USE_FULLROW=use_fullrow,
    )


def _launch_qk_aligned(q, q_out, k, k_out, cos, sin, backward: bool, block_s: int, block_d: int):
    batch_size, n_q_heads, seq_len, head_dim = q.shape
    n_k_heads = k.shape[1]
    n_s_tiles = triton.cdiv(seq_len, block_s)
    q_tiles = batch_size * n_q_heads * n_s_tiles
    k_tiles = batch_size * n_k_heads * n_s_tiles
    grid_size = max(1, min(get_npu_core_count(), q_tiles + k_tiles))
    cos_stride_b, cos_stride_s, sin_stride_b, sin_stride_s = _cos_sin_strides(cos, sin)
    _triton_rope_bnsd_qk[(grid_size,)](
        q,
        q_out,
        k,
        k_out,
        cos,
        sin,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        n_q_heads,
        n_k_heads,
        n_s_tiles,
        q_tiles,
        k_tiles,
        head_dim,
        BLOCK_S=block_s,
        BLOCK_D=block_d,
        BACKWARD_PASS=backward,
        USE_FULLROW=_use_fullrow(head_dim, block_d, seq_len, block_s),
    )


def _launch_bsnd_one(x_bsnd, x_out_bsnd, cos, sin, backward: bool, block_s: int, block_d: int):
    batch_size, seq_len, n_heads, head_dim = x_bsnd.shape
    n_s_tiles = triton.cdiv(seq_len, block_s)
    total_tiles = batch_size * n_s_tiles
    aligned = seq_len % block_s == 0 and block_d == (head_dim // 2)
    use_flat = aligned and _can_flat_bsnd(n_heads, block_s)
    grid_size = max(1, min(get_npu_core_count(), total_tiles))
    cos_stride_b, cos_stride_s, sin_stride_b, sin_stride_s = _cos_sin_strides(cos, sin)
    _triton_rope_bsnd[(grid_size,)](
        x_bsnd,
        x_out_bsnd,
        cos,
        sin,
        x_bsnd.stride(0),
        x_bsnd.stride(1),
        x_bsnd.stride(2),
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        n_heads,
        seq_len,
        n_s_tiles,
        total_tiles,
        head_dim,
        BLOCK_S=block_s,
        BLOCK_H=n_heads,
        BLOCK_D=block_d,
        BACKWARD_PASS=backward,
        MASKED=not aligned,
        USE_FLAT=use_flat,
    )


def _launch_bsnd_qk(q_bsnd, q_out, k_bsnd, k_out, cos, sin, backward: bool, block_s: int, block_d: int):
    batch_size, seq_len, n_q_heads, head_dim = q_bsnd.shape
    n_k_heads = k_bsnd.shape[2]
    n_s_tiles = triton.cdiv(seq_len, block_s)
    total_tiles = batch_size * n_s_tiles
    grid_size = max(1, min(get_npu_core_count(), total_tiles))
    use_flat = _can_flat_bsnd(n_q_heads, block_s) and _can_flat_bsnd(n_k_heads, block_s)
    cos_stride_b, cos_stride_s, sin_stride_b, sin_stride_s = _cos_sin_strides(cos, sin)
    _triton_rope_bsnd_qk[(grid_size,)](
        q_bsnd,
        q_out,
        k_bsnd,
        k_out,
        cos,
        sin,
        q_bsnd.stride(0),
        q_bsnd.stride(1),
        q_bsnd.stride(2),
        k_bsnd.stride(0),
        k_bsnd.stride(1),
        k_bsnd.stride(2),
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        n_q_heads,
        n_k_heads,
        n_s_tiles,
        total_tiles,
        head_dim,
        BLOCK_S=block_s,
        BLOCK_HQ=n_q_heads,
        BLOCK_HK=n_k_heads,
        BLOCK_D=block_d,
        BACKWARD_PASS=backward,
        USE_FLAT=use_flat,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（启动逻辑照搬上游 _launch_*，仅显式固定 BLOCK_S）=====
def get_npu_core_count():
    # Stand-in for liger_kernel.ops.utils.get_npu_core_count: it only sizes the
    # persistent grid, and the grid-stride loops make results grid-independent.
    return 32


def _run_bnsd(x, cos, sin, backward, block_s):
    """_triton_rope_bnsd on a contiguous (B, H, S, D) tensor."""
    x_out = torch.empty_like(x)
    block_d = triton.next_power_of_2(max(1, x.shape[-1] // 2))
    _launch_one(x, x_out, cos, sin, backward, block_s, block_d)
    return x_out


def _run_bnsd_qk(q, k, cos, sin, backward, block_s):
    """_triton_rope_bnsd_qk never masks tails, so only aligned shapes are legal."""
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    block_d = triton.next_power_of_2(max(1, q.shape[-1] // 2))
    assert q.shape[2] % block_s == 0 and block_d == q.shape[-1] // 2, "qk kernel needs an aligned shape"
    _launch_qk_aligned(q, q_out, k, k_out, cos, sin, backward, block_s, block_d)
    return q_out, k_out


def _run_bsnd(x, cos, sin, backward, block_s):
    """_triton_rope_bsnd on a contiguous BSND (B, S, H, D) tensor."""
    x_out = torch.empty_like(x)
    block_d = triton.next_power_of_2(max(1, x.shape[-1] // 2))
    _launch_bsnd_one(x, x_out, cos, sin, backward, block_s, block_d)
    return x_out


def _run_bsnd_qk(q, k, cos, sin, backward, block_s):
    """_triton_rope_bsnd_qk never masks tails, so only aligned shapes are legal."""
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    block_d = triton.next_power_of_2(max(1, q.shape[-1] // 2))
    assert q.shape[1] % block_s == 0 and block_d == q.shape[-1] // 2, "qk kernel needs an aligned shape"
    _launch_bsnd_qk(q, q_out, k, k_out, cos, sin, backward, block_s, block_d)
    return q_out, k_out


def _randn(shape, dtype):
    return torch.randn(shape, dtype=torch.float32).to(dtype).to(DEVICE)


def _cos_sin(batch, seq_len, half, dtype, per_batch):
    """(1|B, S, D//2) tables; per-batch tables use disjoint position offsets."""
    n_b = batch if per_batch else 1
    pos = torch.arange(seq_len, dtype=torch.float32)[None, :, None]
    pos = pos + torch.arange(n_b, dtype=torch.float32)[:, None, None] * seq_len
    inv = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
    ang = pos * inv[None, None, :]
    return ang.cos().to(dtype).to(DEVICE), ang.sin().to(dtype).to(DEVICE)


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _golden_rope(x_bnsd, cos, sin, backward):
    """x: logical (B, H, S, D); cos/sin: (1|B, S, D//2); rotate_half convention."""
    half = x_bnsd.shape[-1] // 2
    xf = x_bnsd.float()
    c, s = cos.float()[:, None, :, :], sin.float()[:, None, :, :]
    left, right = xf[..., :half], xf[..., half:2 * half]
    if backward:
        halves = [left * c + right * s, right * c - left * s]
    else:
        halves = [left * c - right * s, right * c + left * s]
    return torch.cat(halves + [xf[..., 2 * half:]], dim=-1).to(x_bnsd.dtype)


def _tol(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-4, atol=1e-4)
    if dtype == torch.float16:
        return dict(rtol=2e-2, atol=2e-2)
    return dict(rtol=3e-2, atol=3e-2)


def _check(out, ref):
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.isfinite(out.float()).all()
    torch.npu.synchronize()
    torch.testing.assert_close(out.float(), ref.float(), **_tol(out.dtype))


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=22)
@pytest.mark.parametrize(
    "shape, block_s, dtype, backward, per_batch_cos, run_qk",
    [
        # (B, Hq, Hk, S, D): USE_FULLROW needs BLOCK_S >= 32 and a pow2 D >= 64.
        pytest.param((1, 2, 1, 64, 64), 32, torch.float32, False, False, True, id="fullrow_fp32"),
        # S % BLOCK_S != 0 and D/2 not a pow2 -> MASKED tail (seq and dim).
        pytest.param((2, 2, 2, 40, 48), 16, torch.bfloat16, False, True, False, id="masked_tail_bf16"),
        # Aligned half loads with the backward (inverse) rotation.
        pytest.param((2, 4, 2, 32, 32), 16, torch.float16, True, False, True, id="halves_bwd_fp16"),
    ],
)
def test_rope_bnsd_and_bnsd_qk(shape, block_s, dtype, backward, per_batch_cos, run_qk):
    b, hq, hk, seq_len, head_dim = shape
    cos, sin = _cos_sin(b, seq_len, head_dim // 2, dtype, per_batch_cos)
    x = _randn(shape, dtype)
    _check(_run_bnsd(x, cos, sin, backward, block_s), _golden_rope(x, cos, sin, backward))
    if run_qk:
        k = _randn((b, hk, seq_len, head_dim), dtype)
        q_out, k_out = _run_bnsd_qk(x, k, cos, sin, backward, block_s)
        _check(q_out, _golden_rope(x, cos, sin, backward))
        _check(k_out, _golden_rope(k, cos, sin, backward))


# ===== launcher / PyTorch golden / 泛化性测试 =====


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "shape, block_s, dtype, backward, per_batch_cos, run_qk",
    [
        # (B, S, Hq, Hk, D): pow2 heads -> USE_FLAT (BLOCK_S * H, D) tiles.
        pytest.param((2, 32, 4, 2, 64), 8, torch.float32, False, False, True, id="flat_fp32"),
        # S % BLOCK_S != 0 -> MASKED path with a per-head loop (H = 3 is not a pow2).
        pytest.param((1, 50, 3, 3, 32), 16, torch.bfloat16, False, True, False, id="masked_headloop_bf16"),
        # Aligned, Hq = 3 cannot be flattened -> head loop; GQA with Hk = 1; backward.
        pytest.param((2, 24, 3, 1, 32), 8, torch.float16, True, False, True, id="headloop_gqa_bwd_fp16"),
    ],
)
def test_rope_bsnd_and_bsnd_qk(shape, block_s, dtype, backward, per_batch_cos, run_qk):
    b, seq_len, hq, hk, head_dim = shape
    cos, sin = _cos_sin(b, seq_len, head_dim // 2, dtype, per_batch_cos)
    q = _randn(shape, dtype)
    ref_q = _golden_rope(q.transpose(1, 2), cos, sin, backward).transpose(1, 2)
    _check(_run_bsnd(q, cos, sin, backward, block_s), ref_q)
    if run_qk:
        k = _randn((b, seq_len, hk, head_dim), dtype)
        ref_k = _golden_rope(k.transpose(1, 2), cos, sin, backward).transpose(1, 2)
        q_out, k_out = _run_bsnd_qk(q, k, cos, sin, backward, block_s)
        _check(q_out, ref_q)
        _check(k_out, ref_k)
