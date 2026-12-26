# SPDX-License-Identifier: Apache-2.0
"""_indexer_qkz_norm_rope_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py#L319
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py#L319 (commit ce2c39a)
Semantics: Step5 稀疏 indexer 的 Q/K 归一化 + RoPE 与 Z 直通融合。index_q [tokens, num_q_heads * head_dim] 逐 head 做 RMSNorm（权重加 q_norm_weight_bias）；index_k 逐 head 做 LayerNorm（减均值、权重原值、加 k_norm_bias）。归一化结果先舍入到输入 dtype（BF16），对前 2 * rotary_pairs 维按 NeoX 成对（dim i 与 i + pairs）用 cos_sin_cache 中 positions 行的 cos/sin 在 FP32 旋转后再舍入，其余维保持归一化值。输出 index_q 为 float8_e4m3fn，index_k 与 index_z 为输入 dtype（Z 位精确拷贝）。
Generalization: 3 个变体，每个变体固定一组上游 autotune 候选中的 tile 行数（ROWS_PER_PROGRAM_Q, ROWS_PER_PROGRAM_KZ）：(1) tokens=1、4 个 Q head、1 个 K head、head_dim=128、rotary_dim=32，位置 0（cos=1, sin=0），行数 (1, 2)；(2) tokens=5、2 个 Q/K head、rotary_dim=64，输入为带行跨度的列视图，positions 乱序，行数 (2, 4)；(3) tokens=3、17 个 Q head（H_CHUNK_Q=16，触发 REM_HEADS 分块）、head_dim=256、rotary_dim=256（全部维度旋转），行数 (2, 8)。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: 依赖同文件 helper _norm_rope_tile_npu_chunk、_norm_rope_tile_npu、_pick_head_chunk 以及 triton.language.extra.cann.extension（extract_slice、compile_hint），并使用 tl.make_block_ptr，均为 Ascend/Triton-Ascend 专有特性。上游 autotune 有 11 组配置，已 drop 掉装饰器行，改为在 launcher 中按变体显式传入 ROWS_PER_PROGRAM_Q/KZ（取值均来自上游候选列表），key 对应的 head_dim/rotary_dim 维度由变体覆盖，数学语义不变。_npu_vec_core_num 用 driver 的 num_vectorcore 属性替代，查询失败时上限取 32，不影响结果。index_q 输出为 e4m3（3 位尾数），FP32 rsqrt/FMA 差异可能造成 1 个 e4m3 ulp 的翻转，容差 rtol=0.13、atol=0.01 即 1 ulp；index_k 为 BF16 取 1e-2；Z 要求完全相等。本机无 NPU，未实跑，JIT 编译耗时未测量。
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
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py#L47-L50 -----
try:
    import triton.language.extra.cann.extension as _extension_module  # type: ignore
except ImportError:
    _extension_module = None


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py#L65-L71 -----
def _pick_head_chunk(num_heads: int, head_dim: int) -> int:
    budget_cols = 4096
    width = num_heads * head_dim
    if width <= budget_cols:
        return num_heads
    h = max(1, min(num_heads, budget_cols // head_dim))
    return h


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py#L74-L196 -----
@triton.jit
def _norm_rope_tile_npu_chunk(
    x_ptr,
    out_ptr,
    cos_t,
    sin_t,
    token_start,
    stride_x_token,
    stride_out_token,
    head_off,
    w_hd,
    b_hd,
    w_real,
    w_imag,
    b_real,
    b_imag,
    eps,
    weight_bias,
    tokens,
    CH: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    LAYERNORM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
) -> None:
    half = tl.arange(0, BLOCK_R)
    half_ok = half < rotary_dim
    gr = tl.arange(0, ROWS_PER_PROGRAM * CH)
    tok = gr // CH
    head = gr % CH
    tok_abs = token_start + tok
    row_ok = tok_abs < tokens
    out_base = tok_abs * stride_out_token + head_off + head * head_dim

    x_bp = tl.make_block_ptr(
        base=x_ptr,
        shape=(tokens, TOTAL_HEADS * head_dim),
        strides=(stride_x_token, 1),
        offsets=(token_start, head_off),
        block_shape=(ROWS_PER_PROGRAM, CH * head_dim),
        order=(1, 0),
    )
    values = tl.reshape(
        tl.load(x_bp, boundary_check=(0,), padding_option="zero").to(tl.float32),
        (ROWS_PER_PROGRAM * CH, head_dim),
    )

    cos = tl.reshape(
        tl.broadcast_to(cos_t[:, None, :], (ROWS_PER_PROGRAM, CH, BLOCK_R)),
        (ROWS_PER_PROGRAM * CH, BLOCK_R),
    )
    sin = tl.reshape(
        tl.broadcast_to(sin_t[:, None, :], (ROWS_PER_PROGRAM, CH, BLOCK_R)),
        (ROWS_PER_PROGRAM * CH, BLOCK_R),
    )

    if LAYERNORM:
        mean = tl.sum(values, axis=1) / head_dim
        centered = values - mean[:, None]
        variance = tl.sum(centered * centered, axis=1) / head_dim
    else:
        mean = tl.zeros((ROWS_PER_PROGRAM * CH,), dtype=tl.float32)
        variance = tl.sum(values * values, axis=1) / head_dim
    rstd = tl.rsqrt(variance + eps)
    result_tail = (values - mean[:, None]) * rstd[:, None] * (w_hd + weight_bias)
    if LAYERNORM:
        result_tail = result_tail + b_hd

    if CH == 1:
        xrow = tok_abs * stride_x_token + head_off + head * head_dim
        real_raw = tl.load(
            x_ptr + xrow[:, None] + half[None, :], mask=row_ok[:, None] & half_ok[None, :], other=0.0
        ).to(tl.float32)
        imag_raw = tl.load(
            x_ptr + xrow[:, None] + rotary_dim + half[None, :], mask=row_ok[:, None] & half_ok[None, :], other=0.0
        ).to(tl.float32)
    else:
        real_raw = _extension_module.extract_slice(values, [0, 0], [ROWS_PER_PROGRAM * CH, BLOCK_R], [1, 1])
        imag_raw = _extension_module.extract_slice(values, [0, rotary_dim], [ROWS_PER_PROGRAM * CH, BLOCK_R], [1, 1])
    real = (real_raw - mean[:, None]) * rstd[:, None] * (w_real + weight_bias)
    imaginary = (imag_raw - mean[:, None]) * rstd[:, None] * (w_imag + weight_bias)
    if LAYERNORM:
        real = real + b_real
        imaginary = imaginary + b_imag
    real = real.to(x_ptr.dtype.element_ty).to(tl.float32)
    imaginary = imaginary.to(x_ptr.dtype.element_ty).to(tl.float32)
    rotated_first = real * cos - imaginary * sin
    rotated_second = real * sin + imaginary * cos

    out_bp = tl.make_block_ptr(
        base=out_ptr,
        shape=(tokens, TOTAL_HEADS * head_dim),
        strides=(stride_out_token, 1),
        offsets=(token_start, head_off),
        block_shape=(ROWS_PER_PROGRAM, CH * head_dim),
        order=(1, 0),
    )
    # Store through the input precision first: when the output is narrower
    # (index_q lands in e4m3 while the norm+rope math stages in bf16), the
    # double rounding reproduces the unfused pipeline's bits exactly
    # (kernel-store bf16 -> later .to(float8_e4m3fn) cast). Same-dtype
    # outputs take the second cast as a no-op.
    tl.store(
        out_bp,
        tl.reshape(
            result_tail.to(x_ptr.dtype.element_ty).to(out_ptr.dtype.element_ty),
            (ROWS_PER_PROGRAM, CH * head_dim),
        ),
        boundary_check=(0,),
    )
    mask_half = row_ok[:, None] & half_ok[None, :]
    tl.store(
        out_ptr + out_base[:, None] + half[None, :],
        rotated_first.to(x_ptr.dtype.element_ty).to(out_ptr.dtype.element_ty),
        mask=mask_half,
    )
    tl.store(
        out_ptr + out_base[:, None] + rotary_dim + half[None, :],
        rotated_second.to(x_ptr.dtype.element_ty).to(out_ptr.dtype.element_ty),
        mask=mask_half,
    )


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py#L199-L306 -----
@triton.jit
def _norm_rope_tile_npu(
    x_ptr,
    out_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    token_idx,
    token_start,
    token_ok,
    stride_x_token,
    stride_out_token,
    stride_cos,
    w_all,
    w_real,
    w_imag,
    b_all,
    b_real,
    b_imag,
    eps,
    weight_bias,
    tokens,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    LAYERNORM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    H_CHUNK: tl.constexpr,
    N_FULL: tl.constexpr,
    REM_HEADS: tl.constexpr,
) -> None:
    half = tl.arange(0, BLOCK_R)
    half_ok = half < rotary_dim
    w_hd = _extension_module.extract_slice(tl.reshape(w_all, (1, BLOCK_D)), [0, 0], [1, head_dim], [1, 1])
    if LAYERNORM:
        b_hd = _extension_module.extract_slice(tl.reshape(b_all, (1, BLOCK_D)), [0, 0], [1, head_dim], [1, 1])
    else:
        b_hd = tl.zeros((1, head_dim), dtype=tl.float32)

    position = tl.load(positions_ptr + token_idx, mask=token_ok, other=0).to(tl.int32)
    cos_t = tl.load(
        cos_sin_cache_ptr + position[:, None] * stride_cos + half[None, :],
        mask=token_ok[:, None] & half_ok[None, :],
        other=0.0,
    ).to(tl.float32)
    _extension_module.compile_hint(cos_t, "mayDiscretememaccess")
    sin_t = tl.load(
        cos_sin_cache_ptr + rotary_dim + position[:, None] * stride_cos + half[None, :],
        mask=token_ok[:, None] & half_ok[None, :],
        other=0.0,
    ).to(tl.float32)
    _extension_module.compile_hint(sin_t, "mayDiscretememaccess")

    for c in tl.static_range(N_FULL):
        _norm_rope_tile_npu_chunk(
            x_ptr,
            out_ptr,
            cos_t,
            sin_t,
            token_start,
            stride_x_token,
            stride_out_token,
            c * H_CHUNK * head_dim,
            w_hd,
            b_hd,
            w_real,
            w_imag,
            b_real,
            b_imag,
            eps,
            weight_bias,
            tokens,
            CH=H_CHUNK,
            TOTAL_HEADS=num_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            LAYERNORM=LAYERNORM,
            BLOCK_R=BLOCK_R,
            ROWS_PER_PROGRAM=ROWS_PER_PROGRAM,
        )
    if REM_HEADS > 0:
        _norm_rope_tile_npu_chunk(
            x_ptr,
            out_ptr,
            cos_t,
            sin_t,
            token_start,
            stride_x_token,
            stride_out_token,
            N_FULL * H_CHUNK * head_dim,
            w_hd,
            b_hd,
            w_real,
            w_imag,
            b_real,
            b_imag,
            eps,
            weight_bias,
            tokens,
            CH=REM_HEADS,
            TOTAL_HEADS=num_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            LAYERNORM=LAYERNORM,
            BLOCK_R=BLOCK_R,
            ROWS_PER_PROGRAM=ROWS_PER_PROGRAM,
        )


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py#L309-L465 -----
# (dropped L309-L317)
@triton.jit
def _indexer_qkz_norm_rope_kernel(
    x_q_ptr,
    x_k_ptr,
    x_z_ptr,
    out_q_ptr,
    out_k_ptr,
    out_z_ptr,
    q_weight_ptr,
    k_weight_ptr,
    k_bias_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    tokens,
    stride_x_q,
    stride_x_k,
    stride_x_z,
    stride_out_q,
    stride_out_k,
    stride_cos,
    eps,
    weight_bias_q,
    num_q_heads: tl.constexpr,
    num_k_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ROWS_PER_PROGRAM_Q: tl.constexpr,
    ROWS_PER_PROGRAM_KZ: tl.constexpr,
    H_CHUNK_Q: tl.constexpr,
    H_CHUNK_K: tl.constexpr,
    N_FULL_Q: tl.constexpr,
    REM_Q: tl.constexpr,
    N_FULL_K: tl.constexpr,
    REM_K: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    dims = tl.arange(0, BLOCK_D)
    dim_ok = dims < head_dim
    half = tl.arange(0, BLOCK_R)
    half_ok = half < rotary_dim

    w_all_q = tl.load(q_weight_ptr + dims, mask=dim_ok, other=0.0).to(tl.float32)
    w_real_q = tl.load(q_weight_ptr + half, mask=half_ok, other=0.0).to(tl.float32)
    w_imag_q = tl.load(q_weight_ptr + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32)
    b_all_q = tl.zeros((BLOCK_D,), dtype=tl.float32)
    b_real_q = tl.zeros((BLOCK_R,), dtype=tl.float32)
    b_imag_q = tl.zeros((BLOCK_R,), dtype=tl.float32)
    num_q_tiles = (tokens + ROWS_PER_PROGRAM_Q - 1) // ROWS_PER_PROGRAM_Q
    for t in range(pid, num_q_tiles, nprog):
        token_start = t * ROWS_PER_PROGRAM_Q
        token_idx = token_start + tl.arange(0, ROWS_PER_PROGRAM_Q)
        token_ok = token_idx < tokens
        _norm_rope_tile_npu(
            x_q_ptr,
            out_q_ptr,
            cos_sin_cache_ptr,
            positions_ptr,
            token_idx,
            token_start,
            token_ok,
            stride_x_q,
            stride_out_q,
            stride_cos,
            w_all_q,
            w_real_q,
            w_imag_q,
            b_all_q,
            b_real_q,
            b_imag_q,
            eps,
            weight_bias_q,
            tokens,
            num_heads=num_q_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            LAYERNORM=False,
            BLOCK_D=BLOCK_D,
            BLOCK_R=BLOCK_R,
            ROWS_PER_PROGRAM=ROWS_PER_PROGRAM_Q,
            H_CHUNK=H_CHUNK_Q,
            N_FULL=N_FULL_Q,
            REM_HEADS=REM_Q,
        )

    w_all_k = tl.load(k_weight_ptr + dims, mask=dim_ok, other=0.0).to(tl.float32)
    w_real_k = tl.load(k_weight_ptr + half, mask=half_ok, other=0.0).to(tl.float32)
    w_imag_k = tl.load(k_weight_ptr + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32)
    b_all_k = tl.load(k_bias_ptr + dims, mask=dim_ok, other=0.0).to(tl.float32)
    b_real_k = tl.load(k_bias_ptr + half, mask=half_ok, other=0.0).to(tl.float32)
    b_imag_k = tl.load(k_bias_ptr + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32)
    num_k_tiles = (tokens + ROWS_PER_PROGRAM_KZ - 1) // ROWS_PER_PROGRAM_KZ
    for t in range(pid, num_k_tiles, nprog):
        token_start = t * ROWS_PER_PROGRAM_KZ
        token_idx = token_start + tl.arange(0, ROWS_PER_PROGRAM_KZ)
        token_ok = token_idx < tokens
        _norm_rope_tile_npu(
            x_k_ptr,
            out_k_ptr,
            cos_sin_cache_ptr,
            positions_ptr,
            token_idx,
            token_start,
            token_ok,
            stride_x_k,
            stride_out_k,
            stride_cos,
            w_all_k,
            w_real_k,
            w_imag_k,
            b_all_k,
            b_real_k,
            b_imag_k,
            eps,
            0.0,
            tokens,
            num_heads=num_k_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            LAYERNORM=True,
            BLOCK_D=BLOCK_D,
            BLOCK_R=BLOCK_R,
            ROWS_PER_PROGRAM=ROWS_PER_PROGRAM_KZ,
            H_CHUNK=H_CHUNK_K,
            N_FULL=N_FULL_K,
            REM_HEADS=REM_K,
        )
        z_bp = tl.make_block_ptr(
            base=x_z_ptr,
            shape=(tokens, num_k_heads * head_dim),
            strides=(stride_x_z, 1),
            offsets=(token_start, 0),
            block_shape=(ROWS_PER_PROGRAM_KZ, num_k_heads * head_dim),
            order=(1, 0),
        )
        z_vals = tl.load(z_bp, boundary_check=(0,), padding_option="zero")
        z_out_bp = tl.make_block_ptr(
            base=out_z_ptr,
            shape=(tokens, num_k_heads * head_dim),
            strides=(num_k_heads * head_dim, 1),
            offsets=(token_start, 0),
            block_shape=(ROWS_PER_PROGRAM_KZ, num_k_heads * head_dim),
            order=(1, 0),
        )
        tl.store(z_out_bp, z_vals.to(out_z_ptr.dtype.element_ty), boundary_check=(0,))



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（照搬 fused_indexer_qkz_norm_rope 的最小启动逻辑；autotune 改为按变体固定 tile 行数）=====


def _sync():
    getattr(torch, DEVICE).synchronize()


def _vector_cores():
    """Upstream caps the grid with _npu_vec_core_num(); the fallback keeps a 32-program cap."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
        cores = int(props.get("num_vectorcore", 0))
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        cores = 0
    return cores if cores > 0 else 32


def _fused_indexer_qkz_norm_rope(index_q, index_k, index_z, q_norm_weight, k_norm_weight, cos_sin_cache, positions,
                                 k_norm_bias, *, head_dim, num_q_heads, num_k_heads, rotary_dim, eps=1e-6,
                                 q_norm_weight_bias=1.0, rows_q, rows_kz):
    """Returns (index_q e4m3, index_k, index_z); rows_q / rows_kz fix ROWS_PER_PROGRAM_Q / ROWS_PER_PROGRAM_KZ."""
    tokens = index_q.shape[0]
    out_q = index_q.new_empty((tokens, num_q_heads * head_dim), dtype=torch.float8_e4m3fn)
    out_k = index_k.new_empty((tokens, num_k_heads * head_dim))
    out_z = index_z.new_empty((tokens, num_k_heads * head_dim))
    if tokens == 0:
        return out_q, out_k, out_z
    grid = (min(max(triton.cdiv(tokens, rows_q), triton.cdiv(tokens, rows_kz)), _vector_cores()),)
    hc_q = _pick_head_chunk(num_q_heads, head_dim)
    hc_k = _pick_head_chunk(num_k_heads, head_dim)
    pairs = rotary_dim // 2
    _indexer_qkz_norm_rope_kernel[grid](
        index_q,
        index_k,
        index_z,
        out_q,
        out_k,
        out_z,
        q_norm_weight,
        k_norm_weight,
        k_norm_bias,
        cos_sin_cache,
        positions,
        tokens,
        index_q.stride(0),
        index_k.stride(0),
        index_z.stride(0),
        out_q.stride(0),
        out_k.stride(0),
        cos_sin_cache.stride(0),
        eps,
        q_norm_weight_bias,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        head_dim=head_dim,
        rotary_dim=pairs,
        BLOCK_D=triton.next_power_of_2(head_dim),
        BLOCK_R=triton.next_power_of_2(pairs),
        ROWS_PER_PROGRAM_Q=rows_q,
        ROWS_PER_PROGRAM_KZ=rows_kz,
        H_CHUNK_Q=hc_q,
        H_CHUNK_K=hc_k,
        N_FULL_Q=num_q_heads // hc_q,
        REM_Q=num_q_heads % hc_q,
        N_FULL_K=num_k_heads // hc_k,
        REM_K=num_k_heads % hc_k,
    )
    return out_q, out_k, out_z


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== PyTorch golden reference =====
def _golden(x, weight, bias, weight_bias, layer_norm, cos_sin, positions, head_dim, pairs, eps):
    """index_q: RMSNorm; index_k: LayerNorm. The norm result rounds to BF16, rotation runs in FP32."""
    tokens = x.shape[0]
    heads = x.shape[1] // head_dim
    values = x.reshape(tokens, heads, head_dim).float()
    mean = values.sum(-1) / head_dim if layer_norm else torch.zeros_like(values[..., 0])
    rstd = torch.rsqrt(((values - mean[..., None]) ** 2).sum(-1) / head_dim + eps)
    w, b = weight.float(), bias.float()

    def norm(src, idx):
        result = (src - mean[..., None]) * rstd[..., None] * (w[idx] + weight_bias)
        return result + b[idx] if layer_norm else result

    real = norm(values[..., :pairs], slice(0, pairs)).to(x.dtype).float()
    imag = norm(values[..., pairs:2 * pairs], slice(pairs, 2 * pairs)).to(x.dtype).float()
    pos = positions.long()
    cos = cos_sin[pos, :pairs].float()[:, None, :]
    sin = cos_sin[pos, pairs:2 * pairs].float()[:, None, :]
    out = norm(values, slice(0, head_dim)).to(x.dtype)
    out[..., :pairs] = (real * cos - imag * sin).to(x.dtype)
    out[..., pairs:2 * pairs] = (real * sin + imag * cos).to(x.dtype)
    return out.reshape(tokens, heads * head_dim)


_CASES = [
    dict(tokens=1, nq=4, nk=1, head_dim=128, rotary_dim=32, rows=(1, 2), positions=[0], strided=False, seed=51),
    dict(tokens=5, nq=2, nk=2, head_dim=128, rotary_dim=64, rows=(2, 4), positions=[3, 0, 7, 1, 2], strided=True,
         seed=52),
    dict(tokens=3, nq=17, nk=1, head_dim=256, rotary_dim=256, rows=(2, 8), positions=[5, 1, 4], strided=False,
         seed=53),
]


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=40)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_CASES[0], id="pos0_identity_chunk4"),
        pytest.param(_CASES[1], id="strided_views_pairs32"),
        pytest.param(_CASES[2], id="all_rotary_head_dim256_rem_heads"),
    ],
)
def test_indexer_qkz_norm_rope_kernel(case):
    gen = torch.Generator().manual_seed(case["seed"])
    tokens, hd = case["tokens"], case["head_dim"]
    nq, nk, dim = case["nq"], case["nk"], case["rotary_dim"]
    pairs = dim // 2

    def make(width):
        # A row-strided column view mimics the split_indexer slices of the packed GEMM output.
        pad = 16 if case["strided"] else 0
        return torch.randn(tokens, width + pad, generator=gen).to(torch.bfloat16).to(DEVICE)[:, :width]

    index_q, index_k, index_z = make(nq * hd), make(nk * hd), make(nk * hd)
    q_w = (torch.randn(hd, generator=gen) * 0.2).to(torch.bfloat16).to(DEVICE)
    k_w = (1.0 + torch.randn(hd, generator=gen) * 0.2).to(torch.bfloat16).to(DEVICE)
    k_b = (torch.randn(hd, generator=gen) * 0.2).to(torch.bfloat16).to(DEVICE)
    angle = torch.arange(8)[:, None] * 10000.0 ** (-2.0 * torch.arange(pairs)[None, :] / dim)
    cache = torch.cat((angle.cos(), angle.sin()), dim=1).to(torch.bfloat16).to(DEVICE)
    positions = torch.tensor(case["positions"], dtype=torch.int64, device=DEVICE)
    out_q, out_k, out_z = _fused_indexer_qkz_norm_rope(
        index_q, index_k, index_z, q_w, k_w, cache, positions, k_b,
        head_dim=hd, num_q_heads=nq, num_k_heads=nk, rotary_dim=dim,
        rows_q=case["rows"][0], rows_kz=case["rows"][1])
    _sync()
    ref_q = _golden(index_q, q_w, torch.zeros_like(k_b), 1.0, False, cache, positions, hd, pairs, 1e-6)
    ref_k = _golden(index_k, k_w, k_b, 0.0, True, cache, positions, hd, pairs, 1e-6)
    assert out_q.dtype == torch.float8_e4m3fn and out_k.dtype == out_z.dtype == torch.bfloat16
    assert out_q.shape == ref_q.shape and out_k.shape == ref_k.shape and out_z.shape == index_z.shape
    assert bool(torch.isfinite(out_q.float()).all()) and bool(torch.isfinite(out_k).all())
    # e4m3 has 3 mantissa bits: FP32 rsqrt/FMA differences may flip one e4m3 ulp.
    torch.testing.assert_close(out_q.float(), ref_q.to(torch.float8_e4m3fn).float(), rtol=0.13, atol=0.01)
    torch.testing.assert_close(out_k, ref_k, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_z, index_z, rtol=0, atol=0)
