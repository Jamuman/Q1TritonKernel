# SPDX-License-Identifier: Apache-2.0
"""_joint_prepare 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/nvidia/ops/qkv_indexer_norm_rope.py#L136
Local source: upstream_repos/vllm/vllm/models/step5/nvidia/ops/qkv_indexer_norm_rope.py#L136 (commit 59e27f2)
Semantics: One launch for decode preparation. Program axis 1 <= groups * padded_heads runs _indexer_norm_rope: every (token, indexer group, head) RMS-normalizes its 256-wide query slice (zero-centered gamma), rounds to the query dtype, applies partner-pair RoPE (optionally rounding both halves first) and stores FP8 e4m3 query plus FP32 weights[token, g * heads + h] * heads^-0.5 (padded heads store zeros); one extra program per token LayerNorms the 256-wide key, rounds, applies RoPE and stores it in the key dtype, optionally running the decode CSA summary update with that key and z. Remaining programs run _prepare_main: QK heads of main_qkv get RMSNorm (sequential FMA reduction), rounding, RoPE and (if FP8 query) scaled FP8 Q; V heads pass through; K/V heads are also written into paged K/V caches (scaled FP8 when the cache is FP8) for tokens with slot >= 0.
Generalization: 3 variants: decode step with the CSA fusion (two closing rows, one open row), FP8 cache and main rotary 64; two KV groups with heads 4 (padded to 8), zero_centered off, native RoPE, rotary 128, FP8 query, main rotary 192 and a negative cache slot; heads 16 with both FP8 query and FP8 cache and another negative slot.
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Kernels _prepare_main and _joint_prepare are sliced verbatim together with _indexer_norm_rope and its helpers (from common/ops/indexer_norm_rope.py) and the summary helpers _maximum, _accumulate, _store_summary, _replay_ring, _update_decode_values (from summary_update.py). The launcher mirrors qkv_indexer_norm_rope with plain dicts instead of the upstream main_inputs tuple and decode_cache/decode_ring objects. Weights are compared with rtol/atol 1e-6, BF16 outputs with 1e-2. FP8 outputs are compared after dequantization with rtol 0.13 / atol 2e-3 (one FP8 e4m3 ulp) and additionally at least 99% of the elements must match the golden bits, so only rare one-ulp rounding flips caused by FP32 reduction order differences are tolerated. CSA ring bytes are exact.
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tldevice

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
DEVICE = "cuda" if torch.cuda.is_available() else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/vllm/vllm/models/step5/nvidia/ops/qkv_indexer_norm_rope.py#L13-L132 -----
@triton.jit(do_not_specialize=["SLOT_ROWS"])
def _prepare_main(
    QKV,
    QWeight,
    KWeight,
    Rope,
    Positions,
    Slots,
    QOut,
    KOut,
    VOut,
    KCache,
    VCache,
    token,
    group,
    QH: tl.constexpr,
    KH: tl.constexpr,
    STRIDE: tl.constexpr,
    ROTARY: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    SLOT_ROWS,
    BLOCK_SIZE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    CACHE_TOKEN: tl.constexpr,
    CACHE_HEAD: tl.constexpr,
    EPS: tl.constexpr,
    BIAS: tl.constexpr,
    KScale,
    VScale,
    FP8_CACHE: tl.constexpr,
    FP8_QUERY: tl.constexpr,
    QScale,
):
    DIM: tl.constexpr = 192
    LANES: tl.constexpr = 32 if ROTARY > 128 else 16
    VECTOR: tl.constexpr = 8 if ROTARY > 128 else 4
    GROUP: tl.constexpr = 128 // LANES
    VALUES: tl.constexpr = triton.cdiv(DIM, LANES * VECTOR) * VECTOR
    h = group * GROUP + tl.arange(0, GROUP)
    d = tl.arange(0, 256)
    valid = (h < QH + 2 * KH)[:, None] & (d < DIM)[None, :]
    raw = tl.load(QKV + token * STRIDE + h[:, None] * DIM + d[None, :], valid, other=0)
    x = raw.to(tl.float32)
    lane = tl.arange(0, LANES)
    # Match the native QK kernel's sequential FMA and ascending XOR reduction.
    partial = tl.full((GROUP, LANES), 0, tl.float32)
    for i in tl.static_range(VALUES):
        col = lane * VECTOR + i % VECTOR + i // VECTOR * (LANES * VECTOR)
        indices = tl.broadcast_to(col[None, :], (GROUP, LANES))
        value = tl.gather(x, indices, 1)
        partial = tl.fma(value, value, partial)
    for i in tl.static_range(5 if LANES == 32 else 4):
        other = tl.broadcast_to((lane ^ (1 << i))[None, :], (GROUP, LANES))
        partial = partial + tl.gather(partial, other, 1)
    sums = tl.sum(tl.where(lane[None, :] == 0, partial, 0.0), 1)
    inverse = tl.rsqrt(tl.div_rn(sums, 192.0) + EPS)
    weight_ptr = tl.where((h < QH)[:, None], QWeight + d[None, :], KWeight + d[None, :])
    weight = (
        tl.load(weight_ptr, (h < QH + KH)[:, None] & (d < DIM)[None, :], other=0).to(
            tl.float32
        )
        + BIAS
    )
    normalized = (x * inverse[:, None]) * weight
    # Norm is rounded before RoPE; its second half uses an explicit FMA.
    normalized = normalized.to(QKV.dtype.element_ty).to(tl.float32)
    if ROTARY > 0:
        half: tl.constexpr = ROTARY // 2
        partner = tl.where(d < half, d + half, tl.where(d < ROTARY, d - half, d))
        partner_x = tl.gather(
            normalized, tl.broadcast_to(partner[None, :], (GROUP, 256)), 1
        )
        position = tl.load(Positions + token)
        cos = tl.load(Rope + position * ROPE_STRIDE + d % half).to(tl.float32)
        sin = tl.load(Rope + position * ROPE_STRIDE + half + d % half).to(tl.float32)
        low = normalized * cos[None, :] - partner_x * sin[None, :]
        high = tl.fma(partner_x, sin[None, :], normalized * cos[None, :])
        normalized = tl.where(
            (d < ROTARY)[None, :], tl.where((d < half)[None, :], low, high), normalized
        )
    result = tl.where((h < QH + KH)[:, None], normalized.to(QKV.dtype.element_ty), raw)
    if FP8_QUERY:
        q_value = tl.div_rn(result.to(tl.float32), QScale)
        q_value = tl.minimum(tl.maximum(q_value, -448.0), 448.0)
        tl.store(
            QOut + token * QH * DIM + h[:, None] * DIM + d[None, :],
            q_value,
            valid & (h < QH)[:, None],
        )
        kv_target = tl.where(
            (h < QH + KH)[:, None],
            KOut + token * KH * DIM + (h[:, None] - QH) * DIM + d[None, :],
            VOut + token * KH * DIM + (h[:, None] - QH - KH) * DIM + d[None, :],
        )
        tl.store(kv_target, result, valid & (h >= QH)[:, None])
    else:
        target = tl.where(
            (h < QH)[:, None],
            QOut + token * QH * DIM + h[:, None] * DIM + d[None, :],
            tl.where(
                (h < QH + KH)[:, None],
                KOut + token * KH * DIM + (h[:, None] - QH) * DIM + d[None, :],
                VOut + token * KH * DIM + (h[:, None] - QH - KH) * DIM + d[None, :],
            ),
        )
        tl.store(target, result, valid)
    slot = tl.load(Slots + token, token < SLOT_ROWS, other=-1)
    cache_head = tl.where(h < QH + KH, h - QH, h - QH - KH)
    offset = (
        (slot // BLOCK_SIZE) * CACHE_BLOCK
        + (slot % BLOCK_SIZE) * CACHE_TOKEN
        + cache_head[:, None] * CACHE_HEAD
        + d[None, :]
    )
    cache_ptr = tl.where((h < QH + KH)[:, None], KCache + offset, VCache + offset)
    if FP8_CACHE:
        scale = tl.where((h < QH + KH)[:, None], tl.load(KScale), tl.load(VScale))
        result = tl.div_rn(result.to(tl.float32), scale)
        result = tl.minimum(tl.maximum(result, -448.0), 448.0)
    tl.store(cache_ptr, result, valid & (h >= QH)[:, None] & (slot >= 0))


# ----- upstream_repos/vllm/vllm/models/step5/nvidia/ops/qkv_indexer_norm_rope.py#L135-L270 -----
@triton.jit(do_not_specialize=["CSA_ROWS", "TOKENS", "MAIN_SLOT_ROWS"])
def _joint_prepare(
    Q,
    K,
    W,
    QWeight,
    KWeight,
    KBias,
    Rope,
    Positions,
    QOut,
    KOut,
    WOut,
    Z,
    Slots,
    Mean,
    Ring,
    RingBase,
    UPDATE_CSA: tl.constexpr,
    CSA_ROWS,
    Z_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    MEAN_BLOCK_SIZE: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    W_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    TOKENS,
    ROTARY: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_BIAS: tl.constexpr,
    NATIVE_ROPE: tl.constexpr,
    MainQKV,
    MainQWeight,
    MainKWeight,
    MainRope,
    MainSlots,
    MainQ,
    MainK,
    MainV,
    MainKC,
    MainVC,
    MAIN_QH: tl.constexpr,
    MAIN_KH: tl.constexpr,
    MAIN_STRIDE: tl.constexpr,
    MAIN_ROTARY: tl.constexpr,
    MAIN_ROPE_STRIDE: tl.constexpr,
    MAIN_SLOT_ROWS,
    MAIN_BLOCK_SIZE: tl.constexpr,
    MAIN_CACHE_BLOCK: tl.constexpr,
    MAIN_CACHE_TOKEN: tl.constexpr,
    MAIN_CACHE_HEAD: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    MAIN_BIAS: tl.constexpr,
    MainKScale,
    MainVScale,
    FP8_CACHE: tl.constexpr,
    FP8_QUERY: tl.constexpr,
    QScale,
):
    if tl.program_id(1) <= GROUPS * PAD_HEADS:
        _indexer_norm_rope(
            Q,
            K,
            W,
            QWeight,
            KWeight,
            KBias,
            Rope,
            Positions,
            QOut,
            KOut,
            WOut,
            Z,
            Slots,
            Mean,
            Ring,
            RingBase,
            UPDATE_CSA,
            CSA_ROWS,
            Z_STRIDE,
            SLOT_STRIDE,
            RING_CAPACITY,
            MEAN_BLOCK,
            MEAN_BLOCK_SIZE,
            Q_STRIDE,
            K_STRIDE,
            W_STRIDE,
            HEADS,
            PAD_HEADS,
            GROUPS,
            TOKENS,
            ROTARY,
            ROPE_STRIDE,
            EPS,
            WEIGHT_BIAS,
            NATIVE_ROPE,
        )
    else:
        _prepare_main(
            MainQKV,
            MainQWeight,
            MainKWeight,
            MainRope,
            Positions,
            MainSlots,
            MainQ,
            MainK,
            MainV,
            MainKC,
            MainVC,
            tl.program_id(0),
            tl.program_id(1) - GROUPS * PAD_HEADS - 1,
            MAIN_QH,
            MAIN_KH,
            MAIN_STRIDE,
            MAIN_ROTARY,
            MAIN_ROPE_STRIDE,
            MAIN_SLOT_ROWS,
            MAIN_BLOCK_SIZE,
            MAIN_CACHE_BLOCK,
            MAIN_CACHE_TOKEN,
            MAIN_CACHE_HEAD,
            MAIN_EPS,
            MAIN_BIAS,
            MainKScale,
            MainVScale,
            FP8_CACHE,
            FP8_QUERY,
            QScale,
        )


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/indexer_norm_rope.py#L12-L186 -----
@triton.jit
def _rms_norm_variance(x):
    # Preserve the existing CuTeDSL RMSNorm fragment and warp reduction order.
    lane = tl.arange(0, 32)
    partial = tl.full((32,), 0, tl.float32)
    for i in tl.static_range(8):
        value = tl.gather(x, lane * 4 + i % 4 + i // 4 * 128, 0)
        partial = partial + value * value
    for i in tl.static_range(5):
        partial = partial + tl.gather(partial, lane ^ (16 >> i), 0)
    return tl.sum(tl.where(lane == 0, partial, 0), 0) / 256


@triton.jit
def _combine_stats(mean_b, variance_b, count_b, mean_a, variance_a, count_a):
    delta = mean_b - mean_a
    count = count_a + count_b
    inv_count = tl.div_rn(1.0, count)
    na = count_a * inv_count
    nb = count_b * inv_count
    mean = tl.fma(na, mean_a, nb * mean_b)
    variance = tl.fma(delta * delta * count_a, nb, variance_a + variance_b)
    return mean, variance, count


@triton.jit
def _layer_norm_stats(x):
    # Match PyTorch's vectorized LayerNorm: four values per lane, followed
    # by descending warp shuffles and the merge of the two populated warps.
    lane = tl.arange(0, 64)
    mean = tl.full((64,), 0, tl.float32)
    variance = tl.full((64,), 0, tl.float32)
    for i in tl.static_range(4):
        value = tl.gather(x, lane * 4 + i, 0)
        delta = value - mean
        mean = tl.fma(delta, 1.0 / (i + 1), mean)
        variance = tl.fma(delta, value - mean, variance)
    count = tl.full((64,), 4, tl.float32)
    for offset in tl.static_range(5):
        distance = 16 >> offset
        other = tl.where(lane % 32 + distance < 32, lane + distance, lane)
        mean, variance, count = _combine_stats(
            mean,
            variance,
            count,
            tl.gather(mean, other, 0),
            tl.gather(variance, other, 0),
            tl.gather(count, other, 0),
        )
    other = lane ^ 32
    mean, variance, count = _combine_stats(
        mean,
        variance,
        count,
        tl.gather(mean, other, 0),
        tl.gather(variance, other, 0),
        tl.gather(count, other, 0),
    )
    return (
        tl.sum(tl.where(lane == 0, mean, 0), 0),
        tl.sum(tl.where(lane == 0, variance, 0), 0) / 256,
    )


@triton.jit(do_not_specialize=["CSA_ROWS", "TOKENS"])
def _indexer_norm_rope(
    Q,
    K,
    W,
    QWeight,
    KWeight,
    KBias,
    Rope,
    Positions,
    QOut,
    KOut,
    WOut,
    Z,
    Slots,
    Mean,
    Ring,
    RingBase,
    UPDATE_CSA: tl.constexpr,
    CSA_ROWS,
    Z_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    MEAN_BLOCK_SIZE: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    W_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    TOKENS,
    ROTARY: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_BIAS: tl.constexpr,
    NATIVE_ROPE: tl.constexpr,
):
    token = tl.program_id(0)
    group = tl.program_id(1) // PAD_HEADS
    head = tl.program_id(1) % PAD_HEADS
    dim = tl.arange(0, 256)
    if (group < GROUPS) & (head < HEADS):
        x = tl.load(Q + token * Q_STRIDE + (group * HEADS + head) * 256 + dim).to(
            tl.float32
        )
        variance = _rms_norm_variance(x) if WEIGHT_BIAS == 1 else tl.sum(x * x, 0) / 256
        inv = tl.rsqrt(variance + EPS)
        weight = tl.load(QWeight + dim).to(tl.float32) + WEIGHT_BIAS
        normalized = x * inv
        if WEIGHT_BIAS == 0:
            normalized = normalized.to(QWeight.dtype.element_ty).to(tl.float32)
        x = normalized * weight
        # Preserve the activation-typed norm output before RoPE.
        x = x.to(Q.dtype.element_ty).to(tl.float32)
    elif group == GROUPS:
        x = tl.load(K + token * K_STRIDE + dim).to(tl.float32)
        mean, variance = _layer_norm_stats(x)
        centered = x - mean
        inv = tl.rsqrt(variance + EPS)
        weight = tl.load(KWeight + dim).to(tl.float32)
        bias = tl.load(KBias + dim).to(tl.float32)
        x = tl.fma(weight, centered * inv, bias)
        x = x.to(K.dtype.element_ty).to(tl.float32)
    else:
        x = tl.full((256,), 0, tl.float32)

    if (head < HEADS) | (group == GROUPS):
        position = tl.load(Positions + token)
        half = ROTARY // 2
        partner_dim = tl.where(
            dim < half, dim + half, tl.where(dim < ROTARY, dim - half, dim)
        )
        partner = tl.gather(x, partner_dim, 0)
        phase = dim % half
        cos = tl.load(Rope + position * ROPE_STRIDE + phase)
        sin = tl.load(Rope + position * ROPE_STRIDE + half + phase)
        first = x * cos.to(tl.float32)
        second = tl.where(dim < half, -partner, partner) * sin.to(tl.float32)
        if NATIVE_ROPE:
            first = first.to(Q.dtype.element_ty).to(tl.float32)
            second = second.to(Q.dtype.element_ty).to(tl.float32)
        rotated = first + second
        x = tl.where(dim < ROTARY, rotated, x)
    if group == GROUPS:
        tl.store(KOut + token * 256 + dim, x)
        if UPDATE_CSA:  # noqa: SIM102 - Guard absent cache pointers at compile time.
            if token < CSA_ROWS:
                slot = tl.load(Slots + token * SLOT_STRIDE)
                z = tl.load(Z + token * Z_STRIDE + dim).to(tl.float32)
                normalized_key = x.to(K.dtype.element_ty).to(tl.float32)
                _update_decode_values(
                    slot,
                    tl.load(Positions + token),
                    tl.load(RingBase + token),
                    dim,
                    normalized_key,
                    z,
                    Mean,
                    Ring,
                    RING_CAPACITY,
                    MEAN_BLOCK,
                    MEAN_BLOCK_SIZE,
                )
    else:
        # RoPE also materializes BF16/FP16 before the FP8 conversion.
        rounded = x.to(Q.dtype.element_ty)
        offset = (group * TOKENS + token) * PAD_HEADS + head
        tl.store(QOut + offset * 256 + dim, rounded)
        w = tl.load(W + token * W_STRIDE + group * HEADS + head, head < HEADS, other=0)
        tl.store(WOut + offset, w.to(tl.float32) * HEADS**-0.5)


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L20-L100 -----
libdevice = tldevice

@triton.jit
def _maximum(x, y):
    return tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _accumulate(numerator, denominator, maximum, key, z):
    updated_max = _maximum(maximum, tl.reduce(z, 0, _maximum))
    scale = tl.where(denominator > 0, libdevice.exp(maximum - updated_max), 0)
    weight = libdevice.exp(z - updated_max)
    return (
        numerator * scale + weight * key,
        denominator * scale + weight,
        updated_max,
    )


@triton.jit
def _store_summary(
    Mean,
    slot,
    dim,
    numerator,
    denominator,
    MEAN_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Write the summary of the region holding KV `slot`; blocks of `Mean`
    are `MEAN_BLOCK` bytes apart."""
    summary = tl.div_rn(numerator, _maximum(denominator, 1e-20)).to(tl.bfloat16)
    summary_fp8 = summary.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    address = slot // BLOCK_SIZE * MEAN_BLOCK + slot % BLOCK_SIZE // 8 * 256
    tl.store(Mean + address + dim, summary_fp8)


@triton.jit
def _replay_ring(Ring, base, first, last, dim, RING_CAPACITY: tl.constexpr):
    """Accumulate the ring rows at positions `[first, last)` in order."""
    numerator = tl.zeros((256,), tl.float32)
    denominator = tl.zeros((256,), tl.float32)
    maximum = tl.max(tl.full((256,), -float("inf"), tl.float32), 0)
    for position in range(first, last):
        row = Ring + (base + position % RING_CAPACITY) * 512
        key = tl.load(row + dim).to(tl.float32)
        z = tl.load(row + 256 + dim).to(tl.float32)
        numerator, denominator, maximum = _accumulate(
            numerator, denominator, maximum, key, z
        )
    return numerator, denominator, maximum


@triton.jit
def _update_decode_values(
    slot,
    position,
    base,
    dim,
    key,
    z,
    Mean,
    Ring,
    RING_CAPACITY: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Store an open-region row, or summarize the region this row closes."""
    if (slot >= 0) & (base >= 0):
        if position % 8 == 7:
            numerator, denominator, maximum = _replay_ring(
                Ring, base, position - 7, position, dim, RING_CAPACITY
            )
            numerator, denominator, maximum = _accumulate(
                numerator, denominator, maximum, key, z
            )
            _store_summary(
                Mean, slot, dim, numerator, denominator, MEAN_BLOCK, BLOCK_SIZE
            )
        else:
            row = Ring + (base + position % RING_CAPACITY) * 512
            tl.store(row + dim, key.to(tl.bfloat16))
            tl.store(row + 256 + dim, z.to(tl.bfloat16))



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 qkv_indexer_norm_rope 的启动逻辑；main_inputs / decode_cache 以 dict 代替）=====
def summary_layout(mean):
    return mean.stride(0), mean.shape[1] * 8


def _launch(query, key, weights, q_weight, k_weight, k_bias, cos_sin_cache, positions, eps,
            zero_centered, native_rope, inp):
    # inp: main attention inputs (qkv, qw, kw, rope, slots, kc, vc, qh, kh, rotary,
    # eps, bias, k_scale, v_scale, q_dtype, q_scale) plus an optional decode CSA state
    # under "csa" (z, slots, mean, ring, base, capacity).
    main_qkv, main_qw, main_kw = inp["qkv"], inp["qw"], inp["kw"]
    main_rope, main_slots = inp["rope"], inp["slots"]
    main_kc, main_vc = inp["kc"], inp["vc"]
    main_qh, main_kh, main_rotary = inp["qh"], inp["kh"], inp["rotary"]
    fp8_query = inp["q_dtype"] == torch.float8_e4m3fn
    fp8_cache = main_kc.dtype in (torch.uint8, torch.float8_e4m3fn)
    if fp8_cache:
        main_kc, main_vc = main_kc.view(torch.float8_e4m3fn), main_vc.view(torch.float8_e4m3fn)
    tokens, width = query.shape
    main_q = torch.empty((tokens, main_qh * 192), device=query.device,
                         dtype=inp["q_dtype"] or main_qkv.dtype)
    main_k = main_qkv.new_empty((tokens, main_kh * 192))
    main_v = torch.empty_like(main_k)
    main_group = 4 if main_rotary > 128 else 8
    csa = inp.get("csa")
    groups = main_kh  # one indexer group per local KV head
    heads = width // (groups * 256)
    padded_heads = max(heads, 8)
    q = torch.empty((groups, tokens, padded_heads, 256), device=query.device,
                    dtype=torch.float8_e4m3fn)
    k = torch.empty((tokens, 1, 256), device=key.device, dtype=key.dtype)
    w = torch.empty((groups, tokens, padded_heads), device=weights.device,
                    dtype=torch.float32)
    indexer_programs = groups * padded_heads + 1
    main_programs = triton.cdiv(main_qh + 2 * main_kh, main_group)
    mean = csa["mean"] if csa else None
    _joint_prepare[(tokens, indexer_programs + main_programs)](
        query, key, weights, q_weight, k_weight, k_bias, cos_sin_cache, positions,
        q, k, w,
        csa["z"] if csa else None,
        csa["slots"] if csa else None,
        mean,
        csa["ring"] if csa else None,
        csa["base"] if csa else None,
        csa is not None,
        csa["slots"].numel() if csa else 0,
        csa["z"].stride(0) if csa else 0,
        csa["slots"].stride(0) if csa else 0,
        csa["capacity"] if csa else 8,
        *(summary_layout(mean) if csa else (0, 8)),
        query.stride(0), key.stride(0), weights.stride(0),
        heads, padded_heads, groups, tokens,
        cos_sin_cache.shape[1], cos_sin_cache.stride(0),
        eps, float(zero_centered), native_rope,
        main_qkv, main_qw, main_kw, main_rope, main_slots, main_q, main_k, main_v,
        main_kc, main_vc,
        main_qh, main_kh, main_qkv.stride(0), main_rotary, main_rope.stride(0),
        main_slots.numel(), main_kc.shape[1],
        main_kc.stride(0), main_kc.stride(1), main_kc.stride(2),
        inp["eps"], inp["bias"], inp["k_scale"], inp["v_scale"],
        fp8_cache, fp8_query, inp["q_scale"],
        num_warps=4, enable_fp_fusion=False,
    )
    return q, k, w, main_q, main_k, main_v


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== PyTorch golden reference =====
def _rope(x, rope, position, rotary, native=None):
    # x: [256] FP32; partner-pair rotation with rope[position] = [cos | sin]. `native`
    # rounds both halves to that dtype first (NATIVE_ROPE).
    half = rotary // 2
    d = torch.arange(256, device=x.device)
    partner = torch.where(d < half, d + half, torch.where(d < rotary, d - half, d))
    px = x[partner]
    cos = rope[position, d % half].float()
    sin = rope[position, half + d % half].float()
    first = x * cos
    second = torch.where(d < half, -px, px) * sin
    if native is not None:
        first, second = first.to(native).float(), second.to(native).float()
    return torch.where(d < rotary, first + second, x)


def _accumulate(num, den, mx, key, z):
    # Same online-softmax step as _accumulate, on [256] FP32 tensors.
    updated = torch.maximum(mx, z.max())
    scale = torch.where(den > 0, torch.exp(mx - updated), torch.zeros_like(den))
    weight = torch.exp(z - updated)
    return num * scale + weight * key, den * scale + weight, updated


def _replay(ring, base, first, last, capacity):
    num = torch.zeros(256, device=ring.device)
    den = torch.zeros_like(num)
    mx = torch.full_like(num, -float("inf"))
    for position in range(first, last):
        row = ring[base + position % capacity].float()
        num, den, mx = _accumulate(num, den, mx, row[:256], row[256:])
    return num, den, mx


def _summary(num, den):
    # div_rn, then BF16, then FP8 e4m3 bits: the rounding chain of _store_summary.
    return (num / den.clamp_min(1e-20)).to(torch.bfloat16).to(torch.float8_e4m3fn).view(
        torch.uint8
    )


def _check_fp8(actual, ref):
    # FP8 has a 12.5% ulp: rare one-ulp rounding flips are tolerated, but almost
    # all elements must match exactly.
    a = actual.float()
    g = ref.float()
    assert torch.isfinite(a).all() and torch.isfinite(g).all()
    torch.testing.assert_close(a, g, rtol=0.13, atol=2e-3)
    assert (actual.view(torch.uint8) == ref.view(torch.uint8)).float().mean() >= 0.99


# ===== launcher / PyTorch golden / 泛化性测试 =====


BF16 = torch.bfloat16


def _golden(query, key, weights, q_weight, k_weight, k_bias, cos_sin, positions, eps,
            zero_centered, native_rope, inp):
    tokens, width = query.shape
    groups, heads = inp["kh"], query.shape[1] // (inp["kh"] * 256)
    padded, rotary = max(heads, 8), cos_sin.shape[1]
    qh, kh, mrot = inp["qh"], inp["kh"], inp["rotary"]
    fp8_query, fp8_cache = inp["q_dtype"] == torch.float8_e4m3fn, inp["kc"].dtype == torch.uint8
    ref_q = torch.zeros(groups, tokens, padded, 256, device=query.device).to(torch.float8_e4m3fn)
    ref_w = torch.zeros(groups, tokens, padded, device=query.device)
    ref_k = torch.empty(tokens, 256, dtype=BF16, device=query.device)
    native = BF16 if native_rope else None
    bias = float(zero_centered)
    csa = inp.get("csa")
    ref_ring = csa["ring"].clone() if csa else None
    ref_mean = csa["mean"].view(-1).clone() if csa else None
    for t in range(tokens):
        pos = int(positions[t])
        # Indexer K: LayerNorm, rounded, then RoPE (stored in the key dtype).
        x = key[t].float()
        mean, var = x.mean(), x.var(unbiased=False)
        x = (k_weight.float() * ((x - mean) * torch.rsqrt(var + eps)) + k_bias.float())
        x = x.to(BF16).float()
        x = _rope(x, cos_sin, pos, rotary)
        ref_k[t] = x.to(BF16)
        for g in range(groups):
            for h in range(heads):
                x = query[t, (g * heads + h) * 256:(g * heads + h + 1) * 256].float()
                normalized = x * torch.rsqrt((x * x).sum() / 256 + eps)
                if not zero_centered:
                    normalized = normalized.to(BF16).float()
                x = (normalized * (q_weight.float() + bias)).to(BF16).float()
                x = _rope(x, cos_sin, pos, rotary, native)
                ref_q[g, t, h] = x.to(torch.float8_e4m3fn)
                ref_w[g, t, h] = weights[t, g * heads + h] * heads ** -0.5
        if csa is not None and t < csa["slots"].numel():
            _golden_csa(ref_ring, ref_mean, csa, t, x.to(BF16).float())
    ref_mq, ref_mk, ref_mv, ref_kc, ref_vc = _golden_main(inp, positions)
    return dict(q=ref_q, k=ref_k, w=ref_w, mq=ref_mq, mk=ref_mk, mv=ref_mv, kc=ref_kc,
                vc=ref_vc, ring=ref_ring, mean=ref_mean)


def _golden_csa(ref_ring, ref_mean, csa, t, key):
    # Same contract as the decode summary update, keyed by the normalized indexer K.
    slot, position = int(csa["slots"][t]), int(csa["positions"][t])
    base, capacity = int(csa["base"][t]), csa["capacity"]
    if slot < 0 or base < 0:
        return
    if position % 8 == 7:
        num, den, mx = _replay(csa["ring"], base, position - 7, position, capacity)
        num, den, _ = _accumulate(num, den, mx, key, csa["z"][t].float())
        block = csa["mean"].shape[1] * 8
        address = slot // block * csa["mean"].stride(0) + slot % block // 8 * 256
        ref_mean[address:address + 256] = _summary(num, den)
    else:
        row = base + position % capacity
        ref_ring[row, :256] = key.to(BF16)
        ref_ring[row, 256:] = csa["z"][t].to(BF16)


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _golden_main(inp, positions):
    qh, kh, mrot = inp["qh"], inp["kh"], inp["rotary"]
    tokens = inp["qkv"].shape[0]
    fp8_query = inp["q_dtype"] == torch.float8_e4m3fn
    fp8_cache = inp["kc"].dtype == torch.uint8
    clamp = lambda v: v.clamp(-448.0, 448.0)
    dtype = inp["q_dtype"] or inp["qkv"].dtype
    ref_mq = torch.empty(tokens, qh * 192, dtype=dtype, device=inp["qkv"].device)
    ref_mk = torch.empty(tokens, kh * 192, dtype=BF16, device=inp["qkv"].device)
    ref_mv = torch.empty_like(ref_mk)
    ref_kc, ref_vc = inp["kc"].clone(), inp["vc"].clone()
    if fp8_cache:
        ref_kc, ref_vc = ref_kc.view(torch.float8_e4m3fn), ref_vc.view(torch.float8_e4m3fn)
    weight = torch.cat([inp["qw"].float().expand(qh, 192),
                        inp["kw"].float().expand(2 * kh, 192)]) + inp["bias"]
    is_norm = (torch.arange(qh + 2 * kh, device=inp["qkv"].device) < qh + kh)[:, None]
    for t in range(tokens):
        raw = inp["qkv"][t].float().view(qh + 2 * kh, 192)
        inv = torch.rsqrt((raw * raw).sum(1) / 192 + inp["eps"])
        normalized = ((raw * inv[:, None]) * weight).to(BF16).float()
        padded = torch.zeros(qh + 2 * kh, 256, device=raw.device)
        padded[:, :192] = normalized
        rotated = _rope_batch(padded, inp["rope"], int(positions[t]), mrot)[:, :192]
        result = torch.where(is_norm, rotated.to(BF16), raw.to(BF16))
        ref_mq[t] = clamp(result[:qh].float() / inp["q_scale"]).to(torch.float8_e4m3fn).float() \
            if fp8_query else result[:qh].to(BF16)
        ref_mk[t], ref_mv[t] = result[qh:qh + kh], result[qh + kh:]
        slot = int(inp["slots"][t])
        if slot >= 0:
            for cache, values, scale in ((ref_kc, result[qh:qh + kh], inp["k_scale"]),
                                         (ref_vc, result[qh + kh:], inp["v_scale"])):
                if fp8_cache:
                    values = clamp(values.float() / scale).to(torch.float8_e4m3fn)
                cache[slot // cache.shape[1], slot % cache.shape[1]] = values
    return ref_mq, ref_mk, ref_mv, ref_kc, ref_vc


def _rope_batch(x, rope, position, rotary):
    # x: [heads, 256] FP32; same rotation as _prepare_main (low/high FMA pair).
    half = rotary // 2
    d = torch.arange(256, device=x.device)
    partner = torch.where(d < half, d + half, torch.where(d < rotary, d - half, d))
    cos = rope[position, d % half].float()
    sin = rope[position, half + d % half].float()
    low = x * cos - x[:, partner] * sin
    high = x[:, partner] * sin + x * cos
    rotated = torch.where((d < half)[None, :], low, high)
    return torch.where((d < rotary)[None, :], rotated, x)


# ===== launcher / PyTorch golden / 泛化性测试 =====


FP8 = torch.float8_e4m3fn


def _inputs(case, dev):
    torch.manual_seed(0)
    tokens, kh, heads, qh = case["tokens"], case["kh"], case["heads"], case["qh"]
    cache_dtype = torch.uint8 if case["fp8c"] else BF16
    caches = [torch.randn(3, 8, kh, 192, device=dev).to(FP8) for _ in range(2)]
    if not case["fp8c"]:
        caches = [c.to(BF16) for c in caches]
    else:
        caches = [c.view(torch.uint8) for c in caches]
    inp = dict(
        qkv=torch.randn(tokens, (qh + 2 * kh) * 192, device=dev).to(BF16),
        qw=torch.randn(192, device=dev).to(BF16),
        kw=torch.randn(192, device=dev).to(BF16),
        rope=torch.randn(128, case["mrot"], device=dev),
        slots=torch.tensor(case["mslots"], device=dev, dtype=torch.int32),
        kc=caches[0], vc=caches[1], qh=qh, kh=kh, rotary=case["mrot"], eps=1e-6,
        bias=case["bias"], k_scale=torch.tensor([1.5], device=dev),
        v_scale=torch.tensor([0.75], device=dev),
        q_dtype=FP8 if case["fp8q"] else None, q_scale=case["qscale"],
    )
    positions = torch.tensor(case["positions"], device=dev, dtype=torch.int64)
    if case["csa"]:
        mean = torch.randn(2, 4, 256, device=dev).to(FP8).view(torch.uint8)
        inp["csa"] = dict(
            z=torch.randn(tokens, 256, device=dev).to(BF16),
            slots=torch.tensor(case["positions"], device=dev, dtype=torch.int32),
            positions=positions, mean=mean,
            ring=torch.randn(32, 512, device=dev).to(BF16),
            base=torch.tensor(case["rbases"], device=dev, dtype=torch.int32),
            capacity=case["cap"],
        )
    args = (
        torch.randn(tokens, kh * heads * 256, device=dev).to(BF16),
        torch.randn(tokens, 256, device=dev).to(BF16),
        torch.randn(tokens, kh * heads, device=dev),
        *(torch.randn(256, device=dev).to(BF16) for _ in range(3)),
        torch.randn(128, case["rotary"], device=dev),
        positions,
    )
    return args, inp


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=30)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(tokens=3, kh=1, heads=8, rotary=64, positions=[7, 8, 15], qh=8,
                          mrot=64, mslots=[7, 8, 15], fp8c=True, fp8q=False, bias=0.0,
                          qscale=1.0, zc=True, native=False, csa=True, rbases=[0, 0, 0],
                          cap=8), id="decode_csa_fp8cache"),
        pytest.param(dict(tokens=2, kh=2, heads=4, rotary=128, positions=[100, 5], qh=8,
                          mrot=192, mslots=[-1, 21], fp8c=False, fp8q=True, bias=1.0,
                          qscale=0.7, zc=False, native=True, csa=False, rbases=None,
                          cap=None), id="fp8_query_two_groups"),
        pytest.param(dict(tokens=4, kh=1, heads=16, rotary=64, positions=[0, 63, 31, 40],
                          qh=4, mrot=64, mslots=[3, 11, -1, 9], fp8c=True, fp8q=True,
                          bias=0.5, qscale=1.25, zc=True, native=False, csa=False,
                          rbases=None, cap=None), id="heads16_both_fp8"),
    ],
)
def test_joint_prepare(case):
    dev = "cuda"
    args, inp = _inputs(case, dev)
    eps = 1e-6
    q, k, w, mq, mk, mv = _launch(*args, eps, case["zc"], case["native"], inp)
    torch.cuda.synchronize()
    ref = _golden(*args, eps, case["zc"], case["native"], inp)
    tokens, kh, heads, qh = case["tokens"], case["kh"], case["heads"], case["qh"]
    padded = max(heads, 8)
    assert q.shape == (kh, tokens, padded, 256) and q.dtype == FP8
    assert k.shape == (tokens, 1, 256) and w.shape == (kh, tokens, padded)
    assert mq.shape == (tokens, qh * 192) and mk.shape == mv.shape == (tokens, kh * 192)
    assert torch.isfinite(w).all() and torch.isfinite(k).all()
    assert torch.isfinite(mq.float()).all()
    assert torch.isfinite(mk).all() and torch.isfinite(mv).all()
    _check_fp8(q, ref["q"])
    torch.testing.assert_close(k[:, 0], ref["k"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(w, ref["w"], rtol=1e-6, atol=1e-6)
    if case["fp8q"]:
        _check_fp8(mq, ref["mq"])
    else:
        torch.testing.assert_close(mq, ref["mq"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(mk, ref["mk"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(mv, ref["mv"], rtol=1e-2, atol=1e-2)
    for actual, expected in ((inp["kc"], ref["kc"]), (inp["vc"], ref["vc"])):
        if case["fp8c"]:
            _check_fp8(actual.view(FP8), expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    if inp.get("csa"):
        csa = inp["csa"]
        assert csa["ring"].shape == (32, 512) and csa["ring"].dtype == BF16
        assert torch.isfinite(csa["ring"]).all()
        torch.testing.assert_close(csa["ring"], ref["ring"], rtol=0, atol=0)
        _check_fp8(csa["mean"].view(-1).view(FP8), ref["mean"].view(FP8))
