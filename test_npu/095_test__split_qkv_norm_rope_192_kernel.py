# SPDX-License-Identifier: Apache-2.0
"""_split_qkv_norm_rope_192_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/fused_qknorm_rope.py#L40
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/fused_qknorm_rope.py#L40 (commit ce2c39a)
Semantics: qkv [tokens, (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * 192] 按 head 切分（Q heads | K heads | V heads）。每个 Q/K head 做 RMSNorm（FP32，eps，权重加 NORM_WEIGHT_BIAS）并舍入到 BF16，再对前 2 * ROTARY_PAIRS 维做 NeoX RoPE（角度来自调用方 cos/sin cache，按 positions 取行），旋转结果为 BF16；其余维保持归一化值。V head 原样拷贝，位精确不变。每 16 个 token 一个 program。
Generalization: 3 个变体：(1) 生产形状 tokens=1、16 个 Q head、1 个 KV head、96 对旋转（单 program 掩码），BF16 cos/sin；(2) tokens=20（尾块 4 个 token）、4 个 Q head、2 个 KV head、64 对旋转、eps=1e-6、FP32 cos/sin、int32 positions、qkv 行带填充（stride_qkv_token 大于实际宽度）；(3) tokens=33（3 个 program）、positions 非单调且最大为 127。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: kernel 与常量（HEAD_DIM/EPS/NORM_WEIGHT_BIAS/BLOCK_D/BLOCK_R，L28-L161）逐行切片；启动参数照搬 _fused_qknorm_rope_impl。kernel 使用 tl.gather、tl.fma、tl.range，需要 Triton-Ascend 支持。Q/K 输出为 BF16，中间含 FP32 rsqrt 与 FMA，可能与 torch 参考差 1 个 BF16 ulp，容差取 1e-2（严于规范的 3e-2）；V 直通要求完全相等。本机无 NPU，未实跑，JIT 编译耗时未测量。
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
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/step5/fused_qknorm_rope.py#L28-L161 -----
HEAD_DIM: int = 192
EPS: float = 1e-5
NORM_WEIGHT_BIAS: float = 1.0
# tl.arange tile extents must be powers of two: the 192-lane head dim pads
# to BLOCK_D and the up-to-96 rotary pairs pad to BLOCK_R.
BLOCK_D = 256
BLOCK_R = 128


# TODO: This will be deleted after qkv_rmsnorm_rope_simt supported head_dim=192
# Use a fixed tokens-per-program tile.
@triton.jit(do_not_specialize=["tokens"])
def _split_qkv_norm_rope_192_kernel(
    qkv_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    tokens,
    stride_qkv_token,
    stride_q_out_token,
    stride_k_out_token,
    stride_v_out_token,
    stride_cos,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    ROTARY_PAIRS: tl.constexpr,
    EPS: tl.constexpr,
    NORM_WEIGHT_BIAS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """One program per BLOCK_M tokens, loops over all Q/K heads inside.

    Split into two separate loops (Q heads, then K heads) so that:
      - q_weight / k_weight are each loaded once, outside the loops
      - RoPE shared data (angle, cos, sin, idx) hoisted outside both loops
      - No runtime is_q check, no tl.where, no complementary store masks

    V passthrough (formerly _copy_v_192_kernel) rides along the K loop: V is
    the packed head right after K in qkv, so the same tile traversal copies it
    as raw BF16 -- saving one kernel launch per call.
    """
    pid_m = tl.program_id(0)

    offs_t = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    t_mask = offs_t < tokens

    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < HEAD_DIM
    pairs = tl.arange(0, BLOCK_R)
    pair_mask = pairs < ROTARY_PAIRS

    # RoPE angles come from the caller-provided cos/sin cache: the module
    # builds it per layer with the correct rope_theta / rope_scaling, so the
    # kernel must read it instead of recomputing frequencies from a
    # hardcoded theta (previously theta=1e4 was baked in, which corrupted
    # every layer configured with a different rope_theta, e.g. 1e7).
    position = tl.load(positions_ptr + offs_t, mask=t_mask, other=0)
    rope_row = position[:, None] * stride_cos + pairs[None, :]
    rope_mask = t_mask[:, None] & pair_mask[None, :]
    cos_value = tl.load(cos_ptr + rope_row, mask=rope_mask, other=0.0).to(tl.float32)
    sin_value = tl.load(sin_ptr + rope_row, mask=rope_mask, other=0.0).to(tl.float32)

    idx0 = tl.broadcast_to(pairs[None, :], (BLOCK_M, BLOCK_R))
    idx1 = idx0 + ROTARY_PAIRS

    q_weight = tl.load(q_weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32) + NORM_WEIGHT_BIAS
    k_weight = tl.load(k_weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32) + NORM_WEIGHT_BIAS

    non_rot_mask = (dims >= 2 * ROTARY_PAIRS) & dim_mask
    rot_store_mask = t_mask[:, None] & pair_mask[None, :]
    non_rot_store_mask = non_rot_mask[None, :] & t_mask[:, None]
    load_mask = t_mask[:, None] & dim_mask[None, :]

    for q_head in tl.range(NUM_Q_HEADS):
        head_base = offs_t[:, None] * stride_qkv_token + q_head * HEAD_DIM
        values = tl.load(
            qkv_ptr + head_base + dims[None, :],
            mask=t_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_squares = tl.sum(values * values, axis=1)
        inverse_rms = tl.rsqrt(sum_squares / HEAD_DIM + EPS)

        normalized = (values * inverse_rms[:, None] * q_weight[None, :]).to(tl.bfloat16)
        normalized_f32 = normalized.to(tl.float32)

        value0 = tl.gather(normalized_f32, idx0, axis=1)
        value1 = tl.gather(normalized_f32, idx1, axis=1)
        rotated0 = (value0 * cos_value - value1 * sin_value).to(tl.bfloat16)
        rotated1 = tl.fma(value0, sin_value, value1 * cos_value).to(tl.bfloat16)

        q_base = offs_t[:, None] * stride_q_out_token + q_head * HEAD_DIM
        tl.store(q_out_ptr + q_base + idx0, rotated0, mask=rot_store_mask)
        tl.store(q_out_ptr + q_base + idx1, rotated1, mask=rot_store_mask)
        tl.store(q_out_ptr + q_base + dims[None, :], normalized, mask=non_rot_store_mask)

    for kv_head in tl.range(NUM_KV_HEADS):
        packed_head = NUM_Q_HEADS + kv_head
        head_base = offs_t[:, None] * stride_qkv_token + packed_head * HEAD_DIM
        values = tl.load(
            qkv_ptr + head_base + dims[None, :],
            mask=t_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_squares = tl.sum(values * values, axis=1)
        inverse_rms = tl.rsqrt(sum_squares / HEAD_DIM + EPS)

        normalized = (values * inverse_rms[:, None] * k_weight[None, :]).to(tl.bfloat16)
        normalized_f32 = normalized.to(tl.float32)

        value0 = tl.gather(normalized_f32, idx0, axis=1)
        value1 = tl.gather(normalized_f32, idx1, axis=1)
        rotated0 = (value0 * cos_value - value1 * sin_value).to(tl.bfloat16)
        rotated1 = tl.fma(value0, sin_value, value1 * cos_value).to(tl.bfloat16)

        k_base = offs_t[:, None] * stride_k_out_token + kv_head * HEAD_DIM
        tl.store(k_out_ptr + k_base + idx0, rotated0, mask=rot_store_mask)
        tl.store(k_out_ptr + k_base + idx1, rotated1, mask=rot_store_mask)
        tl.store(k_out_ptr + k_base + dims[None, :], normalized, mask=non_rot_store_mask)

        # V passthrough: V must retain its original bits.
        v_head = packed_head + NUM_KV_HEADS
        v_in_base = offs_t[:, None] * stride_qkv_token + v_head * HEAD_DIM
        v_value = tl.load(qkv_ptr + v_in_base + dims[None, :], mask=load_mask)
        v_out_base = offs_t[:, None] * stride_v_out_token + kv_head * HEAD_DIM
        tl.store(v_out_ptr + v_out_base + dims[None, :], v_value, mask=load_mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（照搬 _fused_qknorm_rope_impl 的最小启动逻辑）=====


def _sync():
    getattr(torch, DEVICE).synchronize()


def _fused_qknorm_rope(qkv, q_weight, k_weight, cos, sin, positions, *, num_q_heads, num_kv_heads, rotary_pairs,
                      eps=EPS, norm_weight_bias=NORM_WEIGHT_BIAS):
    """qkv [tokens, (num_q_heads + 2 * num_kv_heads) * 192]: Q heads | K heads | V heads."""
    tokens = qkv.shape[0]
    q_out = torch.empty((tokens, num_q_heads * HEAD_DIM), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty((tokens, num_kv_heads * HEAD_DIM), device=qkv.device, dtype=qkv.dtype)
    v_out = torch.empty((tokens, num_kv_heads * HEAD_DIM), device=qkv.device, dtype=qkv.dtype)
    if tokens == 0:
        return q_out, k_out, v_out
    BLOCK_M = 16
    grid = (triton.cdiv(tokens, BLOCK_M),)
    _split_qkv_norm_rope_192_kernel[grid](
        qkv,
        q_out,
        k_out,
        v_out,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        tokens,
        qkv.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        v_out.stride(0),
        cos.stride(0),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        ROTARY_PAIRS=rotary_pairs,
        EPS=float(eps),
        NORM_WEIGHT_BIAS=float(norm_weight_bias),
        HEAD_DIM=HEAD_DIM,
        BLOCK_D=BLOCK_D,
        BLOCK_R=BLOCK_R,
        BLOCK_M=BLOCK_M,
    )
    return q_out, k_out, v_out


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== PyTorch golden reference =====
def _golden(qkv, q_weight, k_weight, cos, sin, positions, num_q_heads, num_kv_heads, pairs, eps, bias):
    """Per-head RMSNorm (weight + bias) rounded to BF16, NeoX rotation of the first 2*pairs dims, raw V copy."""
    tokens = qkv.shape[0]
    pos = positions.long()
    rope_cos = cos[pos].float()[:, None, :]
    rope_sin = sin[pos].float()[:, None, :]
    idx0 = torch.arange(pairs, device=qkv.device)
    idx1 = idx0 + pairs
    outputs = []
    for first, heads, weight in ((0, num_q_heads, q_weight), (num_q_heads, num_kv_heads, k_weight)):
        values = qkv[:, first * HEAD_DIM:(first + heads) * HEAD_DIM].reshape(tokens, heads, HEAD_DIM).float()
        inverse_rms = torch.rsqrt((values * values).sum(-1) / HEAD_DIM + eps)
        normalized = (values * inverse_rms[..., None] * (weight.float() + bias)).to(torch.bfloat16)
        normalized_f32 = normalized.float()
        value0, value1 = normalized_f32[..., idx0], normalized_f32[..., idx1]
        out = torch.empty_like(normalized)
        out[..., idx0] = (value0 * rope_cos - value1 * rope_sin).to(torch.bfloat16)
        out[..., idx1] = (value0 * rope_sin + value1 * rope_cos).to(torch.bfloat16)
        out[..., 2 * pairs:] = normalized[..., 2 * pairs:]
        outputs.append(out.reshape(tokens, heads * HEAD_DIM))
    v_first = num_q_heads + num_kv_heads
    outputs.append(qkv[:, v_first * HEAD_DIM:(v_first + num_kv_heads) * HEAD_DIM].reshape(tokens, -1))
    return tuple(outputs)


_CASES = [
    dict(tokens=1, num_q_heads=16, num_kv_heads=1, pairs=96, eps=1e-5, rope_rows=8, rope_dtype=torch.bfloat16,
         positions=[0], pos_dtype=torch.int64, strided=False, seed=41),
    dict(tokens=20, num_q_heads=4, num_kv_heads=2, pairs=64, eps=1e-6, rope_rows=32, rope_dtype=torch.float32,
         positions=None, pos_dtype=torch.int32, strided=True, seed=42),
    dict(tokens=33, num_q_heads=2, num_kv_heads=1, pairs=96, eps=1e-5, rope_rows=128, rope_dtype=torch.bfloat16,
         positions=[127, 3, 64], pos_dtype=torch.int64, strided=False, seed=43),
]


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=16)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_CASES[0], id="prod_shape_tokens1_pairs96"),
        pytest.param(_CASES[1], id="tail_strided_pairs64_fp32_rope"),
        pytest.param(_CASES[2], id="three_programs_nonmonotonic_positions"),
    ],
)
def test_split_qkv_norm_rope_192_kernel(case):
    gen = torch.Generator().manual_seed(case["seed"])
    tokens, nq, nkv = case["tokens"], case["num_q_heads"], case["num_kv_heads"]
    width = (nq + 2 * nkv) * HEAD_DIM
    # Row-padded qkv exercises stride_qkv_token; V sits right after the K heads.
    packed = torch.randn(tokens, width + (48 if case["strided"] else 0), generator=gen).to(torch.bfloat16)
    qkv = packed.to(DEVICE)[:, :width]
    q_weight = torch.randn(HEAD_DIM, generator=gen).to(torch.bfloat16).to(DEVICE)
    k_weight = torch.randn(HEAD_DIM, generator=gen).to(torch.bfloat16).to(DEVICE)
    pairs = case["pairs"]
    angle = torch.arange(case["rope_rows"])[:, None] * 10000.0 ** (-2.0 * torch.arange(pairs)[None, :] / (2 * pairs))
    cos, sin = (t.to(case["rope_dtype"]).to(DEVICE) for t in (angle.cos(), angle.sin()))
    if case["positions"] is None:
        positions = torch.randint(0, case["rope_rows"], (tokens,), generator=gen).to(case["pos_dtype"]).to(DEVICE)
    else:
        base = torch.tensor(case["positions"], dtype=case["pos_dtype"])
        positions = base.repeat(triton.cdiv(tokens, len(base)))[:tokens].to(DEVICE)
    q_out, k_out, v_out = _fused_qknorm_rope(qkv, q_weight, k_weight, cos, sin, positions, num_q_heads=nq,
                                            num_kv_heads=nkv, rotary_pairs=pairs, eps=case["eps"])
    _sync()
    ref_q, ref_k, ref_v = _golden(qkv, q_weight, k_weight, cos, sin, positions, nq, nkv, pairs, case["eps"],
                                   NORM_WEIGHT_BIAS)
    for actual, ref in ((q_out, ref_q), (k_out, ref_k)):
        assert actual.shape == ref.shape and actual.dtype == torch.bfloat16
        assert bool(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2)
    assert v_out.shape == ref_v.shape and v_out.dtype == torch.bfloat16
    torch.testing.assert_close(v_out, ref_v, rtol=0, atol=0)
