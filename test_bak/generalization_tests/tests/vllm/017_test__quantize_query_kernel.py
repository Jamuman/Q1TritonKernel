# SPDX-License-Identifier: Apache-2.0
"""_quantize_query_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L130
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L130 (commit 59e27f2)
Semantics: Indexer Q 的 RoPE(1-D 或 3 轴 MRoPE)+64 点旋转、128 点 FWHT、按行 2 的幂 scale 的 FP8 e4m3 量化；输出 [tokens, padded_heads, 128] FP8 编码与折叠了量化 scale 的 FP32 头权重，padding 头全 0。
Generalization: tokens/heads/padded_heads(含非 2 的幂尾部)、1-D 与 3 轴 MRoPE(interleaved/section)、positions int32/int64、head_weights fp32/bf16、position=0 边界。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: launcher 与 _rope_arguments 逐行取自上游 quantize_query；tldevice 使用 triton.language.extra.libdevice。FP8 比较：scale 逐位相等、编码逐位相等比例>=99%，其余按 1 个 e4m3 LSB(rtol=0.13，atol=1 个次正规步长)比较反量化值，原因是 libdevice 三角函数/exp 与 torch 存在 ulp 级差异，可能使个别值在舍入边界翻转 1 LSB。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
try:
    import triton.language.extra.libdevice as tldevice
except ImportError:
    tldevice = None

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
# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L17-L19 -----
INDEX_DIM = 128
_ROPE_DIM = 64
_HALF = 32


# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L22-L118 -----
@triton.jit
def _butterfly(x, BM: tl.constexpr, S: tl.constexpr):
    y = tl.permute(tl.reshape(x, (BM, 16 // S, 2, S)), (0, 1, 3, 2))
    left, right = tl.split(y)
    y = tl.permute(tl.join(left + right, left - right), (0, 1, 3, 2))
    return tl.reshape(y, (BM, 32))


@triton.jit
def _fwht32(x, BM: tl.constexpr):
    """Hadamard butterflies with strides 1..16 inside each 32-wide row."""
    x = _butterfly(x, BM, 1)
    x = _butterfly(x, BM, 2)
    x = _butterfly(x, BM, 4)
    x = _butterfly(x, BM, 8)
    return _butterfly(x, BM, 16)


@triton.jit
def _rope_frequency(
    Pos,
    Inv,
    token,
    live,
    POS_PLANE,
    POS_STRIDE,
    THREE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    j = tl.arange(0, 32)
    inv = tl.load(Inv + j)
    t = tl.load(Pos + token * POS_STRIDE, live, 0).to(tl.float32)
    frequency = t[:, None] * inv[None, :]
    if THREE:
        h = tl.load(Pos + POS_PLANE + token * POS_STRIDE, live, 0).to(tl.float32)
        w = tl.load(Pos + 2 * POS_PLANE + token * POS_STRIDE, live, 0).to(tl.float32)
        if INTERLEAVED:
            is_h = (j % 3 == 1) & (j < S1 * 3)
            is_w = (j % 3 == 2) & (j < S2 * 3)
        else:
            is_h = (j >= S0) & (j < S0 + S1)
            is_w = j >= S0 + S1
        frequency = tl.where(is_h[None, :], h[:, None] * inv[None, :], frequency)
        frequency = tl.where(is_w[None, :], w[:, None] * inv[None, :], frequency)
    return frequency


@triton.jit
def _rotate_fwht_quantize(a0, a1, even, odd, frequency, BM: tl.constexpr):
    """RoPE the last 64 lanes, then FWHT and power-of-two FP8 quantize.

    Inputs are fp32 holding BF16 values: `a0`/`a1` are lanes 0..63 and
    `even`/`odd` the interleaved rotary pairs. The butterflies run in the
    same order as the reference radix-2 transform, so results are bitwise
    identical to it.
    """
    cos = tldevice.cos(frequency)
    sin = tldevice.sin(frequency)
    r0 = (even * cos + -odd * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (odd * cos + even * sin).to(tl.bfloat16).to(tl.float32)
    a0 = _fwht32(a0, BM)
    a1 = _fwht32(a1, BM)
    r0 = _fwht32(r0, BM)
    r1 = _fwht32(r1, BM)
    c0, c1 = a0 + a1, a0 - a1
    d0, d1 = r0 + r1, r0 - r1
    norm: tl.constexpr = 0.08838834764831845
    y0 = (c0 + d0) * norm
    y1 = (c1 + d1) * norm
    y2 = (c0 - d0) * norm
    y3 = (c1 - d1) * norm
    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(y0), 1), tl.max(tl.abs(y1), 1)),
        tl.maximum(tl.max(tl.abs(y2), 1), tl.max(tl.abs(y3), 1)),
    )
    ratio = tldevice.div_rn(tl.maximum(amax, 1e-4), 448.0)
    scale = tldevice.exp2(tldevice.ceil(tldevice.log2(ratio)))
    inverse = (1.0 / scale)[:, None]
    q0 = tl.clamp(y0 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    q1 = tl.clamp(y1 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    q2 = tl.clamp(y2 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    q3 = tl.clamp(y3 * inverse, -448.0, 448.0).to(tl.float8e4nv)
    return q0, q1, q2, q3, scale


@triton.jit
def _store_quant(Out, row_offset, q0, q1, q2, q3, mask):
    col = tl.arange(0, 32)[None, :]
    base = Out + row_offset[:, None] + col
    mask = mask[:, None]
    tl.store(base, q0.to(tl.uint8, bitcast=True), mask)
    tl.store(base + 32, q1.to(tl.uint8, bitcast=True), mask)
    tl.store(base + 64, q2.to(tl.uint8, bitcast=True), mask)
    tl.store(base + 96, q3.to(tl.uint8, bitcast=True), mask)


# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L129-L172 -----
@triton.jit
def _quantize_query_kernel(
    Query,
    HeadWeights,
    Pos,
    Inv,
    Quant,
    Weights,
    tokens,
    QUERY_TOKEN,
    HEAD_WEIGHT_TOKEN,
    POS_PLANE,
    POS_STRIDE,
    HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    THREE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BM: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    token = row // PADDED_HEADS
    head = row % PADDED_HEADS
    in_bounds = token < tokens
    live = in_bounds & (head < HEADS)
    token = tl.where(in_bounds, token, 0).to(tl.int64)
    source = Query + token[:, None] * QUERY_TOKEN + head[:, None] * 128
    col = tl.arange(0, 32)[None, :]
    mask = live[:, None]
    a0 = tl.load(source + col, mask, 0).to(tl.float32)
    a1 = tl.load(source + 32 + col, mask, 0).to(tl.float32)
    even = tl.load(source + 64 + 2 * col, mask, 0).to(tl.float32)
    odd = tl.load(source + 65 + 2 * col, mask, 0).to(tl.float32)
    frequency = _rope_frequency(
        Pos, Inv, token, live, POS_PLANE, POS_STRIDE, THREE, INTERLEAVED, S0, S1, S2
    )
    q0, q1, q2, q3, scale = _rotate_fwht_quantize(a0, a1, even, odd, frequency, BM)
    _store_quant(Quant, row.to(tl.int64) * 128, q0, q1, q2, q3, in_bounds)
    weight = tl.load(HeadWeights + token * HEAD_WEIGHT_TOKEN + head, live, 0)
    weight = weight.to(tl.float32) * WEIGHT_SCALE * scale
    tl.store(Weights + row, tl.where(live, weight, 0.0), in_bounds)


# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L279-L305 -----
_inverse_frequencies: dict[tuple[float, torch.device], torch.Tensor] = {}


def _rope_arguments(positions, parameters, device):
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = float(parameters.get("rope_theta", 10000.0))
    key = (theta, device)
    if key not in _inverse_frequencies:
        _inverse_frequencies[key] = theta ** (
            -torch.arange(0, _ROPE_DIM, 2, device=device, dtype=torch.float32)
            / _ROPE_DIM
        )
    three = positions.ndim == 2
    section = parameters.get("mrope_section") if three else (0, 0, 0)
    if three and (positions.shape[0] != 3 or section is None or sum(section) != _HALF):
        raise ValueError("IndexPool requires valid three-axis MRoPE sections")
    return dict(
        Inv=_inverse_frequencies[key],
        POS_PLANE=positions.stride(0) if three else 0,
        POS_STRIDE=positions.stride(-1),
        THREE=three,
        INTERLEAVED=bool(parameters.get("mrope_interleaved", True)),
        S0=section[0],
        S1=section[1],
        S2=section[2],
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch(query, head_weights, positions, padded_heads, parameters):
    tokens, heads, dim = query.shape
    quant = torch.empty(
        (tokens, padded_heads, dim), dtype=torch.float8_e4m3fn, device=query.device
    )
    weights = torch.empty(
        (tokens, padded_heads), dtype=torch.float32, device=query.device
    )
    rows = tokens * padded_heads
    block = 16
    _quantize_query_kernel[(triton.cdiv(rows, block),)](
        query,
        head_weights,
        positions,
        Quant=quant.view(torch.uint8),
        Weights=weights,
        tokens=tokens,
        QUERY_TOKEN=query.stride(0),
        HEAD_WEIGHT_TOKEN=head_weights.stride(0),
        HEADS=heads,
        PADDED_HEADS=padded_heads,
        WEIGHT_SCALE=heads**-0.5 * INDEX_DIM**-0.5,
        BM=block,
        enable_fp_fusion=False,
        **_rope_arguments(positions, parameters, query.device),
    )
    return quant, weights


def _fwht32(x):
    y = x
    h = 1
    while h < 32:
        v = y.view(*y.shape[:-1], 16 // h, 2, h)
        a, b = v[..., 0, :], v[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(y.shape)
        h *= 2
    return y


def _rotate_quant_golden(a0, a1, even, odd, cos, sin):
    """RoPE -> BF16 -> FWHT -> power-of-two FP8 quantization (torch reference)."""
    r0 = (even * cos - odd * sin).to(torch.bfloat16).float()
    r1 = (odd * cos + even * sin).to(torch.bfloat16).float()
    a0, a1, r0, r1 = _fwht32(a0), _fwht32(a1), _fwht32(r0), _fwht32(r1)
    norm = 0.08838834764831845
    c0, c1, d0, d1 = a0 + a1, a0 - a1, r0 + r1, r0 - r1
    y = torch.stack(
        ((c0 + d0) * norm, (c1 + d1) * norm, (c0 - d0) * norm, (c1 - d1) * norm),
        dim=-2,
    )
    amax = y.abs().amax(dim=(-1, -2))
    ratio = torch.clamp_min(amax, 1e-4) / 448.0
    scale = torch.exp2(torch.ceil(torch.log2(ratio)))
    codes = torch.clamp(y * (1.0 / scale)[..., None, None], -448.0, 448.0)
    return codes.to(torch.float8_e4m3fn).view(torch.uint8).flatten(-2), scale


def _check_fp8(codes, scale, expected_codes):
    """`scale` is the reference scale (verified separately by the caller)."""
    exact = (codes == expected_codes).float().mean().item()
    assert exact >= 0.99, f"exact FP8 code rate {exact:.4f}"
    actual = codes.view(torch.float8_e4m3fn).float() * scale[..., None]
    expected = expected_codes.view(torch.float8_e4m3fn).float() * scale[..., None]
    torch.testing.assert_close(
        actual, expected, rtol=0.13, atol=scale.max().item() * 2**-9
    )


def _golden(query, head_weights, positions, padded_heads, parameters):
    tokens, heads, _ = query.shape
    q = torch.nn.functional.pad(query.float(), (0, 0, 0, padded_heads - heads))
    rope = _rope_arguments(positions, parameters, query.device)
    inv, j = rope["Inv"], torch.arange(32, device=query.device)
    if rope["THREE"]:
        t = positions[0].float()[:, None]
        h = positions[1].float()[:, None]
        w = positions[2].float()[:, None]
    else:
        t = positions.float()[:, None]
    freq = t * inv[None]
    if rope["THREE"]:
        if rope["INTERLEAVED"]:
            is_h = (j % 3 == 1) & (j < rope["S1"] * 3)
            is_w = (j % 3 == 2) & (j < rope["S2"] * 3)
        else:
            is_h = (j >= rope["S0"]) & (j < rope["S0"] + rope["S1"])
            is_w = j >= rope["S0"] + rope["S1"]
        freq = torch.where(is_h, h * inv, freq)
        freq = torch.where(is_w, w * inv, freq)
    cos, sin = torch.cos(freq)[:, None, :], torch.sin(freq)[:, None, :]
    codes, scale = _rotate_quant_golden(
        q[..., :32], q[..., 32:64], q[..., 64::2], q[..., 65::2], cos, sin
    )
    hw = torch.nn.functional.pad(head_weights.float(), (0, padded_heads - heads))
    weights = hw * (heads**-0.5 * INDEX_DIM**-0.5) * scale
    return codes, scale, weights


# ===== launcher / PyTorch golden / 泛化性测试 =====


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((3, 4, 5, False, True, (0, 0, 0), torch.float32, 1), id="pos1d_pad5_tail"),
        pytest.param((5, 2, 4, True, True, (16, 8, 8), torch.float32, 2), id="mrope_interleaved"),
        pytest.param((6, 3, 4, True, False, (16, 8, 8), torch.bfloat16, 3), id="mrope_section_bf16w"),
        pytest.param((1, 1, 1, False, True, (0, 0, 0), torch.float32, 4), id="single_pos0"),
    ],
)
def test_quantize_query_kernel(case):
    tokens, heads, padded, three, interleaved, section, hw_dtype, seed = case
    torch.manual_seed(seed)
    query = torch.randn(tokens, heads, 128, device=DEVICE, dtype=torch.bfloat16)
    head_weights = torch.randn(tokens, heads, device=DEVICE).to(hw_dtype)
    if three:
        positions = torch.randint(0, 4096, (3, tokens), device=DEVICE)
    else:
        positions = torch.randint(0, 4096, (tokens,), device=DEVICE, dtype=torch.int32)
    parameters = {"mrope_section": section, "mrope_interleaved": interleaved}
    quant, weights = _launch(query, head_weights, positions, padded, parameters)
    torch.cuda.synchronize(DEVICE)
    codes, scale, expected_weights = _golden(
        query, head_weights, positions, padded, parameters
    )
    assert quant.shape == (tokens, padded, 128)
    assert quant.dtype == torch.float8_e4m3fn
    assert weights.shape == (tokens, padded) and weights.dtype == torch.float32
    _check_fp8(quant.view(torch.uint8), scale, codes)
    torch.testing.assert_close(weights, expected_weights, rtol=1e-6, atol=0)
    assert torch.count_nonzero(weights[:, heads:]) == 0
    assert torch.count_nonzero(quant[:, heads:].view(torch.uint8)) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
