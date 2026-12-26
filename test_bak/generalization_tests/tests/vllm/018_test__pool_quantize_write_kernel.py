# SPDX-License-Identifier: Apache-2.0
"""_pool_quantize_write_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L199
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L199 (commit 59e27f2)
Semantics: 对每个 slot 的 R 个成员做 (gate logit + APE) softmax 加权池化 128 维 key，RMSNorm->BF16，RoPE(1-D/3 轴 MRoPE)+FWHT+2 的幂 scale 的 FP8 量化，按 owner 的 block table 与 group 写入 pool 页(每 block 顺序存放 PAGE*128 编码字节后接 PAGE*4 scale 字节，MX 时 scale 为 4 个 UE8M0 字节)；非 active slot 不写。
Generalization: slots 尾块(5/7/20)、R=2/4/8、PAGE=2/3/4、MX/FP32 scale、1-D 与 3 轴 MRoPE(interleaved/section)、table 多列、非 active slot 保持哨兵值。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: launcher 与 _rope_arguments 逐行取自上游 pool_quantize_write。scale 字节与非写入区域精确比较；FP8 编码逐位相等比例>=99%，其余按 1 个 e4m3 LSB(rtol=0.13，atol=1 个次正规步长)比较反量化值，原因是 libdevice 三角函数/exp/rsqrt 与 torch 存在 ulp 级差异，可能使个别值在舍入边界翻转 1 LSB。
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


# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L22-L195 -----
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


@triton.jit
def _encoded_scale(scale, MX: tl.constexpr):
    bits = scale.to(tl.int32, bitcast=True)
    if MX:
        bits = (bits >> 23) * 0x01010101
    return bits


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


@triton.jit
def _pool_lanes(value_row, Ape, lanes, mask, R: tl.constexpr, BM: tl.constexpr):
    """Softmax over the `R` group members, then the weighted value sum.

    Each member row holds 128 values followed by 128 gate logits.
    """
    gate_row = value_row + 128
    peak = tl.full((BM, 32), float("-inf"), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0)
        peak = tl.maximum(peak, logit + tl.load(Ape + r * 128 + lanes))
    total = tl.zeros((BM, 32), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0)
        total += tldevice.exp(logit + tl.load(Ape + r * 128 + lanes) - peak)
    pooled = tl.zeros((BM, 32), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0)
        weight = tldevice.exp(logit + tl.load(Ape + r * 128 + lanes) - peak) / total
        pooled += tl.load(value_row + r * 256 + lanes, mask, 0) * weight
    return pooled


# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L198-L276 -----
@triton.jit
def _pool_quantize_write_kernel(
    Projection,
    Ape,
    NormWeight,
    Pos,
    Inv,
    Cache,
    CacheWords,
    Table,
    Owners,
    Groups,
    Active,
    slots,
    POS_PLANE,
    POS_STRIDE,
    CACHE_BLOCK,
    TABLE_ROW,
    TABLE_COLS,
    R: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    MX: tl.constexpr,
    THREE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BM: tl.constexpr,
):
    slot = tl.program_id(0) * BM + tl.arange(0, BM)
    in_bounds = slot < slots
    live = in_bounds & tl.load(Active + slot, in_bounds, 0).to(tl.int1)
    slot64 = tl.where(in_bounds, slot, 0).to(tl.int64)
    col = tl.arange(0, 32)[None, :]
    mask = live[:, None]

    # Lanes are gathered as [0:32), [32:64), rotary evens and rotary odds.
    value_row = Projection + slot64[:, None] * (R * 256)
    pooled0 = _pool_lanes(value_row, Ape, col, mask, R, BM)
    pooled1 = _pool_lanes(value_row, Ape, 32 + col, mask, R, BM)
    pooled2 = _pool_lanes(value_row, Ape, 64 + 2 * col, mask, R, BM)
    pooled3 = _pool_lanes(value_row, Ape, 65 + 2 * col, mask, R, BM)
    square = (
        tl.sum(pooled0 * pooled0, 1)
        + tl.sum(pooled1 * pooled1, 1)
        + tl.sum(pooled2 * pooled2, 1)
        + tl.sum(pooled3 * pooled3, 1)
    )
    rstd = tl.rsqrt(square / 128 + EPS)[:, None]
    a0 = (pooled0 * rstd * tl.load(NormWeight + col)).to(tl.bfloat16)
    a1 = (pooled1 * rstd * tl.load(NormWeight + 32 + col)).to(tl.bfloat16)
    even = (pooled2 * rstd * tl.load(NormWeight + 64 + 2 * col)).to(tl.bfloat16)
    odd = (pooled3 * rstd * tl.load(NormWeight + 65 + 2 * col)).to(tl.bfloat16)

    frequency = _rope_frequency(
        Pos, Inv, slot64, live, POS_PLANE, POS_STRIDE, THREE, INTERLEAVED, S0, S1, S2
    )
    q0, q1, q2, q3, scale = _rotate_fwht_quantize(
        a0.to(tl.float32),
        a1.to(tl.float32),
        even.to(tl.float32),
        odd.to(tl.float32),
        frequency,
        BM,
    )

    group = tl.load(Groups + slot64, live, 0).to(tl.int64)
    owner = tl.load(Owners + slot64, live, 0).to(tl.int64)
    column = tl.minimum(tl.maximum(group // PAGE, 0), TABLE_COLS - 1)
    block = tl.load(Table + owner * TABLE_ROW + column, live, 0).to(tl.int64)
    base = block * CACHE_BLOCK
    page_row = group % PAGE
    _store_quant(Cache, base + page_row * 128, q0, q1, q2, q3, live)
    tl.store(
        CacheWords + (base + PAGE * 128 + page_row * 4) // 4,
        _encoded_scale(scale, MX),
        live,
    )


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
def _launch(projection, ape, norm_weight, eps, positions, parameters, cache,
            table, owners, groups, active, mx_scales):
    slots, ratio, dim = projection.shape
    block = 16
    _pool_quantize_write_kernel[(triton.cdiv(slots, block),)](
        projection,
        ape.contiguous(),
        norm_weight,
        positions,
        Cache=cache,
        CacheWords=cache.view(torch.int32),
        Table=table,
        Owners=owners,
        Groups=groups,
        Active=active,
        slots=slots,
        CACHE_BLOCK=cache.stride(0),
        TABLE_ROW=table.stride(0),
        TABLE_COLS=table.shape[1],
        R=ratio,
        PAGE=cache.shape[1],
        EPS=eps,
        MX=mx_scales,
        BM=block,
        enable_fp_fusion=False,
        **_rope_arguments(positions, parameters, projection.device),
    )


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
    actual = codes.view(torch.float8_e4m3fn).float() * scale[:, None]
    expected = expected_codes.view(torch.float8_e4m3fn).float() * scale[:, None]
    torch.testing.assert_close(
        actual, expected, rtol=0.13, atol=scale.max().item() * 2**-9
    )


def _rope_frequency_golden(positions, parameters, device):
    rope = _rope_arguments(positions, parameters, device)
    inv, j = rope["Inv"], torch.arange(32, device=device)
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
    return torch.cos(freq)[:, None, :], torch.sin(freq)[:, None, :]


# ===== launcher / PyTorch golden / 泛化性测试 =====


SENTINEL = 234


def _golden(projection, ape, norm_weight, eps, positions, parameters, cache,
            table, owners, groups, active, mx):
    slots, ratio, dim = projection.shape
    proj = projection.view(slots, ratio, 2, 128)
    weight = torch.softmax(proj[:, :, 1] + ape[None], dim=1)
    pooled = (proj[:, :, 0] * weight).sum(1)
    rstd = torch.rsqrt((pooled * pooled).sum(-1) / 128 + eps)
    a = (pooled * rstd[:, None] * norm_weight[None]).to(torch.bfloat16).float()
    cos, sin = _rope_frequency_golden(positions, parameters, projection.device)
    codes, scale = _rotate_quant_golden(
        a[:, :32], a[:, 32:64], a[:, 64::2], a[:, 65::2], cos, sin
    )
    blocks, page, _ = cache.shape
    flat = torch.full((blocks * page * 132,), SENTINEL, dtype=torch.uint8,
                     device=projection.device)
    column = torch.clamp(groups // page, 0, table.shape[1] - 1)
    rows, code_idx, word_idx, words, row_scale, row_codes = [], [], [], [], [], []
    for s in torch.nonzero(active).flatten().tolist():
        block = int(table[int(owners[s]), int(column[s])])
        row = int(groups[s]) % page
        base = block * page * 132
        off = base + row * 128
        woff = base + page * 128 + row * 4
        bits = int(scale[s].view(torch.int32).item())
        if mx:
            bits = (bits >> 23) * 0x01010101
        flat[off:off + 128] = codes[s]
        flat[woff:woff + 4] = torch.tensor(
            [bits & 255, (bits >> 8) & 255, (bits >> 16) & 255, (bits >> 24) & 255],
            dtype=torch.uint8, device=flat.device)
        rows.append(block * page + row)
        code_idx += list(range(off, off + 128))
        word_idx.append(woff // 4)
        words.append(torch.tensor([bits - (1 << 32) if bits >> 31 else bits],
                                 dtype=torch.int32, device=flat.device))
        row_scale.append(scale[s])
        row_codes.append(codes[s])
    return (flat, torch.tensor(rows, device=flat.device),
            torch.tensor(code_idx, device=flat.device),
            torch.tensor(word_idx, device=flat.device), torch.stack(words),
            torch.stack(row_scale), torch.stack(row_codes))


# ===== launcher / PyTorch golden / 泛化性测试 =====


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((5, 4, 4, True, False, True, (0, 0, 0), [1, 3], 3, 1), id="mx_pos1d_tail"),
        pytest.param((20, 2, 2, False, True, True, (16, 8, 8), [7], 1, 2), id="fp32scale_mrope"),
        pytest.param((7, 8, 3, True, True, False, (16, 16, 0), [4], 2, 3), id="mx_mrope_section_page3"),
    ],
)
def test_pool_quantize_write_kernel(case):
    (slots, ratio, page, mx, three, interleaved, section, inactive, cols, seed) = case
    torch.manual_seed(seed)
    requests, blocks = 2, 3
    projection = torch.randn(slots, ratio, 256, device=DEVICE)
    ape = torch.randn(ratio, 128, device=DEVICE)
    norm_weight = 1.0 + 0.1 * torch.randn(128, device=DEVICE)
    if three:
        positions = torch.randint(0, 4096, (3, slots), device=DEVICE)
    else:
        positions = torch.randint(0, 4096, (slots,), device=DEVICE)
    parameters = {"mrope_section": section, "mrope_interleaved": interleaved}
    cache = torch.full((blocks, page, 132), SENTINEL, dtype=torch.uint8, device=DEVICE)
    table = torch.randint(0, blocks, (requests, cols), dtype=torch.int32, device=DEVICE)
    owners = torch.randint(0, requests, (slots,), dtype=torch.int32, device=DEVICE)
    groups = torch.randint(0, page * cols, (slots,), dtype=torch.int64, device=DEVICE)
    active = torch.ones(slots, dtype=torch.bool, device=DEVICE)
    active[inactive] = False
    _launch(projection, ape, norm_weight, 1e-6, positions, parameters, cache,
            table, owners, groups, active, mx)
    torch.cuda.synchronize(DEVICE)
    expected, rows, code_idx, word_idx, words, row_scale, row_codes = _golden(
        projection, ape, norm_weight, 1e-6, positions, parameters, cache, table,
        owners, groups, active, mx)
    assert cache.shape == (blocks, page, 132) and cache.dtype == torch.uint8
    assert torch.equal(cache.view(-1).view(torch.int32)[word_idx], words)
    actual_codes = cache.view(blocks, page * 132)[:, :page * 128].reshape(-1, 128)[rows]
    _check_fp8(actual_codes, row_scale, row_codes)
    touched = torch.zeros(blocks * page * 132, dtype=torch.bool, device=DEVICE)
    touched[code_idx] = True
    touched[word_idx.repeat_interleave(4) * 4 + torch.arange(4, device=DEVICE)] = True
    assert torch.equal(cache.view(-1)[~touched], expected[~touched])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
