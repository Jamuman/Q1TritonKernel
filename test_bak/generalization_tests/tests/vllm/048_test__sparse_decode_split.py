# SPDX-License-Identifier: Apache-2.0
"""_sparse_decode_split 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/sparse_decode_attention.py#L24
Local source: upstream_repos/vllm/vllm/models/step5/common/ops/sparse_decode_attention.py#L24 (commit 59e27f2)
Semantics: Decode attention read directly from paged KV for one (token, KV group) row per program and one split of the row's selected regions. Only the trailing min(position // 8 + 1, R) region slots are live; each live region covers its eight tokens (region * 8 + j, token <= position) whose pages come from block_table[request, token // block]. Logits are q k^T * scale * log2(e) (K scale folded in for FP8 caches), the online softmax runs in base 2 and the probabilities are cast to the V dtype (FP16 for FP8 caches) before the V matmul (V scale folded into the output). With SPLITS == 1 the normalized output is rounded to the output dtype and multiplied by a headwise sigmoid gate; otherwise per-split normalized partials and base-2 LSE are written and _sparse_decode_combine merges them. Inactive rows produce zeros (also cleared when clear_inactive).
Generalization: 4 variants: FP8 cache with one split, gate and an inactive row; FP8 cache with two KV groups, four splits, a dropped (-1) region and block 16; BF16 cache with query_len 3 (rows of one request), two splits and clear_inactive off; FP8 cache with three splits, FP16 output and an inactive row. Tiny shapes (rows <= 4, heads 2-4, 5 pages).
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Kernels _sparse_decode_split, _sparse_decode_combine and _gate are sliced verbatim; the launcher mirrors sparse_decode_attention with the PDL launch option disabled (USE_PDL False, launch_pdl not passed). Output tolerance follows the SKILL defaults for the intermediate precision: BF16 path 3e-2, FP8 path (FP16 probabilities) 2e-2, FP32 output 1e-2; per-split LSE is compared with rtol/atol 1e-4 and -inf entries exactly. Golden uses float64 softmax.
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
import math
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
# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_decode_attention.py#L23-L174 -----
@triton.jit(do_not_specialize=["SCALE"])
def _sparse_decode_split(
    Q,
    Cache,
    Regions,
    Table,
    Positions,
    Active,
    KScale,
    VScale,
    Partial,
    Lse,
    Output,
    Gate,
    SCALE,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    CLEAR_INACTIVE: tl.constexpr,
    GATED: tl.constexpr,
    GATE_ROW: tl.constexpr,
    GATE_HEAD: tl.constexpr,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    CACHE_PAGE: tl.constexpr,
    CACHE_GROUP: tl.constexpr,
    CACHE_TOKEN: tl.constexpr,
    REGION_ROW: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    GROUPS: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    REGION_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SPLITS: tl.constexpr,
    FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    # Row r is KV group r % GROUPS; its request is r // ROWS_PER_REQUEST.
    row = tl.program_id(0)
    split = tl.program_id(1)
    group = row % GROUPS
    request = row // ROWS_PER_REQUEST
    position = tl.load(Positions + row)
    active = tl.load(Active + row) != 0
    # Selections are left-padded with -1 and hold all history below the
    # budget, so only the trailing min(position / 8 + 1, R) slots are live.
    live = tl.minimum(tl.maximum(position, 0) // 8 + 1, REGION_COUNT)
    live_start = REGION_COUNT - live
    chunk = (live + SPLITS - 1) // SPLITS
    first = live_start + split * chunk
    last = tl.minimum(first + chunk, REGION_COUNT)

    m = tl.arange(0, BLOCK_M)
    # 192 = 3 x 64: equal-shape pieces share one layout, so the gather
    # addresses are computed once for all six K/V loads.
    d = tl.arange(0, 64)
    q_base = Q + row.to(tl.int64) * Q_ROW + m[:, None] * Q_HEAD + d[None, :]
    q_mask = (m < HEADS)[:, None]
    q0 = tl.load(q_base, q_mask, other=0.0)
    q1 = tl.load(q_base + 64, q_mask, other=0.0)
    q2 = tl.load(q_base + 128, q_mask, other=0.0)
    if FP8:
        # E4M3 -> FP16 is a native conversion (E4M3 -> BF16 goes via FP32).
        q0, q1, q2 = q0.to(tl.float16), q1.to(tl.float16), q2.to(tl.float16)
    # FP8 -> FP16 is exact; the K scale folds into the logits and the V scale
    # into the partial output instead of rescaling every element.
    scale = SCALE * 1.4426950408889634
    v_scale = 1.0
    if FP8:
        scale = scale * tl.load(KScale)
        v_scale = tl.load(VScale)

    maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    total = tl.zeros((BLOCK_M,), tl.float32)
    acc0 = tl.zeros((BLOCK_M, 64), tl.float32)
    acc1 = tl.zeros((BLOCK_M, 64), tl.float32)
    acc2 = tl.zeros((BLOCK_M, 64), tl.float32)
    lane = tl.arange(0, 64)
    cache = Cache + group * CACHE_GROUP
    # Eight regions (64 tokens) per tile.
    for tile in range(first, last, 8):
        slot = tile + lane // 8
        region = tl.load(
            Regions + row.to(tl.int64) * REGION_ROW + slot,
            (slot < last) & active,
            other=-1,
        )
        token = tl.maximum(region, 0) * 8 + lane % 8
        valid = (region >= 0) & (token <= position)
        page = tl.load(
            Table + request * TABLE_ROW + token // BLOCK_SIZE, valid, other=0
        )
        base = (
            cache + page.to(tl.int64) * CACHE_PAGE + (token % BLOCK_SIZE) * CACHE_TOKEN
        )[:, None] + d[None, :]
        mask = valid[:, None]
        k0 = tl.load(base, mask, other=0.0)
        k1 = tl.load(base + 64, mask, other=0.0)
        k2 = tl.load(base + 128, mask, other=0.0)
        v0 = tl.load(base + 192, mask, other=0.0)
        v1 = tl.load(base + 256, mask, other=0.0)
        v2 = tl.load(base + 320, mask, other=0.0)
        if FP8:
            k0, k1, k2 = k0.to(tl.float16), k1.to(tl.float16), k2.to(tl.float16)
            v0, v1, v2 = v0.to(tl.float16), v1.to(tl.float16), v2.to(tl.float16)
        scores = tl.dot(q0, tl.trans(k0))
        scores = tl.dot(q1, tl.trans(k1), scores)
        scores = tl.dot(q2, tl.trans(k2), scores)
        scores = tl.where(valid[None, :], scores * scale, -float("inf"))
        updated = tl.maximum(maximum, tl.max(scores, 1))
        pivot = tl.where(updated == -float("inf"), 0.0, updated)
        alpha = tl.exp2(maximum - pivot)
        weights = tl.exp2(scores - pivot[:, None])
        total = total * alpha + tl.sum(weights, 1)
        probs = weights.to(v0.dtype)
        acc0 = tl.dot(probs, v0, acc0 * alpha[:, None])
        acc1 = tl.dot(probs, v1, acc1 * alpha[:, None])
        acc2 = tl.dot(probs, v2, acc2 * alpha[:, None])
        maximum = updated

    keep = m < HEADS
    out = Output + row.to(tl.int64) * OUT_ROW + m[:, None] * OUT_HEAD + d[None, :]
    clear = CLEAR_INACTIVE & ~active
    inverse = tl.where(total > 0, v_scale / tl.maximum(total, 1e-30), 0.0)
    store = keep[:, None]
    if SPLITS == 1:
        inverse = tl.where(clear, 0.0, inverse)
        sigmoid = _gate(
            Gate, row // GROUPS, group * HEADS + m, keep, GATED, GATE_ROW, GATE_HEAD
        )[:, None]
        dtype = Output.dtype.element_ty
        inverse = inverse[:, None]
        value0 = (acc0 * inverse).to(dtype).to(tl.float32) * sigmoid
        value1 = (acc1 * inverse).to(dtype).to(tl.float32) * sigmoid
        value2 = (acc2 * inverse).to(dtype).to(tl.float32) * sigmoid
        tl.store(out, value0.to(dtype), store)
        tl.store(out + 64, value1.to(dtype), store)
        tl.store(out + 128, value2.to(dtype), store)
    else:
        lse = tl.where(
            total > 0, maximum + tl.log2(tl.maximum(total, 1e-30)), -float("inf")
        )
        out_row = row.to(tl.int64) * SPLITS * HEADS + split * HEADS + m
        tl.store(Lse + out_row, lse, keep)
        partial = Partial + out_row[:, None] * 192 + d[None, :]
        inverse = inverse[:, None]
        tl.store(partial, acc0 * inverse, store)
        tl.store(partial + 64, acc1 * inverse, store)
        tl.store(partial + 128, acc2 * inverse, store)


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_decode_attention.py#L177-L229 -----
@triton.jit
def _sparse_decode_combine(
    Partial,
    Lse,
    Active,
    Output,
    Gate,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    HEADS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    CLEAR_INACTIVE: tl.constexpr,
    GROUPS: tl.constexpr,
    GATED: tl.constexpr,
    GATE_ROW: tl.constexpr,
    GATE_HEAD: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.arange(0, BLOCK_S)
    d = tl.arange(0, 256)
    partial_row = (row.to(tl.int64) * SPLITS + split) * HEADS + head
    lse = tl.load(Lse + partial_row, split < SPLITS, other=-float("inf"))
    maximum = tl.max(lse, 0)
    weight = tl.where(lse > -float("inf"), tl.exp2(lse - maximum), 0.0)
    weight = weight / tl.maximum(tl.sum(weight, 0), 1e-30)
    partial = tl.load(
        Partial + partial_row[:, None] * 192 + d[None, :],
        (split[:, None] < SPLITS) & (d[None, :] < 192),
        other=0.0,
    )
    merged = tl.sum(tl.where(weight[:, None] > 0, partial * weight[:, None], 0.0), 0)
    if CLEAR_INACTIVE:
        merged = tl.where(tl.load(Active + row) != 0, merged, 0.0)
    dtype = Output.dtype.element_ty
    sigmoid = _gate(
        Gate,
        row // GROUPS,
        row % GROUPS * HEADS + head,
        True,
        GATED,
        GATE_ROW,
        GATE_HEAD,
    )
    tl.store(
        Output + row.to(tl.int64) * OUT_ROW + head * OUT_HEAD + d,
        (merged.to(dtype).to(tl.float32) * sigmoid).to(dtype),
        d < 192,
    )


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_decode_attention.py#L232-L241 -----
@triton.jit
def _gate(Gate, token, head, mask, GATED: tl.constexpr, GATE_ROW, GATE_HEAD):
    """Headwise sigmoid gate, rounded like the unfused gate kernel (1 if off)."""
    if GATED:
        gate = tl.load(
            Gate + token.to(tl.int64) * GATE_ROW + head * GATE_HEAD, mask, other=0.0
        ).to(tl.float32)
        sigmoid = tl.div_rn(1.0, 1.0 + tldevice.exp(-gate))
        return sigmoid.to(Gate.dtype.element_ty).to(tl.float32)
    return tl.full(head.shape, 1.0, tl.float32)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 sparse_decode_attention 的启动逻辑；PDL 关闭）=====
def _launch(query, cache, regions, block_table, positions, active, output, scale, splits,
            clear_inactive=True, k_scale=None, v_scale=None, gate=None, query_len=1):
    # query/output: [rows, heads, 192] with rows = tokens * G;
    # cache: [pages, G, block, 384] (K then V); regions: [rows, R] region ids (-1 unused);
    # positions/active: per row. Returns the per-(row, split, head) base-2 LSE.
    rows, heads, dim = query.shape
    groups = cache.shape[1]
    assert dim == 192 and cache.shape[-1] == 384 and heads <= 16
    assert query.stride(2) == output.stride(2) == cache.stride(3) == 1
    assert regions.stride(1) == 1 and rows == regions.shape[0]
    fp8 = cache.dtype in (torch.uint8, torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    partial = torch.empty(
        (rows * splits * heads if splits > 1 else 1, 192),
        dtype=torch.float32,
        device=query.device,
    )
    lse = torch.empty(partial.shape[0], dtype=torch.float32, device=query.device)
    gate_strides = (gate.stride(0), gate.stride(1)) if gate is not None else (0, 0)
    _sparse_decode_split[(rows, splits)](
        query, cache, regions, block_table, positions, active, k_scale, v_scale,
        partial, lse, output, gate, scale,
        output.stride(0), output.stride(1), clear_inactive, gate is not None,
        *gate_strides,
        query.stride(0), query.stride(1),
        cache.stride(0), cache.stride(1), cache.stride(2),
        regions.stride(0), block_table.stride(0),
        groups, groups * query_len, heads, 16, regions.shape[1], cache.shape[2], splits,
        fp8, False,
        num_warps=4,
    )
    if splits > 1:
        _sparse_decode_combine[(rows, heads)](
            partial, lse, active, output, gate,
            output.stride(0), output.stride(1), heads, splits,
            triton.next_power_of_2(splits), clear_inactive, groups, gate is not None,
            *gate_strides, False,
            num_warps=4,
        )
    return lse


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== PyTorch golden reference =====
def _golden(query, cache, regions, block_table, positions, active, scale, groups, query_len,
            k_scale, v_scale, gate, splits):
    # Attention of every (token, KV group) row over the tokens of its live selected
    # regions (region id * 8 + j, token <= position), softmax in float64, scales
    # folded as the kernel does (K scale into logits, V scale into the output).
    rows, heads, _ = query.shape
    block, R = cache.shape[2], regions.shape[1]
    q = query.float().double()
    c = cache.float().double()
    out = torch.zeros(rows, heads, 192, dtype=torch.float64, device=query.device)
    lse = torch.full((rows * splits * heads,), float("-inf"), dtype=torch.float64,
                     device=query.device)
    for r in range(rows):
        pos, req, g = int(positions[r]), r // (groups * query_len), r % groups
        if not bool(active[r]):
            continue
        live = min(max(pos, 0) // 8 + 1, R)
        chunk = (live + splits - 1) // splits
        parts = []
        for s in range(splits):
            first = R - live + s * chunk
            last = min(first + chunk, R)
            tokens = sorted(reg * 8 + j for reg in regions[r, first:last].tolist()
                            if reg >= 0 for j in range(8) if reg * 8 + j <= pos)
            if not tokens:
                continue
            t = torch.tensor(tokens, device=query.device)
            page = block_table[req, t // block].long()
            kv = c[page, g, t % block]  # [T, 384]
            logits = scale * k_scale * (q[r] @ kv[:, :192].T)  # [heads, T]
            m = logits.max(dim=1).values
            p = torch.exp(logits - m[:, None])
            total = p.sum(dim=1)
            parts.append((m + total.log(), p @ (kv[:, 192:] * v_scale) / total[:, None]))
            base = r * splits * heads + s * heads
            lse[base:base + heads] = (m + total.log()) / math.log(2)
        weight = torch.softmax(torch.stack([part[0] for part in parts]), dim=0)
        out[r] = torch.einsum("sh,shd->hd", weight, torch.stack([part[1] for part in parts]))
        if gate is not None:
            sigmoid = torch.sigmoid(gate[r // groups, g * heads:g * heads + heads].double())
            out[r] = out[r] * sigmoid[:, None]
    return out, lse


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _region_rows(positions, R, drop=()):
    # Sorted region ids [0 .. position // 8] (current region last), left-padded with -1;
    # `drop` removes regions from the live window.
    regions = torch.full((len(positions), R), -1, dtype=torch.int32)
    for r, pos in enumerate(positions):
        ids = list(range(pos // 8 + 1))[-R:]
        for d in drop:
            ids[d] = -1
        regions[r, R - len(ids):] = torch.tensor(ids, dtype=torch.int32)
    return regions.to("cuda")


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(tokens=2, groups=1, heads=4, R=4, block=8, positions=[27, 3],
                          splits=1, fp8=True, gated=True, clear=True, inactive=(1,),
                          query_len=1, drop=(), dtype="bfloat16"), id="fp8_split1_gated"),
        pytest.param(dict(tokens=1, groups=2, heads=4, R=6, block=16, positions=[45, 45],
                          splits=4, fp8=True, gated=False, clear=True, inactive=(),
                          query_len=1, drop=(2,), dtype="float32"), id="fp8_split4_dropped"),
        pytest.param(dict(tokens=3, groups=1, heads=2, R=5, block=8, positions=[39, 40, 41],
                          splits=2, fp8=False, gated=True, clear=False, inactive=(),
                          query_len=3, drop=(), dtype="bfloat16"), id="bf16_split2_mtp"),
        pytest.param(dict(tokens=2, groups=1, heads=4, R=8, block=8, positions=[11, 71],
                          splits=3, fp8=True, gated=True, clear=False, inactive=(1,),
                          query_len=1, drop=(), dtype="float16"), id="fp8_split3_inactive"),
    ],
)
def test_sparse_decode_split(case):
    dev = "cuda"
    torch.manual_seed(0)
    tokens, groups, heads, R, block = (case[k] for k in ("tokens", "groups", "heads", "R", "block"))
    rows = tokens * groups
    positions = torch.tensor(case["positions"], device=dev, dtype=torch.int64)
    active = torch.ones(rows, dtype=torch.bool, device=dev)
    for r in case["inactive"]:
        active[r] = False
    regions = _region_rows(case["positions"], R, case["drop"])
    requests = tokens // case["query_len"]
    pages = 5
    cols = triton.cdiv(max(case["positions"]) + 1, block)
    block_table = torch.randint(0, pages, (requests, cols), device=dev, dtype=torch.int32)
    cache = torch.randn(pages, groups, block, 384, device=dev)
    cache = cache.to(torch.float8_e4m3fn) if case["fp8"] else cache.to(torch.bfloat16)
    query = torch.randn(rows, heads, 192, device=dev)
    query = query.to(torch.float16) if case["fp8"] else query.to(torch.bfloat16)
    out_dtype = {"float32": torch.float32, "float16": torch.float16,
                 "bfloat16": torch.bfloat16}[case["dtype"]]
    output = torch.empty(rows, heads, 192, device=dev, dtype=out_dtype)
    k_scale, v_scale = (torch.empty(1, device=dev).uniform_(0.5, 2.0) for _ in range(2))
    gate = torch.randn(tokens, groups * heads, device=dev) if case["gated"] else None
    scale = 192 ** -0.5
    lse = _launch(query, cache, regions, block_table, positions, active, output, scale,
                  case["splits"], clear_inactive=case["clear"], k_scale=k_scale,
                  v_scale=v_scale, gate=gate, query_len=case["query_len"])
    torch.cuda.synchronize()
    ref, ref_lse = _golden(query, cache, regions, block_table, positions, active, scale,
                           groups, case["query_len"], k_scale.item(), v_scale.item(), gate,
                           case["splits"])
    assert output.shape == (rows, heads, 192) and output.dtype == out_dtype
    assert torch.isfinite(output).all()
    rtol, atol = {"float32": (1e-2, 1e-2), "float16": (2e-2, 2e-2),
                  "bfloat16": (3e-2, 3e-2)}[case["dtype"]]
    torch.testing.assert_close(output.float(), ref.float(), rtol=rtol, atol=atol)
    if case["splits"] > 1:
        assert torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse))
        finite = ~torch.isneginf(ref_lse)
        torch.testing.assert_close(lse[finite], ref_lse[finite].float(), rtol=1e-4, atol=1e-4)
