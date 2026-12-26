# SPDX-License-Identifier: Apache-2.0
"""_update_prefill 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/summary_update.py#L286
Local source: upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L286 (commit 59e27f2)
Semantics: Prefill-step CSA summary update. _build_prefill_groups writes [rows, 10] metadata per token row: a head row (first row of its request or position % 8 == 0) covers the run of up to eight rows of its request and eight-token region, recording region = slot // 8, the first valid row offset and the eight row ids (-1 for rows with slot < 0 or outside the group). _update_prefill, one program per metadata row, summarizes only groups holding the region's eighth row: it replays the ring rows at positions [position(head) - first, position(head)), accumulates the group's valid key/z rows in order and stores the online-softmax summary as BF16 then FP8 e4m3 bytes at slot region * 8 of the mean cache. _write_ring then stores every row with a ring slot >= 0 as BF16 [key | z] into ring row slot.
Generalization: 3 variants: two requests whose rows straddle region boundaries with one skipped slot; a full eight-row region; FP16 key/z with dim stride 2, a partially valid closing group and a strided mean cache.
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Helpers (_maximum, _accumulate, _store_summary, _replay_ring), _build_prefill_groups with its host launcher build_prefill_groups, _update_prefill and _write_ring are sliced verbatim; the body launcher mirrors update_prefill. Metadata and ring bytes are compared exactly. The FP8 summary is compared after dequantization with rtol 0.13 / atol 2e-3 (one FP8 e4m3 ulp) and additionally at least 99% of the bytes must match the golden bits, so only rare one-ulp rounding flips caused by FP32 exp/summation order differences are tolerated.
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
# ----- upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L20-L68 -----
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


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L234-L282 -----
@triton.jit
def _build_prefill_groups(
    Slots,
    Positions,
    Owners,
    QueryStart,
    Metadata,
    POSITION_STRIDE: tl.constexpr,
):
    # One program per token row. A group is the run of one request's rows in
    # an eight-token region; its first row writes the metadata, others -1.
    row = tl.program_id(0)
    output = Metadata + row.to(tl.int64) * 10
    owner = tl.load(Owners + row)
    start = tl.load(QueryStart + owner)
    end = tl.load(QueryStart + owner + 1)
    position = tl.load(Positions + row * POSITION_STRIDE)
    head = (row == start) | (position % 8 == 0)
    offset = tl.arange(0, 8)
    step = offset - position % 8
    rows = row + step
    in_group = head & (step >= 0) & (rows < end)
    slot = tl.load(Slots + rows, in_group, other=-1)
    valid = in_group & (slot >= 0)
    first = tl.min(tl.where(valid, offset, 8), 0)
    region = tl.max(tl.where(valid, slot // 8, -1), 0)
    tl.store(output, tl.where(first < 8, region, -1))
    tl.store(output + 1, first)
    tl.store(output + 2 + offset, tl.where(valid, rows, -1).to(tl.int64))


def build_prefill_groups(slots, positions, owners, query_start_loc) -> torch.Tensor:
    """Summary update metadata on device, without host slots or a sync.

    Returns `[rows, 10]` metadata `[region, first offset, rows[8]]`;
    non-head rows have region -1.
    """
    rows = slots.shape[0]
    metadata = torch.empty((rows, 10), dtype=torch.int64, device=slots.device)
    if rows:
        _build_prefill_groups[(rows,)](
            slots,
            positions,
            owners,
            query_start_loc,
            metadata,
            positions.stride(0),
        )
    return metadata


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L285-L356 -----
@triton.jit
def _update_prefill(
    Key,
    Z,
    Metadata,
    Positions,
    RingBase,
    Mean,
    Ring,
    POSITION_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
    KEY_DIM_STRIDE: tl.constexpr,
    Z_ROW_STRIDE: tl.constexpr,
    Z_DIM_STRIDE: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    metadata = Metadata + tl.program_id(0) * 10
    region = tl.load(metadata)
    # Only a group holding its region's eighth row closes the region.
    if (region >= 0) & (tl.load(metadata + 9) >= 0):
        first = tl.load(metadata + 1)
        head = tl.load(metadata + 2 + first)
        dim = tl.arange(0, 256)
        # Rows before ``first`` were stored by an earlier step.
        position = tl.load(Positions + head * POSITION_STRIDE)
        numerator, denominator, maximum = _replay_ring(
            Ring,
            tl.load(RingBase + head),
            position - first,
            position,
            dim,
            RING_CAPACITY,
        )
        for offset in range(8):
            row = tl.load(metadata + 2 + offset)
            valid = row >= 0
            key = tl.load(
                Key + row * KEY_ROW_STRIDE + dim * KEY_DIM_STRIDE, mask=valid, other=0
            ).to(tl.float32)
            z = tl.load(
                Z + row * Z_ROW_STRIDE + dim * Z_DIM_STRIDE, mask=valid, other=0
            ).to(tl.float32)
            updated = _accumulate(numerator, denominator, maximum, key, z)
            numerator = tl.where(valid, updated[0], numerator)
            denominator = tl.where(valid, updated[1], denominator)
            maximum = tl.where(valid, updated[2], maximum)
        _store_summary(
            Mean, region * 8, dim, numerator, denominator, MEAN_BLOCK, BLOCK_SIZE
        )


@triton.jit
def _write_ring(
    Key,
    Z,
    RingSlots,
    Ring,
    KEY_ROW_STRIDE: tl.constexpr,
    KEY_DIM_STRIDE: tl.constexpr,
    Z_ROW_STRIDE: tl.constexpr,
    Z_DIM_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(RingSlots + row)
    if slot >= 0:
        dim = tl.arange(0, 256)
        key = tl.load(Key + row * KEY_ROW_STRIDE + dim * KEY_DIM_STRIDE)
        z = tl.load(Z + row * Z_ROW_STRIDE + dim * Z_DIM_STRIDE)
        tl.store(Ring + slot * 512 + dim, key.to(tl.bfloat16))
        tl.store(Ring + slot * 512 + 256 + dim, z.to(tl.bfloat16))



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 update_prefill 的启动逻辑；metadata 由 build_prefill_groups 生成）=====
def _launch(key, z, metadata, positions, ring_base, ring_slots, mean, ring, capacity):
    rows = metadata.shape[0]
    if not rows:
        return
    strides = (key.stride(0), key.stride(2), z.stride(0), z.stride(2))
    _update_prefill[(rows,)](
        key,
        z,
        metadata,
        positions,
        ring_base,
        mean,
        ring,
        positions.stride(0),
        *strides,
        capacity,
        mean.stride(0),
        mean.shape[1] * 8,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _write_ring[(ring_slots.shape[0],)](key, z, ring_slots, ring, *strides, num_warps=4)


# ===== PyTorch golden reference =====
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
    # all bytes must match exactly.
    a = actual.view(torch.float8_e4m3fn).float()
    g = ref.view(torch.float8_e4m3fn).float()
    assert torch.isfinite(a).all() and torch.isfinite(g).all()
    torch.testing.assert_close(a, g, rtol=0.13, atol=2e-3)
    assert (actual == ref).float().mean() >= 0.99


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _golden_meta(slots, positions, owners, query_start_loc):
    # [rows, 10] = [region, first offset, rows[8]]; non-head rows hold region -1.
    rows = slots.shape[0]
    meta = torch.full((rows, 10), -1, dtype=torch.int64)
    for row in range(rows):
        owner = int(owners[row])
        start, end = int(query_start_loc[owner]), int(query_start_loc[owner + 1])
        pos = int(positions[row])
        first, region = 8, -1
        for offset in range(8):
            step = offset - pos % 8
            r = row + step
            in_group = (row == start or pos % 8 == 0) and step >= 0 and r < end
            slot = int(slots[r]) if in_group else -1
            if in_group and slot >= 0:
                first = min(first, offset)
                region = max(region, slot // 8)
                meta[row, 2 + offset] = r
        meta[row, 0] = region if first < 8 else -1
        meta[row, 1] = first
    return meta


def _golden(key, z, metadata, positions, ring_base, ring_slots, mean_flat, mean, ring,
            capacity):
    # Summaries first (every ring read precedes the ring writes), then _write_ring.
    out_mean = mean_flat.clone()
    out_ring = ring.clone()
    block = mean.shape[1] * 8
    for row in range(metadata.shape[0]):
        region, first = int(metadata[row, 0]), int(metadata[row, 1])
        rows8 = metadata[row, 2:10].tolist()
        if region < 0 or rows8[7] < 0:
            continue
        head = rows8[first]
        position = int(positions[head])
        num, den, mx = _replay(ring, int(ring_base[head]), position - first, position,
                               capacity)
        for r in rows8:
            valid = r >= 0
            k = key[r, 0].float() if valid else torch.zeros_like(num)
            zz = z[r, 0].float() if valid else torch.zeros_like(num)
            new = _accumulate(num, den, mx, k, zz)
            num = torch.where(valid, new[0], num)
            den = torch.where(valid, new[1], den)
            mx = torch.where(valid, new[2], mx)
        slot = region * 8
        address = slot // block * mean.stride(0) + slot % block // 8 * 256
        out_mean[address:address + 256] = _summary(num, den)
    for row in range(ring_slots.shape[0]):
        slot = int(ring_slots[row])
        if slot >= 0:
            out_ring[slot, :256] = key[row, 0].to(torch.bfloat16)
            out_ring[slot, 256:] = z[row, 0].to(torch.bfloat16)
    return out_ring, out_mean


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(starts=[5, 16], lengths=[6, 8], skipped=(1,), cap=8, fp16=False,
                          strided=False), id="two_requests_boundary"),
        pytest.param(dict(starts=[0], lengths=[8], skipped=(), cap=8, fp16=False,
                          strided=False), id="full_region"),
        pytest.param(dict(starts=[24, 40], lengths=[8, 3], skipped=(1, 2), cap=8, fp16=True,
                          strided=True), id="partial_close_fp16"),
    ],
)
def test_update_prefill(case):
    dev = "cuda"
    torch.manual_seed(0)
    positions, owners, qsl = [], [], [0]
    for request, (start, length) in enumerate(zip(case["starts"], case["lengths"])):
        positions += list(range(start, start + length))
        owners += [request] * length
        qsl.append(qsl[-1] + length)
    rows, requests = len(positions), len(case["starts"])
    slots = [p if r not in case["skipped"] else -1 for r, p in enumerate(positions)]
    ring_base = [16 * o for o in owners]
    ring_slots = [ring_base[r] + positions[r] % case["cap"] if slots[r] >= 0 else -1
                  for r in range(rows)]
    dtype = torch.float16 if case["fp16"] else torch.bfloat16
    width = 512 if case["fp16"] else 256
    key = torch.randn(rows, 1, width, device=dev).to(dtype)
    z = torch.randn(rows, 1, width, device=dev).to(dtype)
    if case["fp16"]:
        key, z = key[:, :, ::2], z[:, :, ::2]
    regions, block_bytes = 4, 4 * 256 + (64 if case["strided"] else 0)
    mean_flat = torch.randn(2 * block_bytes, device=dev).to(torch.float8_e4m3fn)
    mean = mean_flat.view(torch.uint8).as_strided((2, regions, 256),
                                                   (block_bytes, 256, 1))
    ring = torch.randn(64, 512, device=dev).to(torch.bfloat16)
    dev_of = lambda values, kind: torch.tensor(values, device=dev, dtype=kind)
    slots_t, positions_t = dev_of(slots, torch.int32), dev_of(positions, torch.int64)
    owners_t, qsl_t = dev_of(owners, torch.int32), dev_of(qsl, torch.int32)
    metadata = build_prefill_groups(slots_t, positions_t, owners_t, qsl_t)
    _launch(key, z, metadata, positions_t, dev_of(ring_base, torch.int32),
            dev_of(ring_slots, torch.int32), mean, ring, case["cap"])
    torch.cuda.synchronize()
    assert metadata.shape == (rows, 10) and metadata.dtype == torch.int64
    torch.testing.assert_close(metadata, _golden_meta(slots_t, positions_t, owners_t,
                                                       qsl_t).to(dev), rtol=0, atol=0)
    ref_ring, ref_mean = _golden(key, z, metadata, positions_t, dev_of(ring_base, torch.int32),
                                 dev_of(ring_slots, torch.int32), mean_flat.view(torch.uint8),
                                 mean, ring, case["cap"])
    assert ring.shape == (64, 512) and ring.dtype == torch.bfloat16
    assert torch.isfinite(ring).all()
    torch.testing.assert_close(ring, ref_ring, rtol=0, atol=0)
    assert mean_flat.dtype == torch.float8_e4m3fn and mean.shape == (2, regions, 256)
    _check_fp8(mean_flat.view(torch.uint8), ref_mean)
