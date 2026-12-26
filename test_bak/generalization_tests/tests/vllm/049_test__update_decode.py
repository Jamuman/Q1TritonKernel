# SPDX-License-Identifier: Apache-2.0
"""_update_decode 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/summary_update.py#L104
Local source: upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L104 (commit 59e27f2)
Semantics: Decode-step CSA region summary update, one program per token row. A row with slot >= 0 and ring base >= 0 either stores its [key | z] row (BF16, 256 + 256) into the circular ring row base + position % capacity (open region), or, when position % 8 == 7, replays the seven ring rows at positions [position - 7, position) in order, accumulates the current row, and writes the online-softmax summary num / max(den, 1e-20) as BF16 then FP8 e4m3 bytes into the mean cache [B, R, 256] at block offset slot // (R * 8), region offset (slot % (R * 8)) // 8. Rows with slot < 0 or base < 0 do nothing.
Generalization: 3 variants: mixed open rows, three closing rows and a skipped slot; ring capacity 4 (replay wraps around the ring) with a negative ring base and a strided mean cache; closing rows whose slots land in higher mean blocks. Key/Z use a row stride of 512.
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Helpers _maximum, _accumulate, _store_summary, _replay_ring, _update_decode_values and the kernel are sliced verbatim; launcher mirrors update_decode. Ring bytes are compared exactly. The FP8 summary is compared after dequantization with rtol 0.13 / atol 2e-3 (one FP8 e4m3 ulp) and additionally at least 99% of the bytes must match the golden bits, so only rare one-ulp rounding flips caused by FP32 exp/summation order differences are tolerated.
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
# ----- upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L20-L134 -----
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


@triton.jit
def _update_decode(
    Key,
    Z,
    Slots,
    Positions,
    RingBase,
    Mean,
    Ring,
    KEY_STRIDE: tl.constexpr,
    Z_STRIDE: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    dim = tl.arange(0, 256)
    key = tl.load(Key + row * KEY_STRIDE + dim).to(tl.float32)
    z = tl.load(Z + row * Z_STRIDE + dim).to(tl.float32)
    _update_decode_values(
        tl.load(Slots + row),
        tl.load(Positions + row),
        tl.load(RingBase + row),
        dim,
        key,
        z,
        Mean,
        Ring,
        RING_CAPACITY,
        MEAN_BLOCK,
        BLOCK_SIZE,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 update_decode / summary_layout 的启动逻辑）=====
def _launch(key, z, slots, positions, ring_base, mean, ring, capacity):
    if slots.numel():
        _update_decode[(slots.numel(),)](
            key,
            z,
            slots,
            positions,
            ring_base,
            mean,
            ring,
            key.stride(0),
            z.stride(0),
            capacity,
            mean.stride(0),
            mean.shape[1] * 8,
            num_warps=4,
            enable_fp_fusion=False,
        )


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


def _golden(key, z, slots, positions, ring_base, mean_flat, mean, ring, capacity):
    out_ring = ring.clone()
    out_mean = mean_flat.clone()
    block = mean.shape[1] * 8
    for row in range(slots.numel()):
        slot, position, base = int(slots[row]), int(positions[row]), int(ring_base[row])
        if slot < 0 or base < 0:
            continue
        if position % 8 == 7:
            num, den, mx = _replay(ring, base, position - 7, position, capacity)
            num, den, _ = _accumulate(num, den, mx, key[row].float(), z[row].float())
            address = slot // block * mean.stride(0) + slot % block // 8 * 256
            out_mean[address:address + 256] = _summary(num, den)
        else:
            ring_row = base + position % capacity
            out_ring[ring_row, :256] = key[row].to(torch.bfloat16)
            out_ring[ring_row, 256:] = z[row].to(torch.bfloat16)
    return out_ring, out_mean


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _build(positions, slots, bases, strided, dev):
    # Key/Z rows use a row stride of 512 (first head of a two-head tensor); the mean
    # cache is a [4, 4, 256] view of a flat byte buffer whose blocks are either
    # tightly packed or 64 bytes apart.
    rows, regions = len(positions), 4
    block_bytes = regions * 256 + (64 if strided else 0)
    mean_flat = torch.randn(4 * block_bytes, device=dev).to(torch.float8_e4m3fn)
    mean_flat = mean_flat.view(torch.uint8)
    mean = mean_flat.as_strided((4, regions, 256), (block_bytes, 256, 1))
    key = torch.randn(rows, 2, 256, device=dev).to(torch.bfloat16)[:, 0]
    z = torch.randn(rows, 2, 256, device=dev).to(torch.bfloat16)[:, 0]
    ring = torch.randn(64, 512, device=dev).to(torch.bfloat16)
    return key, z, mean_flat, mean, ring


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(positions=[3, 7, 12, 15, 20, 23], slots=[3, 7, -1, 15, 20, 23],
                          bases=[0] * 6, cap=8, strided=False), id="mixed_open_closed"),
        pytest.param(dict(positions=[5, 7, 8, 13, 31], slots=[5, 7, 8, 13, 31],
                          bases=[0, 0, -1, 0, 0], cap=4, strided=True),
                     id="wrap_capacity_strided"),
        pytest.param(dict(positions=[39, 47, 95], slots=[39, 47, 95], bases=[8, 8, 8],
                          cap=8, strided=False), id="higher_blocks"),
    ],
)
def test_update_decode(case):
    dev = "cuda"
    torch.manual_seed(0)
    positions, slots, bases = case["positions"], case["slots"], case["bases"]
    key, z, mean_flat, mean, ring = _build(positions, slots, bases, case["strided"], dev)
    slots_t = torch.tensor(slots, device=dev, dtype=torch.int32)
    positions_t = torch.tensor(positions, device=dev, dtype=torch.int64)
    ring_base = torch.tensor(bases, device=dev, dtype=torch.int32)
    _launch(key, z, slots_t, positions_t, ring_base, mean, ring, case["cap"])
    torch.cuda.synchronize()
    ref_ring, ref_mean = _golden(key, z, slots_t, positions_t, ring_base, mean_flat, mean,
                                ring, case["cap"])
    assert ring.shape == (64, 512) and ring.dtype == torch.bfloat16
    assert torch.isfinite(ring).all()
    torch.testing.assert_close(ring, ref_ring, rtol=0, atol=0)
    assert mean_flat.shape == (4 * mean.stride(0),)
    _check_fp8(mean_flat, ref_mean)
