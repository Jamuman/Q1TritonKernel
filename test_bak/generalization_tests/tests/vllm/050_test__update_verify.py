# SPDX-License-Identifier: Apache-2.0
"""_update_verify 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/summary_update.py#L163
Local source: upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L163 (commit 59e27f2)
Semantics: Speculative-decoding verify step CSA summary update, one program per request. For each accepted token row [start, end) of the request with slot >= 0 and ring base >= 0, position = seq_len - (end - row); the [key | z] row (BF16) is written to ring row base + position % capacity, and a row with position % 8 == 7 replays ring positions [position - 7, position] (including its own write) and stores the online-softmax summary as BF16 then FP8 e4m3 bytes into the mean cache at block offset slot // (R * 8), region offset (slot % (R * 8)) // 8. Rows with slot < 0 are skipped; requests with no rows do nothing.
Generalization: 3 variants: two requests of different lengths with one skipped slot; an empty request, ring capacity 4 (replay wraps) and a skipped row inside a closing region; FP16 key/z with a dim stride of 2 and two closing regions.
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Helpers _maximum, _accumulate, _store_summary, _replay_ring and the kernel are sliced verbatim; launcher mirrors update_verify. Ring bytes are compared exactly. The FP8 summary is compared after dequantization with rtol 0.13 / atol 2e-3 (one FP8 e4m3 ulp) and additionally at least 99% of the bytes must match the golden bits, so only rare one-ulp rounding flips caused by FP32 exp/summation order differences are tolerated.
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


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/summary_update.py#L162-L205 -----
@triton.jit
def _update_verify(
    Key,
    Z,
    Slots,
    QueryStart,
    SeqLens,
    RingBase,
    Mean,
    Ring,
    KEY_ROW_STRIDE: tl.constexpr,
    KEY_DIM_STRIDE: tl.constexpr,
    Z_ROW_STRIDE: tl.constexpr,
    Z_DIM_STRIDE: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per request: its rows update the same open region in order.
    request = tl.program_id(0)
    start = tl.load(QueryStart + request)
    end = tl.load(QueryStart + request + 1)
    if start < end:
        base = tl.load(RingBase + start)
        seq = tl.load(SeqLens + request)
        dim = tl.arange(0, 256)
        for row in range(start, end):
            slot = tl.load(Slots + row)
            if (slot >= 0) & (base >= 0):
                position = seq - (end - row)
                ring_row = Ring + (base + position % RING_CAPACITY) * 512
                key = tl.load(Key + row * KEY_ROW_STRIDE + dim * KEY_DIM_STRIDE)
                z = tl.load(Z + row * Z_ROW_STRIDE + dim * Z_DIM_STRIDE)
                tl.store(ring_row + dim, key.to(tl.bfloat16))
                tl.store(ring_row + 256 + dim, z.to(tl.bfloat16))
                if position % 8 == 7:
                    tl.debug_barrier()
                    numerator, denominator, _ = _replay_ring(
                        Ring, base, position - 7, position + 1, dim, RING_CAPACITY
                    )
                    _store_summary(
                        Mean, slot, dim, numerator, denominator, MEAN_BLOCK, BLOCK_SIZE
                    )
            tl.debug_barrier()



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 update_verify / summary_layout 的启动逻辑）=====
def _launch(key, z, slots, query_start_loc, seq_lens, ring_base, mean, ring, capacity):
    # key/z: [rows, 1, 256] (row and dim strides passed separately); slots: [rows];
    # query_start_loc: [requests + 1]; ring_base: per row; mean: [B, R, 256] uint8.
    _update_verify[(seq_lens.shape[0],)](
        key,
        z,
        slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        key.stride(0),
        key.stride(2),
        z.stride(0),
        z.stride(2),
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


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _golden(key, z, slots, query_start_loc, seq_lens, ring_base, mean_flat, mean, ring,
            capacity):
    # One request after another, rows in order; a closing row replays the ring
    # rows of positions [position - 7, position] including its own fresh write.
    out_ring = ring.clone()
    out_mean = mean_flat.clone()
    block = mean.shape[1] * 8
    for request in range(seq_lens.shape[0]):
        start, end = int(query_start_loc[request]), int(query_start_loc[request + 1])
        if start >= end:
            continue
        base, seq = int(ring_base[start]), int(seq_lens[request])
        for row in range(start, end):
            slot = int(slots[row])
            if slot < 0 or base < 0:
                continue
            position = seq - (end - row)
            ring_row = base + position % capacity
            out_ring[ring_row, :256] = key[row, 0].to(torch.bfloat16)
            out_ring[ring_row, 256:] = z[row, 0].to(torch.bfloat16)
            if position % 8 == 7:
                num, den, _ = _replay(out_ring, base, position - 7, position + 1, capacity)
                address = slot // block * mean.stride(0) + slot % block // 8 * 256
                out_mean[address:address + 256] = _summary(num, den)
    return out_ring, out_mean


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(qsl=[0, 3, 6], seq=[10, 20], slots=[0, 8, 9, 16, -1, 18],
                          bases=[0, 0, 0, 8, 8, 8], cap=8, fp16=False),
                     id="two_requests"),
        pytest.param(dict(qsl=[0, 2, 2, 5], seq=[30, 5, 48], slots=[20, 21, -1, 43, 40],
                          bases=[0, 0, 8, 8, 8], cap=4, fp16=False),
                     id="empty_request_wrap"),
        pytest.param(dict(qsl=[0, 4, 9], seq=[15, 24], slots=[12, 13, -1, 8, 19, 20, -1, 22, 16],
                          bases=[0, 0, 0, 0, 16, 16, 16, 16, 16], cap=8, fp16=True),
                     id="fp16_strided_dim"),
    ],
)
def test_update_verify(case):
    dev = "cuda"
    torch.manual_seed(0)
    rows, requests = len(case["slots"]), len(case["seq"])
    dtype = torch.float16 if case["fp16"] else torch.bfloat16
    width = 512 if case["fp16"] else 256
    key = torch.randn(rows, 1, width, device=dev).to(dtype)
    z = torch.randn(rows, 1, width, device=dev).to(dtype)
    if case["fp16"]:
        key, z = key[:, :, ::2], z[:, :, ::2]  # KEY_DIM_STRIDE = Z_DIM_STRIDE = 2
    regions = 4
    mean = torch.randn(2, regions, 256, device=dev).to(torch.float8_e4m3fn)
    mean = mean.view(torch.uint8)
    ring = torch.randn(64, 512, device=dev).to(torch.bfloat16)
    slots = torch.tensor(case["slots"], device=dev, dtype=torch.int32)
    query_start_loc = torch.tensor(case["qsl"], device=dev, dtype=torch.int32)
    seq_lens = torch.tensor(case["seq"], device=dev, dtype=torch.int32)
    ring_base = torch.tensor(case["bases"], device=dev, dtype=torch.int32)
    _launch(key, z, slots, query_start_loc, seq_lens, ring_base, mean, ring, case["cap"])
    torch.cuda.synchronize()
    ref_ring, ref_mean = _golden(key, z, slots, query_start_loc, seq_lens, ring_base,
                                mean.view(-1), mean, ring, case["cap"])
    assert ring.shape == (64, 512) and ring.dtype == torch.bfloat16
    assert torch.isfinite(ring).all()
    torch.testing.assert_close(ring, ref_ring, rtol=0, atol=0)
    assert mean.shape == (2, regions, 256) and mean.dtype == torch.uint8
    _check_fp8(mean.view(-1), ref_mean)
