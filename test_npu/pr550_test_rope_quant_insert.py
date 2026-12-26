# SPDX-License-Identifier: Apache-2.0
"""rope_quant_insert 的泛化性精度测试。

Source: https://github.com/XPU-Forces/mojo_opset/pull/550
Local source: upstream_repos/mojo_opset_prs/pr550_mojo_opset_kernels_npu_a2_triton_rope_quant_insert.py#L18 (commit pr550 head)
Semantics: Latent RoPE + insert into a plain bf16 paged KV cache [pages, block, 512]. Only tokens t with slot_mapping[t] >= 0 and (positions[t] + 1) % compress_ratio == 0 write; the record written to kv_cache[slot // block, slot % block] is [latent[t, :448] | bf16(GPT-J half-rotation of latent[t, 448:512] in fp32, cos_sin_cache row = 32 cos then 32 sin values, indexed at the group-start position positions[t] // compress_ratio * compress_ratio)]. Every other cache byte stays untouched. latent is bf16 [tokens, 512], positions int32/int64, slot_mapping int64, cos_sin_cache fp32 [max_pos, 64]; only the first slot_mapping.numel() positions are read. RPP = 4 tokens are unrolled per program.
Generalization: 4 variants: compress_ratio 2 and 1; tokens 37 (RPP=4 tail), 9, 23 and 64 (RPP-aligned); block 16 and non-power-of-two block 10 with contiguous slots crossing page boundaries; pages 2-4; cos_sin_cache row stride 64 and 128 (strided view, COS_STRIDE != 64); positions int64 and int32, and positions longer than slot_mapping; mixed PAD slots (-1); a no-write variant (no group tail) whose cache must stay bitwise unchanged.
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: Only the a2 kernels are sliced (a2 file L15-L107: _RPP, _rotated_tail, _insert_plain_tok, _rope_plain_insert and the upstream launcher _rope_quant_insert_impl). The a5 file pr550_mojo_opset_kernels_npu_a5_triton_rope_quant_insert.py defines same-named _rotated_tail/_insert_plain_tok/_rope_plain_insert on top of the Ascend-proprietary triton.language.extra.cann extension (insert_slice/extract_slice); it is not included so that no two same-named kernels live in one file. The a2 path supports only the plain bf16 record; the uint8 584/528-byte quantised records and the float8_e4m3fn plain record (A5 only) are out of scope. The a2 kernels use standard Triton only (tl.interleave, tl.pointer_type bitcast, tl.static_range) - no Ascend-proprietary feature and no autotune; on A5 hardware this is not the upstream-selected provider but has no arch-specific ops. The torch reference (pr550_mojo_opset_kernels_torch_rope_quant_insert.py) was used only to confirm the record contract. Comparison: untouched slots and the NoPE part (first 448 dims) are compared exactly with torch.equal; the 64-dim bf16 RoPE tail uses rtol = atol = 1e-2 (inside the 3e-2 bf16 default) because fp32 fma contraction / rounding order on the device may differ from torch by about one bf16 ULP. Two distinct constexpr configurations -> two JIT compilations. Not run locally (no accelerator).
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
from torch.testing import assert_close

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
# ----- upstream_repos/mojo_opset_prs/pr550_mojo_opset_kernels_npu_a2_triton_rope_quant_insert.py#L15-L107 -----
_RPP = 4


@triton.jit
def _rotated_tail(cos_sin, base, position, COS_STRIDE: tl.constexpr, COMPRESS_RATIO: tl.constexpr):
    """GPT-J half-rotation of the last 64 dims (32 pairs, contiguous cos/sin)."""
    j = tl.arange(0, 32)
    cs = cos_sin + (position // COMPRESS_RATIO * COMPRESS_RATIO) * COS_STRIDE
    c = tl.load(cs + j).to(tl.float32)
    s = tl.load(cs + 32 + j).to(tl.float32)
    even = tl.load(base + 448 + 2 * j).to(tl.float32)
    odd = tl.load(base + 449 + 2 * j).to(tl.float32)
    return tl.interleave(even * c - odd * s, odd * c + even * s)


@triton.jit
def _insert_plain_tok(
    latent,
    positions,
    cos_sin,
    cache,
    cache_slots,
    t,
    num_tokens,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    """Plain bf16 record [448 NoPE | 64 RoPE]: NoPE as loaded, tail rotated."""
    if t < num_tokens:
        slot = tl.load(cache_slots + t)
        if slot >= 0:
            position = tl.load(positions + t)
            if (position + 1) % COMPRESS_RATIO == 0:
                d = tl.arange(0, 512)
                base = latent + t.to(tl.int64) * 512
                row = tl.load(base + d)
                dst = (
                    cache
                    + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE
                    + (slot % CACHE_BLOCK) * ROW_STRIDE
                )
                rot = _rotated_tail(cos_sin, base, position, COS_STRIDE, COMPRESS_RATIO)
                tl.store(dst + d, row, d < 448)
                rope_dst = (dst + 448).to(tl.pointer_type(tl.bfloat16))
                tl.store(rope_dst + tl.arange(0, 64), rot.to(tl.bfloat16))


@triton.jit
def _rope_plain_insert(
    latent, positions, cos_sin, cache, cache_slots, num_tokens,
    COS_STRIDE: tl.constexpr, CACHE_STRIDE: tl.constexpr, ROW_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr, COMPRESS_RATIO: tl.constexpr, RPP: tl.constexpr,
):
    pid = tl.program_id(0)
    for r in tl.static_range(RPP):
        _insert_plain_tok(
            latent, positions, cos_sin, cache, cache_slots, pid * RPP + r, num_tokens,
            COS_STRIDE, CACHE_STRIDE, ROW_STRIDE, CACHE_BLOCK, COMPRESS_RATIO,
        )


def _rope_quant_insert_impl(latent, positions, cos_sin_cache, kv_cache, slot_mapping,
                            compress_ratio, fp8_scale, slot_contig=None):
    num_tokens = slot_mapping.numel()
    if num_tokens == 0:
        return
    if kv_cache.dtype == torch.uint8:
        raise NotImplementedError(
            "rope_quant_insert: 910B (A2/DAV_2201) has no FP8, so the 584/528-byte "
            "quantised records cannot be written on this arch"
        )
    if kv_cache.dtype == torch.float8_e4m3fn:
        raise NotImplementedError(
            "rope_quant_insert: the float8_e4m3fn plain record needs FP8 casts, "
            "which 910B (A2/DAV_2201) does not support"
        )
    _rope_plain_insert[(triton.cdiv(num_tokens, _RPP),)](
        latent,
        positions,
        cos_sin_cache,
        kv_cache,
        slot_mapping,
        num_tokens,
        COS_STRIDE=cos_sin_cache.stride(0),
        CACHE_STRIDE=kv_cache.stride(0),
        ROW_STRIDE=kv_cache.stride(1),
        CACHE_BLOCK=kv_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        RPP=_RPP,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====

# ===== 输入构造 / PyTorch golden =====
def _synchronize():
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _make_case(spec):
    """Minimal legal inputs on CPU: latent bf16 [tokens, 512]; an fp32 cos/sin buffer
    [max_pos, cs_stride] whose first 64 columns are 32 cos then 32 sin values; a bf16
    paged cache [pages, block, 512]; int64 slot_mapping with PAD slots marked -1."""
    g = torch.Generator().manual_seed(spec["seed"])
    tokens, ratio, block, pages = spec["tokens"], spec["ratio"], spec["block"], spec["pages"]
    max_pos = 64
    latent = torch.randn(tokens, 512, generator=g).to(torch.bfloat16)
    positions = torch.randint(0, max_pos, (tokens,), generator=g)
    if spec.get("no_write"):
        positions = positions // ratio * ratio  # group-start positions: never a group tail
    else:
        positions[1::2] = positions[1::2] // ratio * ratio + ratio - 1  # force group tails
    if spec.get("extra_pos"):
        # Trailing entries that would select tokens are never read (only the first
        # slot_mapping.numel() positions matter).
        positions = torch.cat((positions, torch.full((spec["extra_pos"],), ratio - 1)))
    positions = positions.to(spec["pos_dtype"]).contiguous()
    cs_buf = torch.zeros(max_pos, spec["cs_stride"])
    angles = torch.randn(max_pos, 32, generator=g)
    cs_buf[:, :32], cs_buf[:, 32:64] = angles.cos(), angles.sin()
    total = pages * block
    if spec.get("slot_offset") is not None:
        slots = torch.arange(tokens, dtype=torch.int64) + spec["slot_offset"]
    else:
        slots = torch.randperm(total, generator=g)[:tokens].to(torch.int64)
    slots[::5] = -1
    cache = torch.randn(total * 512, generator=g).to(torch.bfloat16).view(pages, block, 512)
    return latent, positions, cs_buf, cache, slots.contiguous()


def _golden(latent, positions, cs, cache, slots, ratio):
    """Pure torch reference: every token with slot >= 0 and (position + 1) % ratio == 0
    overwrites its slot with [latent[:448] | bf16(fp32 GPT-J half-rotation of the last
    64 dims at the group-start position)]; all other cache bytes are kept."""
    expected = cache.clone()
    pos = positions[: slots.numel()].long()
    idx = ((slots >= 0) & ((pos + 1) % ratio == 0)).nonzero().flatten()
    if idx.numel() == 0:
        return expected, idx
    rows = latent[idx].float()
    cs_rows = cs[pos[idx] // ratio * ratio]
    cos, sin = cs_rows[:, :32], cs_rows[:, 32:]
    even, odd = rows[:, 448::2], rows[:, 449::2]
    tail = torch.empty_like(rows[:, 448:])
    tail[:, 0::2] = even * cos - odd * sin
    tail[:, 1::2] = odd * cos + even * sin
    record = torch.cat((latent[idx, :448], tail.to(torch.bfloat16)), dim=1)
    expected.view(-1, 512)[slots[idx]] = record
    return expected, idx


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== 泛化性测试 =====
_CASES = [
    pytest.param(dict(tokens=37, ratio=2, block=16, pages=3, cs_stride=64,
                      pos_dtype=torch.int64, seed=1), id="ratio2_mixed_pad_tail37"),
    pytest.param(dict(tokens=9, ratio=2, block=16, pages=2, cs_stride=64,
                      pos_dtype=torch.int64, seed=2, no_write=True), id="ratio2_no_write_tiny"),
    pytest.param(dict(tokens=23, ratio=1, block=10, pages=3, cs_stride=128,
                      pos_dtype=torch.int32, seed=3, extra_pos=3, slot_offset=7),
                 id="ratio1_strided_cs_block10_page_cross"),
    pytest.param(dict(tokens=64, ratio=2, block=16, pages=4, cs_stride=64,
                      pos_dtype=torch.int64, seed=4), id="ratio2_rpp_aligned_full"),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", _CASES)
def test_rope_quant_insert(case):
    latent, positions, cs_buf, cache, slots = _make_case(case)
    expected, idx = _golden(latent, positions, cs_buf[:, :64], cache, slots, case["ratio"])
    dev = torch.device(DEVICE)
    out = cache.to(dev)
    _rope_quant_insert_impl(
        latent.to(dev),
        positions.to(dev),
        cs_buf.to(dev)[:, :64],
        out,
        slots.to(dev),
        case["ratio"],
        None,
    )
    _synchronize()
    out = out.cpu()
    assert out.shape == cache.shape and out.dtype == cache.dtype
    assert torch.isfinite(out.float()).all()
    written = torch.zeros(cache.shape[0] * cache.shape[1], dtype=torch.bool)
    written[slots[idx]] = True
    flat, before = out.view(-1, 512), cache.view(-1, 512)
    assert torch.equal(flat[~written], before[~written]), "slots no token selected were modified"
    if idx.numel() > 0:
        assert torch.equal(flat[slots[idx], :448], latent[idx, :448])
        assert_close(
            flat[slots[idx], 448:],
            expected.view(-1, 512)[slots[idx], 448:],
            rtol=1e-2,
            atol=1e-2,
        )
