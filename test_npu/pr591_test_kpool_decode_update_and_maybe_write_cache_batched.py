# SPDX-License-Identifier: Apache-2.0
"""kpool_decode_update_and_maybe_write_cache_batched 的泛化性精度测试。

Source: https://github.com/XPU-Forces/mojo_opset/pull/591
Local source: upstream_repos/mojo_opset_prs/pr591_mojo_opset_kernels_npu_a2_triton_kpool_decode_update_and_maybe_write_cache_batched.py#L20 (commit pr591 head (mojo_opset PR snapshot))
Semantics: Decode-step key-pool update (in-place on pool_cache and tail_cache). Per request, tokens are visited in next_n index order. When position % pool_size == pool_size-1 and both positions and slot_mapping are >= 0, the pool's pool_size keys are gathered from the request's tail ring (current token taken from key/slot_score instead of the ring), weighted by a per-channel softmax over (gate + ape): softmax in fp32, probs cast to the storage dtype, each product rounded to the storage dtype, fp32 accumulation, and the sum is written to pool_cache[slot_mapping // block, slot_mapping % block]. Afterwards the token's key/gate are stashed to tail_cache[tail_slot_mapping // ring, 0/1, position % ring] (half 0 keys, half 1 gates). positions == -1 disables the token entirely, tail_slot_mapping == -1 skips only the tail write, slot_mapping == -1 skips only the pool write. ape is fp32 [pool_size, head_dim]; key/slot_score bf16/fp16 [requests, next_n, head_dim]; ring must be a multiple of pool_size.
Generalization: 3 variants: (1) bf16/int32, requests=3 next_n=4 head_dim=128 pool_size=4 ring=8, each request completes a pool at its last token reading slots stashed earlier in the same launch; (2) fp16/int64, non-power-of-2 pool_size=3 (masked lanes) and head_dim=96 (masked tail lanes), two pools per request, pool rows straddling a page boundary, strided key rows and padded pool/tail row pitches; (3) tiny scale head_dim=8 ring==pool_size=2 with inactive flags (positions == -1, tail_slot_mapping == -1, slot_mapping == -1), so one completed pool reads a stale (pre-filled) ring slot. Caches are pre-filled with random values so unwritten regions are checked.
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: Triton kernel _kpool_decode_update_kernel and its launcher _kpool_decode_update_impl are sliced verbatim from the A2 (910B) snapshot; the A5 (950) snapshot defines an identical same-named kernel (only the custom_op namespace differs), so only the A2 copy is included. The upstream import of libentry (mojo_opset.kernels._npu_triton_utils) is replaced by an equivalent in-file try/except fallback: triton.runtime.libentry (Ascend Triton) or a no-op decorator. The torch.library.custom_op wrapper and public function are not copied; the test calls the sliced launcher directly. The kernel has no autotune. Ascend-specific features: libentry decorator and tl.range with a runtime bound. Golden replays the token contract on CPU with the same rounding points as the kernel. Tolerances follow SKILL 4.4 defaults (bf16 3e-2, fp16 2e-2) for pool rows; tail_cache and never-written pool rows are compared bit-exactly. Not executed locally (no accelerator).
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
# ----- upstream_repos/mojo_opset_prs/pr591_mojo_opset_kernels_npu_a2_triton_kpool_decode_update_and_maybe_write_cache_batched.py#L20-L152 -----
try:
    from triton.runtime.libentry import libentry
except ImportError:
    def libentry():
        def _decorator(fn):
            return fn
        return _decorator
@libentry()
@triton.jit
def _kpool_decode_update_kernel(
    key_ptr,
    score_ptr,
    ape_ptr,
    pool_ptr,
    tail_ptr,
    tail_slot_ptr,
    slot_ptr,
    pos_ptr,
    key_stride_b,
    key_stride_t,
    score_stride_b,
    score_stride_t,
    ape_stride_p,
    pool_stride_page,
    pool_stride_row,
    tail_stride_block,
    tail_stride_half,
    tail_stride_ring,
    tail_slot_stride_b,
    tail_slot_stride_t,
    slot_stride_b,
    slot_stride_t,
    pos_stride_b,
    pos_stride_t,
    NEXT_N,
    POOL_SIZE: tl.constexpr,
    POOL_POW2: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    dim_mask = offs < HEAD_DIM
    dtype = key_ptr.dtype.element_ty

    for t in tl.range(0, NEXT_N):
        step = t.to(tl.int64)
        key = tl.load(key_ptr + req * key_stride_b + step * key_stride_t + offs, mask=dim_mask, other=0.0)
        score = tl.load(score_ptr + req * score_stride_b + step * score_stride_t + offs, mask=dim_mask, other=0.0)

        cache_loc = tl.load(slot_ptr + req * slot_stride_b + step * slot_stride_t).to(tl.int64)
        pos = tl.load(pos_ptr + req * pos_stride_b + step * pos_stride_t).to(tl.int64)
        tail_slot = tl.load(tail_slot_ptr + req * tail_slot_stride_b + step * tail_slot_stride_t).to(tl.int64)

        safe_pos = tl.maximum(pos, 0)
        slot = safe_pos % POOL_SIZE
        phys = safe_pos % RING
        block_base = (tl.maximum(tail_slot, 0) // RING) * tail_stride_block

        if (cache_loc >= 0) & (pos >= 0) & (slot == POOL_SIZE - 1):
            pool_offs = tl.arange(0, POOL_POW2)
            pool_valid = pool_offs < POOL_SIZE
            ring_slot = ((safe_pos - slot) + pool_offs) % RING
            row_offs = ring_slot[:, None] * tail_stride_ring + offs[None, :]
            tile_mask = pool_valid[:, None] & dim_mask[None, :]
            current = (pool_offs == slot)[:, None]

            gates = tl.load(tail_ptr + block_base + tail_stride_half + row_offs, mask=tile_mask, other=0.0)
            gates = tl.where(current, score[None, :], gates).to(tl.float32)
            bias = tl.load(ape_ptr + pool_offs[:, None] * ape_stride_p + offs[None, :], mask=tile_mask, other=0.0)
            logits = tl.where(tile_mask, gates + bias, -float("inf"))

            max_score = tl.max(logits, axis=0)
            weights = tl.exp(logits - max_score[None, :])
            probs = (weights / tl.sum(weights, axis=0)[None, :]).to(dtype).to(tl.float32)

            keys = tl.load(tail_ptr + block_base + row_offs, mask=tile_mask, other=0.0)
            keys = tl.where(current, key[None, :], keys).to(tl.float32)
            pooled = tl.sum((probs * keys).to(dtype).to(tl.float32), axis=0)

            page = cache_loc // BLOCK_SIZE
            row = cache_loc % BLOCK_SIZE
            tl.store(pool_ptr + page * pool_stride_page + row * pool_stride_row + offs, pooled.to(dtype), mask=dim_mask)

        # Stash after the completion read, so the ring keeps this token for the
        # next pool without the read above depending on its own store.
        update_mask = dim_mask & (pos >= 0) & (tail_slot >= 0)
        tl.store(tail_ptr + block_base + phys * tail_stride_ring + offs, key, mask=update_mask)
        tl.store(tail_ptr + block_base + tail_stride_half + phys * tail_stride_ring + offs, score, mask=update_mask)


def _kpool_decode_update_impl(
    key,
    slot_score,
    ape,
    pool_cache,
    tail_cache,
    tail_slot_mapping,
    slot_mapping,
    positions,
    pool_size,
):
    num_requests, next_n, head_dim = key.shape
    if num_requests == 0 or next_n == 0:
        return
    _kpool_decode_update_kernel[(num_requests,)](
        key,
        slot_score,
        ape,
        pool_cache,
        tail_cache,
        tail_slot_mapping,
        slot_mapping,
        positions,
        key.stride(0),
        key.stride(1),
        slot_score.stride(0),
        slot_score.stride(1),
        ape.stride(0),
        pool_cache.stride(0),
        pool_cache.stride(1),
        tail_cache.stride(0),
        tail_cache.stride(1),
        tail_cache.stride(2),
        tail_slot_mapping.stride(0),
        tail_slot_mapping.stride(1),
        slot_mapping.stride(0),
        slot_mapping.stride(1),
        positions.stride(0),
        positions.stride(1),
        next_n,
        POOL_SIZE=pool_size,
        POOL_POW2=triton.next_power_of_2(pool_size),
        RING=tail_cache.shape[2],
        BLOCK_SIZE=pool_cache.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _randn(gen, *shape):
    return torch.randn(*shape, generator=gen, dtype=torch.float32)


def _build(case):
    """Build the minimal legal inputs on CPU (contract of the public function)."""
    gen = torch.Generator().manual_seed(case["seed"])
    reqs, next_n, head_dim = case["requests"], case["next_n"], case["head_dim"]
    pool_size, ring = case["pool_size"], case["ring"]
    block, pages, tail_pages = case["block"], case["pages"], case["tail_pages"]
    dtype, pad = case["dtype"], case["key_pad"]
    wide = _randn(gen, reqs, next_n, head_dim + pad).to(dtype)
    key = wide[:, :, :head_dim]
    wide = _randn(gen, reqs, next_n, head_dim + pad).to(dtype)
    slot_score = wide[:, :, :head_dim]
    ape = _randn(gen, pool_size, head_dim)

    row_pitch = block * head_dim + case["pool_pad"]
    pool_cache = _randn(gen, pages, row_pitch).to(dtype).as_strided(
        (pages, block, head_dim), (row_pitch, head_dim, 1))
    block_pitch = 2 * ring * head_dim + case["tail_pad"]
    tail_cache = _randn(gen, tail_pages, block_pitch).to(dtype).as_strided(
        (tail_pages, 2, ring, head_dim), (block_pitch, ring * head_dim, head_dim, 1))

    positions = torch.tensor(case["starts"]).reshape(reqs, 1) + torch.arange(next_n).reshape(1, next_n)
    tail_slot_mapping = torch.arange(reqs).reshape(reqs, 1) * ring + positions % ring
    completes = positions % pool_size == pool_size - 1
    slot_mapping = torch.full((reqs, next_n), -1, dtype=torch.int64)
    done = completes.reshape(-1).nonzero().reshape(-1)
    slot_mapping.reshape(-1)[done] = case["slot_base"] + torch.arange(done.numel())
    assert case["slot_base"] + done.numel() <= pages * block
    for row, col in case.get("inactive_pos", ()):
        positions[row, col] = -1
    for row, col in case.get("inactive_tail", ()):
        tail_slot_mapping[row, col] = -1
    for row, col in case.get("inactive_pool", ()):
        slot_mapping[row, col] = -1
    idx = case["index_dtype"]
    return {
        "key": key,
        "slot_score": slot_score,
        "ape": ape,
        "pool_cache": pool_cache,
        "tail_cache": tail_cache,
        "tail_slot_mapping": tail_slot_mapping.to(idx),
        "slot_mapping": slot_mapping.to(idx),
        "positions": positions.to(idx),
        "pool_size": pool_size,
    }


def _golden(args):
    """Replay the per-token contract in torch on CPU clones.

    Rounding points follow the kernel contract: softmax in fp32, probs cast to the storage
    dtype, each product cast to the storage dtype, fp32 accumulation, final cast to dtype.
    Returns (pool_cache, tail_cache, mask of pool rows that were written).
    """
    key, score, ape = args["key"], args["slot_score"], args["ape"]
    pool_size = args["pool_size"]
    pool_cache, tail_cache = args["pool_cache"].clone(), args["tail_cache"].clone()
    ring, block = tail_cache.shape[2], pool_cache.shape[1]
    dtype = key.dtype
    fp32 = torch.float32
    written = torch.zeros(pool_cache.shape[:2], dtype=torch.bool)
    for req in range(key.shape[0]):
        for t in range(key.shape[1]):
            pos = int(args["positions"][req, t])
            loc = int(args["slot_mapping"][req, t])
            tail_slot = int(args["tail_slot_mapping"][req, t])
            safe_pos = max(pos, 0)
            slot, phys = safe_pos % pool_size, safe_pos % ring
            tail_block = max(tail_slot, 0) // ring
            if loc >= 0 and pos >= 0 and slot == pool_size - 1:
                ring_idx = torch.tensor([(safe_pos - slot + i) % ring for i in range(pool_size)])
                keys = tail_cache[tail_block, 0, ring_idx].to(fp32)
                gates = tail_cache[tail_block, 1, ring_idx].to(fp32)
                keys[slot] = key[req, t].to(fp32)
                gates[slot] = score[req, t].to(fp32)
                probs = torch.softmax(gates + ape, dim=0).to(dtype).to(fp32)
                terms = (probs * keys).to(dtype).to(fp32)
                page, row = loc // block, loc % block
                pool_cache[page, row] = terms.sum(dim=0).to(dtype)
                written[page, row] = True
            if pos >= 0 and tail_slot >= 0:
                tail_cache[tail_block, 0, phys] = key[req, t]
                tail_cache[tail_block, 1, phys] = score[req, t]
    return pool_cache, tail_cache, written


# ===== launcher / PyTorch golden / 泛化性测试 =====
_TOL = {torch.bfloat16: (3e-2, 3e-2), torch.float16: (2e-2, 2e-2)}

_BASE = dict(key_pad=0, pool_pad=0, tail_pad=0)

_CASES = [
    pytest.param({**_BASE, "requests": 3, "next_n": 4, "head_dim": 128, "pool_size": 4, "ring": 8,
                  "block": 4, "pages": 2, "tail_pages": 3, "dtype": torch.bfloat16,
                  "index_dtype": torch.int32, "slot_base": 0, "seed": 0, "starts": (12, 0, 5)},
                 id="bf16_int32_completion_at_end"),
    pytest.param({**_BASE, "requests": 2, "next_n": 6, "head_dim": 96, "pool_size": 3, "ring": 6,
                  "block": 2, "pages": 3, "tail_pages": 2, "dtype": torch.float16,
                  "index_dtype": torch.int64, "slot_base": 1, "seed": 1, "starts": (1, 2),
                  "key_pad": 16, "pool_pad": 8, "tail_pad": 16},
                 id="fp16_int64_pool3_head96_strided_two_pools"),
    pytest.param({**_BASE, "requests": 2, "next_n": 4, "head_dim": 8, "pool_size": 2, "ring": 2,
                  "block": 2, "pages": 2, "tail_pages": 2, "dtype": torch.bfloat16,
                  "index_dtype": torch.int32, "slot_base": 0, "seed": 2, "starts": (1, 0),
                  "inactive_pos": ((0, 0),), "inactive_tail": ((0, 1),), "inactive_pool": ((1, 3),)},
                 id="bf16_int32_inactive_flags_small"),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", _CASES)
def test_kpool_decode_update_and_maybe_write_cache_batched(case):
    args = _build(case)
    exp_pool, exp_tail, written = _golden(args)
    device = torch.device(DEVICE)
    dev = {name: (value.to(device) if torch.is_tensor(value) else value) for name, value in args.items()}
    _kpool_decode_update_impl(
        dev["key"],
        dev["slot_score"],
        dev["ape"],
        dev["pool_cache"],
        dev["tail_cache"],
        dev["tail_slot_mapping"],
        dev["slot_mapping"],
        dev["positions"],
        dev["pool_size"],
    )
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()
    act_pool, act_tail = dev["pool_cache"].cpu(), dev["tail_cache"].cpu()

    assert act_pool.shape == exp_pool.shape and act_pool.dtype == exp_pool.dtype
    assert act_tail.shape == exp_tail.shape and act_tail.dtype == exp_tail.dtype
    assert torch.isfinite(act_pool).all()
    assert torch.isfinite(act_tail).all()
    # Tail writes are plain copies of key/gate: the whole cache must match bit-exactly.
    assert torch.equal(act_tail, exp_tail)
    rtol, atol = _TOL[args["key"].dtype]
    torch.testing.assert_close(act_pool, exp_pool, rtol=rtol, atol=atol)
    # Pool rows the contract never writes must keep their pre-filled values.
    flat_act = act_pool.reshape(-1, act_pool.shape[-1])
    flat_exp = exp_pool.reshape(-1, exp_pool.shape[-1])
    untouched = ~written.reshape(-1)
    assert torch.equal(flat_act[untouched], flat_exp[untouched])
