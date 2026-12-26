# SPDX-License-Identifier: Apache-2.0
"""expand_pools_and_append_tail 的泛化性精度测试。

Source: https://github.com/XPU-Forces/mojo_opset/pull/571
Local source: upstream_repos/mojo_opset_prs/pr571_mojo_opset_kernels_npu_a2_triton_expand_pools_and_append_tail.py#L39 (commit pr571 head snapshot; get_num_cores helper from mojo_opset main fb0ff78)
Semantics: Fused expand_pools_to_tokens + append_tail_to_topk on the identity path (no page_table / topk_offsets). pool_ids [rows, n_groups] int32/int64 holds each row's selected pool ids (negative = invalid sentinel); seq_lens [rows] int32 is token-granular (positions + 1). Output is [rows, topk + pool_size - 1] int32 with topk = n_groups * pool_size. History columns [0, topk) expand pool g = col // pool_size to pid * pool_size + col % pool_size, or -1 when pid < 0. Columns [topk, topk + pool_size - 1) hold the row's trailing incomplete pool: pool_len * pool_size + offset while offset < seq_len - pool_len * pool_size (pool_len = seq_len // pool_size), else -1.
Generalization: 3 variants. (1) production decode width pool_size=4, 64 groups, 12 rows, int64 ids with 30 percent invalid ids and one all-invalid row, seq_len modes 0 / tiny / exact-multiple / random: 2D grid kernel on the WIN/OFLAT/AND_PS window-interleave fast path with the tail folded into the last full tile (N_FULL=1, TAIL_IN_LAST). (2) non-power-of-two pool_size=3, 7 groups, 4 rows, int32 ids: per-lane gather fallback (WIN=False, OFLAT=False, AND_PS=False) on a masked border tile that is the whole row (N_FULL=0). (3) rows=1024, 256 groups, pool_size=4, int64 ids, all tail phases: bound-core 1D kernel with in-kernel task dispatch plus its border loop. Inputs are contiguous per the wrapper contract; output is pre-filled with a sentinel so unwritten columns are caught; the integer index output is compared exactly.
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: (a) Both Triton kernels (_expand_pools_and_append_tail_kernel, _expand_pools_and_append_tail_1d_kernel) and the launcher _expand_pools_and_append_tail_impl are sliced verbatim from the PR snapshot's npu_a2 Triton file. The PR's npu_a5 file also defines a same-named _expand_pools_and_append_tail_kernel with a different signature; per the assignment only the a2 versions are included, so no duplicate definition exists in this file. (b) The launcher's only out-of-file dependency, get_num_cores, is sliced from the main-branch helper mojo_opset/kernels/_npu_triton_utils.py; its lru_cache / torch.compiler.assume_constant_result caching decorators are dropped (semantics unchanged). The torch.library.custom_op registration wrapper is omitted and the test calls the impl directly. No autotune decorator exists upstream, so no config space was reduced. (c) Ascend-specific Triton usage: the 1D grid size comes from the NPU driver property num_vectorcore (triton.runtime.driver.active.utils.get_device_properties), plus tl.interleave / tl.static_range window expansion and tl.range with runtime bounds; the upstream comments describe Ascend MTE2 / vector-core scheduling. (d) Variant 3 deliberately exceeds the usual tiny-batch cap: the upstream launcher only routes to the 1D kernel when rows >= 1024, so 1024 rows x 1027 int32 columns (about 4 MB) is the minimum legal size. (e) Exact comparison rtol=atol=0 because the operator is pure integer index arithmetic; no tolerance was relaxed. Not run locally: no accelerator on this machine.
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
# ----- upstream_repos/mojo_opset/mojo_opset/kernels/_npu_triton_utils.py#L31-L37 -----
def get_num_cores(op_type="vector"):
    assert op_type in ["vector", "cube", "mix"], f"op_type {op_type} must in ['vector', 'cube', 'mix']."
    return (
        triton.runtime.driver.active.utils.get_device_properties("npu")["num_vectorcore"]
        if op_type == "vector"
        else triton.runtime.driver.active.utils.get_device_properties("npu")["num_aicore"]
    )


# ----- upstream_repos/mojo_opset_prs/pr571_mojo_opset_kernels_npu_a2_triton_expand_pools_and_append_tail.py#L39-L227 -----
@triton.jit
def _expand_pools_and_append_tail_kernel(
    pool_ids_ptr,  # [rows, n_groups], int (any int dtype)
    seq_lens_ptr,  # [rows], int32 (token-granular seq_len)
    out_ptr,  # [rows, OUT_COLS], int32
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    HG: tl.constexpr,  # groups per tile = BLOCK_COLS // POOL_SIZE
    LOG_PS: tl.constexpr,  # log2(POOL_SIZE) interleave levels
    N_FULL: tl.constexpr,  # tiles fully inside the history region
    TOPK: tl.constexpr,
    OUT_COLS: tl.constexpr,
    WIN: tl.constexpr,
    OFLAT: tl.constexpr,  # compute `o` without the (tile-dependent) tile offset
    AND_PS: tl.constexpr,  # pool_size is a power of two: `&` instead of `% POOL_SIZE`
    BSPLIT: tl.constexpr,  # border tile uses a narrow compile-time width
    BORDER: tl.constexpr,  # narrow width of the border tile (next_pow2 of the rest)
    TAIL_IN_LAST: tl.constexpr,  # last full tile also writes the tail columns
    BLOCK_TAIL: tl.constexpr,  # narrow width of that tail write
    pid_s0,
    out_s0,
):
    # Each program writes one (row, column-tile) of the output. Interior tiles
    # (tile < N_FULL) never touch the tail region or go out of range, so their
    # load/store are unmasked and their DMA extents are compile-time constants.
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    if OFLAT:
        # tile * BLOCK_COLS is a multiple of POOL_SIZE, so `o` does not depend
        # on `tile`; keeping it off `cols` lets it fold to a constant vector
        # instead of a per-lane `arith.remsi` (Ascend has no integer SIMD rem).
        if AND_PS:
            # pool_size is a power of two, so masking is the same value but
            # `arith.andi` has a vector form on A2 while `remsi` is scalarized.
            o = tl.arange(0, BLOCK_COLS) & (POOL_SIZE - 1)
        else:
            o = tl.arange(0, BLOCK_COLS) % POOL_SIZE
    else:
        o = cols % POOL_SIZE
    if tile < N_FULL:
        if WIN:
            # One contiguous window load for the tile's HG group ids, then
            # LOG_PS interleave levels expand each id to its POOL_SIZE lanes:
            # [g0, g1, ...] -> [g0, g0, g1, g1, ...] -> [g0 x4, g1 x4, ...].
            p = tl.load(pool_ids_ptr + row * pid_s0 + tile * HG
                        + tl.arange(0, HG))
            # pool_ids is commonly int64; the kernel chain stays on int32.
            p = p.to(tl.int32)
            # Select and multiply happen on the HG-lane chain; the wide chain
            # then has no elementwise op left. `q | o` folds the tile offset
            # back in for free: q is either -1 (all bits set) or a multiple of
            # POOL_SIZE, so `|` equals `+` and invalid lanes stay -1.
            pid = tl.where(p >= 0, p * POOL_SIZE, -1)
            for _ in tl.static_range(LOG_PS):
                pid = tl.interleave(pid, pid)
        else:
            # Per-lane gather fallback (pool_size not a power of two).
            pid = tl.load(pool_ids_ptr + row * pid_s0 + cols // POOL_SIZE)
            pid = pid.to(tl.int32)
            pid = tl.where(pid >= 0, pid * POOL_SIZE + o, -1)
        res = pid | o if WIN else pid
        tl.store(out_ptr + row * out_s0 + cols, res)
        if TAIL_IN_LAST:
            # The last full tile also writes the row's trailing incomplete
            # pool, so the host can drop the dedicated border program entirely
            # (decode: grid 96x9 -> 96x1).
            if tile == N_FULL - 1:
                seq_len = tl.load(seq_lens_ptr + row)
                tail_start = (seq_len // POOL_SIZE) * POOL_SIZE
                tail_count = seq_len - tail_start  # in [0, POOL_SIZE)
                t = tl.arange(0, BLOCK_TAIL)
                tmask = t < POOL_SIZE - 1
                tail = tl.where(t < tail_count, tail_start + t, -1)
                tl.store(out_ptr + row * out_s0 + TOPK + t, tail, mask=tmask)
    else:
        if BSPLIT:
            # The last tile only covers `OUT_COLS - N_FULL*BLOCK_COLS` columns,
            # so give it its own narrow compile-time width instead of paying a
            # full BLOCK_COLS-lane chain for a handful of useful lanes.
            bcols = N_FULL * BLOCK_COLS + tl.arange(0, BORDER)
            if OFLAT:
                bo = (tl.arange(0, BORDER) & (POOL_SIZE - 1) if AND_PS
                      else tl.arange(0, BORDER) % POOL_SIZE)
            else:
                bo = bcols % POOL_SIZE
            bmask = bcols < OUT_COLS
            bis_history = bcols < TOPK
            bpid = tl.load(pool_ids_ptr + row * pid_s0 + bcols // POOL_SIZE,
                           mask=bmask & bis_history, other=-1)
            bpid = bpid.to(tl.int32)
            bhist_out = tl.where(bpid >= 0, bpid * POOL_SIZE + bo, -1)

            seq_len = tl.load(seq_lens_ptr + row)
            btail_start = (seq_len // POOL_SIZE) * POOL_SIZE
            btail_count = seq_len - btail_start
            btail_off = bcols - TOPK
            bis_tail = (btail_off >= 0) & (btail_off < btail_count)
            btail_out = tl.where(bis_tail, btail_start + btail_off, -1)

            bres = tl.where(bis_history, bhist_out, btail_out)
            tl.store(out_ptr + row * out_s0 + bcols, bres, mask=bmask)
        else:
            mask = cols < OUT_COLS
            is_history = cols < TOPK
            pid = tl.load(pool_ids_ptr + row * pid_s0 + cols // POOL_SIZE,
                          mask=mask & is_history, other=-1)
            pid = pid.to(tl.int32)
            hist_out = tl.where(pid >= 0, pid * POOL_SIZE + o, -1)

            seq_len = tl.load(seq_lens_ptr + row)
            tail_start = (seq_len // POOL_SIZE) * POOL_SIZE
            tail_count = seq_len - tail_start
            tail_off = cols - TOPK
            is_tail = (tail_off >= 0) & (tail_off < tail_count)
            tail_out = tl.where(is_tail, tail_start + tail_off, -1)

            res = tl.where(is_history, hist_out, tail_out)
            tl.store(out_ptr + row * out_s0 + cols, res, mask=mask)


@triton.jit
def _expand_pools_and_append_tail_1d_kernel(
    pool_ids_ptr,
    seq_lens_ptr,
    out_ptr,
    TOPK: tl.constexpr,
    OUT_COLS: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    HG: tl.constexpr,
    LOG_PS: tl.constexpr,
    N_FULL: tl.constexpr,
    TASK_NUM,  # runtime scalar: constexpr would re-JIT for every new `rows`
    NPROG: tl.constexpr,  # number of physical vector cores
    ROWS,  # runtime scalar, same reason as TASK_NUM
    BORDER: tl.constexpr,
    pid_s0,
    out_s0,
):
    # 1D physical-core grid + in-kernel step dispatch + manual stage-shift
    # prefetch. Each core handles tasks t = core, core+NPROG, ... and issues the
    # next task's load at the top of the body; the data is consumed at the end.
    #
    # The in-body consume point below is load-bearing: it must stay inside the
    # loop body and after the vector chain, otherwise `hivm-inline-load-copy`
    # sinks the load to `scf.yield` and the vector pipe waits ~290 cyc per
    # iteration for MTE2 again.
    core = tl.program_id(0)
    o = tl.arange(0, BLOCK_COLS) & (POOL_SIZE - 1)
    t0 = tl.minimum(core, TASK_NUM - 1)
    p_next = tl.load(pool_ids_ptr + (t0 // N_FULL) * pid_s0
                     + (t0 % N_FULL) * HG + tl.arange(0, HG)).to(tl.int32)
    for t in tl.range(core, TASK_NUM, NPROG):
        row = t // N_FULL
        tile = t % N_FULL
        p = p_next  # id for this iteration; converted to i32 last iteration
        # Stage the next window first; it is only consumed at the body's end.
        nt = tl.minimum(t + NPROG, TASK_NUM - 1)
        p_raw = tl.load(pool_ids_ptr + (nt // N_FULL) * pid_s0
                        + (nt % N_FULL) * HG + tl.arange(0, HG))
        pid = tl.where(p >= 0, p * POOL_SIZE, -1)
        for _ in tl.static_range(LOG_PS):
            pid = tl.interleave(pid, pid)
        cols = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        tl.store(out_ptr + row * out_s0 + cols, pid | o)
        # In-body consume point, after the vector chain and the store.
        p_next = p_raw.to(tl.int32)

    # Tail (border tile) stays outside the main loop.
    for b in tl.range(core, ROWS, NPROG):
        bcols = N_FULL * BLOCK_COLS + tl.arange(0, BORDER)
        bo = tl.arange(0, BORDER) & (POOL_SIZE - 1)
        bmask = bcols < OUT_COLS
        bis_history = bcols < TOPK
        bpid = tl.load(pool_ids_ptr + b * pid_s0 + bcols // POOL_SIZE,
                       mask=bmask & bis_history, other=-1)
        bpid = bpid.to(tl.int32)
        bhist_out = tl.where(bpid >= 0, bpid * POOL_SIZE + bo, -1)

        seq_len = tl.load(seq_lens_ptr + b)
        btail_start = (seq_len // POOL_SIZE) * POOL_SIZE
        btail_count = seq_len - btail_start
        btail_off = bcols - TOPK
        bis_tail = (btail_off >= 0) & (btail_off < btail_count)
        btail_out = tl.where(bis_tail, btail_start + btail_off, -1)

        bres = tl.where(bis_history, bhist_out, btail_out)
        tl.store(out_ptr + b * out_s0 + bcols, bres, mask=bmask)


# ----- upstream_repos/mojo_opset_prs/pr571_mojo_opset_kernels_npu_a2_triton_expand_pools_and_append_tail.py#L230-L301 -----
def _expand_pools_and_append_tail_impl(pool_ids, seq_lens, pool_size, out):
    rows, n_groups = pool_ids.shape
    if rows == 0 or n_groups == 0:
        return
    topk = n_groups * pool_size
    out_cols = topk + pool_size - 1
    # Tile width is the only shape-dependent knob (tuned on 910B3): prefill
    # rows prefer 1024 columns and >= 2048 rows prefer 2048 (per-program
    # overhead, not lane count, was the limit); small decode batches stay at
    # 256 because 96 rows cannot fill the vector cores with only 3 tiles.
    if rows >= 2048:
        BLOCK_COLS = 2048
    elif rows >= 1024:
        BLOCK_COLS = 1024
    else:
        BLOCK_COLS = 2048 if (topk >= 2048 and topk % 2048 == 0) else 256
    n_full = topk // BLOCK_COLS  # tiles fully inside the history region
    # Fold the tail into the last full tile only when the history region is
    # exactly whole tiles; otherwise keep the grid (cdiv) and its border tile.
    tail_fold = rows < 1024 and n_full > 0 and topk % BLOCK_COLS == 0
    n_tiles = n_full if tail_fold else triton.cdiv(out_cols, BLOCK_COLS)
    border = triton.next_power_of_2(max(1, out_cols - n_full * BLOCK_COLS))
    # The window+interleave expand needs pool_size to be a power of two that
    # divides the tile (it is 4 in production); otherwise fall back to the
    # per-lane gather.
    use_win = (pool_size & (pool_size - 1)) == 0 and BLOCK_COLS % pool_size == 0
    num_core = get_num_cores("vector")
    if rows >= 1024 and use_win and n_full > 0:
        # Prefill goes through the 1D bound-core kernel with manual prefetch so
        # MTE2 overlaps the vector chain. Decode keeps the 2D kernel: it folds
        # the tail into the last full tile (grid rows x 1, no border program)
        # and the 9-13us range is dominated by fixed launch overhead.
        _expand_pools_and_append_tail_1d_kernel[(num_core,)](
            pool_ids,
            seq_lens,
            out,
            TOPK=topk,
            OUT_COLS=out_cols,
            POOL_SIZE=pool_size,
            BLOCK_COLS=BLOCK_COLS,
            HG=max(1, BLOCK_COLS // pool_size),
            LOG_PS=pool_size.bit_length() - 1,
            N_FULL=n_full,
            TASK_NUM=rows * n_full,
            NPROG=num_core,
            ROWS=rows,
            BORDER=border,
            pid_s0=pool_ids.stride(0),
            out_s0=out.stride(0),
        )
        return
    _expand_pools_and_append_tail_kernel[(rows, n_tiles)](
        pool_ids,
        seq_lens,
        out,
        POOL_SIZE=pool_size,
        BLOCK_COLS=BLOCK_COLS,
        HG=max(1, BLOCK_COLS // pool_size),
        LOG_PS=pool_size.bit_length() - 1,
        N_FULL=n_full,
        TOPK=topk,
        OUT_COLS=out_cols,
        WIN=use_win,
        OFLAT=BLOCK_COLS % pool_size == 0,
        AND_PS=use_win,
        BSPLIT=rows >= 1024,
        BORDER=border,
        TAIL_IN_LAST=tail_fold,
        BLOCK_TAIL=border,
        pid_s0=pool_ids.stride(0),
        out_s0=out.stride(0),
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====

# ===== host launcher =====
# ``_expand_pools_and_append_tail_impl`` (sliced verbatim above) is the launcher: it
# picks BLOCK_COLS / tail folding exactly like upstream and dispatches to the 2D grid
# kernel or to the bound-core 1D kernel. Its only out-of-file dependency,
# ``get_num_cores``, is sliced right before it.

_IDS_MAX = 4096  # ids stay far below 2**31 / pool_size: no int32 overflow in-kernel
_SENTINEL = -7   # pre-fills `out` so any column the kernel leaves unwritten is caught


def _make_pool_ids(rows, n_groups, invalid_frac, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, _IDS_MAX, (rows, n_groups), generator=gen)
    keep = torch.rand((rows, n_groups), generator=gen) >= invalid_frac
    ids = torch.where(keep, ids, torch.full_like(ids, -1))
    if rows >= 2:
        ids[rows - 1] = -1  # one fully invalid row
    return ids.to(dtype)


# ===== PyTorch golden reference =====
def _golden(pool_ids, seq_lens, pool_size):
    rows, n_groups = pool_ids.shape
    topk = n_groups * pool_size
    out = torch.full((rows, topk + pool_size - 1), -1, dtype=torch.int32)
    if rows == 0 or n_groups == 0:
        return out
    col = torch.arange(topk)
    grp = col // pool_size  # history column -> selected pool / offset inside the pool
    off = col % pool_size
    ids = pool_ids.to(torch.int64)[:, grp]  # [rows, topk]
    hist = ids * pool_size + off
    out[:, :topk] = torch.where(ids >= 0, hist, torch.full_like(hist, -1)).to(torch.int32)
    if pool_size == 1:
        return out
    tail_off = torch.arange(pool_size - 1)
    seq = seq_lens.to(torch.int64).unsqueeze(1)
    tail_start = (seq // pool_size) * pool_size  # first token of the incomplete pool
    tail = tail_start + tail_off  # [rows, pool_size - 1]
    in_tail = tail_off < (seq - tail_start)  # valid only while offset < pool remainder
    out[:, topk:] = torch.where(in_tail, tail, torch.full_like(tail, -1)).to(torch.int32)
    return out


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _run_kernel(pool_ids, seq_lens, pool_size, out):
    pool_ids = pool_ids.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    out = out.to(DEVICE)
    _expand_pools_and_append_tail_impl(pool_ids, seq_lens, pool_size, out)
    torch.npu.synchronize()
    return out.cpu()


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        # Production decode width: WIN/OFLAT/AND_PS fast path, tail folded into the
        # last full tile (N_FULL=1, TAIL_IN_LAST); seq_len modes 0 / tiny / exact / random.
        pytest.param(
            dict(rows=12, n_groups=64, pool_size=4, ids_dtype=torch.int64,
                 invalid_frac=0.3, seed=1,
                 seq_lens=[0, 1, 2, 3, 4, 7, 31, 100, 101, 102, 103, 104]),
            id="decode_pool4_win_tail_fold",
        ),
        # Non-power-of-two pool: per-lane gather fallback (WIN/OFLAT/AND_PS all False)
        # on a masked border tile that is the whole row (N_FULL=0).
        pytest.param(
            dict(rows=4, n_groups=7, pool_size=3, ids_dtype=torch.int32,
                 invalid_frac=0.25, seed=2, seq_lens=[0, 1, 2, 5]),
            id="pool3_gather_whole_row",
        ),
        # rows >= 1024 is the smallest size the launcher routes to the bound-core 1D
        # kernel (in-kernel task dispatch + border loop); all tail phases present.
        pytest.param(
            dict(rows=1024, n_groups=256, pool_size=4, ids_dtype=torch.int64,
                 invalid_frac=0.1, seed=3, seq_lens=[(i * 7) % 64 for i in range(1024)]),
            id="prefill_1d_kernel",
        ),
    ],
)
def test_expand_pools_and_append_tail(case):
    pool_ids = _make_pool_ids(case["rows"], case["n_groups"], case["invalid_frac"],
                              case["ids_dtype"], case["seed"])
    seq_lens = torch.tensor(case["seq_lens"], dtype=torch.int32)
    pool_size = case["pool_size"]
    out_cols = case["n_groups"] * pool_size + pool_size - 1
    out = torch.full((case["rows"], out_cols), _SENTINEL, dtype=torch.int32)

    got = _run_kernel(pool_ids, seq_lens, pool_size, out)
    expected = _golden(pool_ids, seq_lens, pool_size)

    assert tuple(got.shape) == tuple(expected.shape)
    assert got.dtype == torch.int32
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert not (got == _SENTINEL).any(), "kernel left output columns unwritten"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
