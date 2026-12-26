# SPDX-License-Identifier: Apache-2.0
"""select_candidate_blocks 的泛化性精度测试。

Source: https://github.com/XPU-Forces/mojo_opset/pull/538
Local source: upstream_repos/mojo_opset_prs/pr538_mojo_opset_kernels_npu_a2_triton_candidate_blocks.py#L33 (commit mojo_opset PR 538 head snapshot)
Semantics: DSA candidate-block selection over packed logits [rows, width]: block b of row r covers columns [start + b*block_size, start + (b+1)*block_size) where start = row_ks[r // row_repeat] (0 when row_ks is None); the block score is the max (NaN propagated) over its columns inside [start, min(end, width)), blocks with no valid column score -inf; the newest block ((end-start-1)//block_size) is pinned to +inf; torch.topk then yields up to topk_blocks block ids written into the int32 tensor out, and every -inf slot is written as -1.
Generalization: 4 variants: fp32 with stride-2 logits/out views, partial tail blocks and an empty row (STRIDED window branch); bf16 contiguous with row_repeat=2 decode-style bounds and topk_blocks > nblocks (PAIR branch, -1 padding); fp32 contiguous with non-power-of-two block_size=3 and one NaN (masked non-POW2 path); fp32 contiguous with block_size=16 and a wide row (TILE=128 fallback, WIDE_MULT>1 tail fill with WTAIL).
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: Only the A2 (910B3) file is sliced: the A5 file defines same-named _block_scores_kernel/_store_candidates_kernel and is intentionally not included. The A2 launch ladder (tile/split, I32/SC2/SPLIT2/HOIST) is 910B3 tuning; on other NPU models only the math is guaranteed. The upstream @libentry() decorators depend on the mojo_opset package and are removed via drop (no effect on computation); _max_with_nan, _block_scores_kernel, _store_candidates_kernel and the host launcher _select_candidate_blocks_impl are sliced verbatim by line. The kernel uses only standard Triton APIs (tl.maximum(propagate_nan), tl.split/reshape/interleave, tl.reduce), no Ascend-specific extension; the launcher annotation Tensor | None needs Python 3.10+. Golden is pure torch recomputation: scores are cast to the logits dtype before topk to mirror scores = logits.new_empty(...). Output is int32 block ids, compared exactly (rtol = atol = 0); no tolerance is relaxed. The WIDE_FILL branch needs nblocks >= 2 tiles, so that variant uses the smallest legal width (4100). The internal valid_blocks row is not observable through the launcher and is not asserted.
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
# ----- upstream_repos/mojo_opset_prs/pr538_mojo_opset_kernels_npu_a2_triton_candidate_blocks.py#L27-L29 -----
@triton.jit
def _max_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


# ----- upstream_repos/mojo_opset_prs/pr538_mojo_opset_kernels_npu_a2_triton_candidate_blocks.py#L32-L361 -----
# (dropped L32-L32)
@triton.jit(do_not_specialize=["width", "nblocks"])
def _block_scores_kernel(
    logits,
    starts,
    ends,
    scores,
    valid_blocks,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    stride_scores,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
    EXACT_TILES: tl.constexpr,
    STRIDED: tl.constexpr,
    WIDE_FILL: tl.constexpr,
    WIDE_MULT: tl.constexpr,
    WTAIL: tl.constexpr,
    SPLIT2: tl.constexpr,
    SC2: tl.constexpr,
    HOIST: tl.constexpr,
    I32: tl.constexpr,
    PAIR: tl.constexpr,
):
    # Writes each row's valid block count.
    row = tl.program_id(0).to(tl.int64)
    if I32:
        # Same boundary cast as _mask_candidates_kernel (see its R3 note): the
        # perf-harness prefill cases build `ends` with torch.arange, i.e. int64,
        # and an i64 operand promotes the whole downstream scalar chain
        # (col_end/length/num_valid/num_full and every `cols < col_end` compare)
        # into i64, which scalarises on A2. Column offsets always fit in i32.
        start = tl.load(starts + row // ROW_REPEAT * stride_start).to(tl.int32) \
            if HAS_STARTS else 0
        end = tl.load(ends + row // ROW_REPEAT * stride_end).to(tl.int32)
    else:
        start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
        end = tl.load(ends + row // ROW_REPEAT * stride_end)
    col_end = tl.minimum(end, width)
    length = tl.maximum(col_end - start, 0)
    num_valid = tl.cdiv(length, BLOCK_SIZE)
    # P16 three-state tile: complete-block count for the full-tile test in
    # the loop. num_valid counts the possibly-partial tail block, so a tile
    # admitted on num_valid could read past col_end exactly when the tail
    # block is partial and num_valid % TILE == 0; num_full admits only
    # tiles whose every block is complete, making `cols < col_end`
    # provably all-true on that path.
    num_full = length // BLOCK_SIZE
    # R5/BS-new-1: the pinned "newest" block is a single lane in a single tile,
    # yet the per-lane `blocks == pin` compare + select ran in *every* tile
    # (P0 sim baseline attributes 7.4% of this kernel to it). Reduce it to a
    # per-tile scalar branch; `pin` is an address-free block id, so i32 keeps
    # the compare out of the i64 lane chain.
    pin = ((end - start - 1) // BLOCK_SIZE).to(tl.int32)
    has_pin = end > start
    if tl.program_id(1) == 0:
        tl.store(valid_blocks + row, num_valid)
    elems_range = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
    # P16 (redundant_boundary_operation): when BLOCK_SIZE is a power of two
    # the elems mask is vacuous, and when width is TILE-aligned the store
    # mask is vacuous — both fold away via constexpr branches (KVR-provable
    # identities; runtime branches measured 0.723x, must stay constexpr).
    POW2_BS: tl.constexpr = triton.next_power_of_2(BLOCK_SIZE) == BLOCK_SIZE
    num_tiles = tl.cdiv(nblocks, TILE)
    if HOIST and not STRIDED:
        # R12/B10 loop-invariant form of the per-tile address chain (see the
        # HOIST branch below). `colrel` is the [ELEMS, TILE] intra-tile column
        # pattern, so the per-tile addressing is one scalar step.
        colrel = tl.arange(0, TILE)[None, :] * BLOCK_SIZE + elems_range[:, None]
        step_col = TILE * BLOCK_SIZE * stride_col
        base_addr = logits + row * stride_row + start * stride_col + colrel * stride_col
    for tile_id in range(tl.program_id(1), num_tiles, tl.num_programs(1)):
        blocks = tile_id * TILE + tl.arange(0, TILE)
        # End clipping (a5 自研 endclip): a tile whose first block lies past
        # the row's num_valid is entirely masked — skip the load + reduce
        # tree and store the -inf constant directly. The store itself must
        # NOT be skipped: scores is uninitialized memory and topk scans the
        # whole row, so an unwritten tail would leak garbage into the
        # candidates. Uniform per-tile scalar branch; tile t is empty iff
        # t*TILE >= num_valid.
        if tile_id * TILE < num_valid:
            # R10/B1 (strided window read): with stride_col == 2 the [ELEMS, TILE]
            # tile has its *innermost* axis strided, so every access degenerates
            # into a short segment and MTE2 collapses (probe
            # opt_runs/probes/probe_bs_strided_seg.py, same shape as
            # decode-strided-B256-128K: [8,128] tile 7.0 GB/s vs a 2*BLOCK
            # contiguous window 240 GB/s useful / 480 GB/s physical). Read the
            # underlying 2*BLOCK window per block instead — its even lanes are
            # exactly the logical columns — so the whole tile becomes one bulk
            # DMA. The window of block c covers physical
            # [2*(start+c*BLOCK), 2*(start+(c+1)*BLOCK)-1], which stays inside
            # the row buffer (stride_row >= 2*width) for every complete block;
            # the partial tail tile keeps a masked load.
            if STRIDED:
                WB: tl.constexpr = 2 * triton.next_power_of_2(BLOCK_SIZE)
                bw = tl.arange(0, WB)
                # Physical window base of each block; `+ bw` (not `* stride_col`)
                # is what keeps the innermost axis unit-stride — the whole point
                # of this branch.
                #
                # R14/B14: `stride_col` is a kernel argument, so the compiler
                # cannot see that a window ends exactly where the next one
                # starts. The read-shape probe
                # (opt_runs/probes/probe_bs_read_seg.py, same 201 MB of useful
                # bytes) makes that fatal: identical access pattern, 16 KiB
                # contiguous windows 996 GB/s, but with a runtime column stride
                # in place of the literal 2 only 221 GB/s (4.5x). This branch is
                # only entered when stride_col == 2, so spell it out: the TILE
                # 64 B windows then merge into one 16 KiB bulk DMA.
                if SC2:
                    wbase = (start + blocks * BLOCK_SIZE) * 2
                else:
                    wbase = (start + blocks * BLOCK_SIZE) * stride_col
                waddr = logits + row * stride_row + wbase[:, None] + bw[None, :]
                wcol = start + blocks[:, None] * BLOCK_SIZE + bw[None, :] // 2
                even = bw % 2 == 0
                keep_lane = even if POW2_BS else even & (bw // 2 < BLOCK_SIZE)
                if SPLIT2:
                    # R11/B8 (de-interleave instead of a lane select): the
                    # simulator (out_r10_bs_strided) bills the even-lane
                    # `tl.where(keep_lane, win, -inf)` a quarter of the kernel
                    # (25.8%), i.e. a full 2*TILE f32 select just to throw half
                    # the lanes away. Reshaping the window to [TILE, WB//2, 2]
                    # and splitting the last axis drops the odd lanes for free
                    # and halves the axis-1 reduce width.
                    if (tile_id + 1) * TILE <= num_full:
                        win = tl.load(waddr).to(tl.float32)
                    else:
                        win = tl.load(
                            waddr, wcol < col_end, other=-float("inf")
                        ).to(tl.float32)
                    sel, _odd = tl.split(tl.reshape(win, (TILE, WB // 2, 2)))
                    if not POW2_BS:
                        sel = tl.where(
                            tl.arange(0, WB // 2)[None, :] < BLOCK_SIZE,
                            sel,
                            -float("inf"),
                        )
                elif (tile_id + 1) * TILE <= num_full:
                    win = tl.load(waddr).to(tl.float32)
                    sel = tl.where(keep_lane[None, :], win, -float("inf"))
                else:
                    sel = tl.load(
                        waddr, keep_lane[None, :] & (wcol < col_end), other=-float("inf")
                    ).to(tl.float32)
                reduced = tl.reduce(sel, 1, _max_with_nan)
            else:
                # Wide-vector merged reduction (a5 自研): [ELEMS, TILE] layout,
                # reduce along axis=0 — per-block max is full-width vector vmax.
                # R11/B7 (reverted): folding the column stride into a per-block
                # base (`wbase[None, :] + elems_range[:, None]`, an affine 2D
                # block) changes nothing on 910B3 — prefill-8192 9298.0 vs
                # 9302.3us, decode-B256-128K 96.89 vs 96.56us — so folding the
                # stride into a per-block base does not help. A flat contiguous
                # read + axis-1 reduce is much worse on top of that (0.71x
                # prefill / 0.30x decode): the horizontal reduce inside a
                # [TILE, BLOCK] tile costs more than the transpose it would
                # remove. Keep the [ELEMS, TILE] / axis-0 form.
                if HOIST:
                    # R12/B10: the per-tile address chain is the scalar cost
                    # (sim out_r10_bs: aiv_scalar 0.84 on prefill-8192, and
                    # neither TILE=256/512 nor num_stages moves it — both were
                    # re-measured this round: 9994/15112us vs 9304us). Split it
                    # into a loop-invariant [ELEMS, TILE] offset and one scalar
                    # step per tile, so each iteration is a single vector add
                    # off `base_addr` instead of rebuilding `cols * stride_col`.
                    addr = base_addr + tile_id * step_col
                    cols = start + tile_id * (TILE * BLOCK_SIZE) + colrel
                else:
                    cols = start + blocks[None, :] * BLOCK_SIZE + elems_range[:, None]
                    addr = logits + row * stride_row + cols * stride_col
                # P16 three-state tile: a tile whose every block is complete has
                # a provably all-true `cols < col_end` mask, so that path drops
                # the mask entirely — the per-line mask compare + other-select
                # machinery compiles away and the load can go down the bulk
                # path. Uniform per-tile scalar branch; partial tiles keep the
                # masked path.
                if PAIR:
                    # R17/A1 (paired contiguous run): with a bf16 logits tensor
                    # and BLOCK_SIZE=8 the [ELEMS, TILE] tile's innermost axis is
                    # only 8*2 = 16 B, half of the 32 B DMA burst A2 needs, and
                    # MTE2 collapses: the same shape reads at ~21 GB/s instead of
                    # the ~1.3 TB/s the 32 B fp32 layout reaches (probe, workdir
                    # harness, one module, one shape 256x131072:
                    #   bf16 16 B -> 2778.9us, bf16 32 B -> 89.8us,
                    #   bf16 64 B -> 77.4us, fp32 32 B -> 67.6us,
                    #   fp32 16 B -> 5484.8us).
                    # Pair two adjacent blocks into one column so the inner run
                    # is 2*BLOCK_SIZE elements (32 B on bf16/8), then split the
                    # axis back for the per-block reduce. Selection output is
                    # bit-identical (14 shape x dtype combos, out_equal=True).
                    # Measured (10-iter mean, same inputs as the A/B above):
                    #   256x32768 767.9 -> 120.7, 256x65536 1464.1 -> 223.5,
                    #   256x131072 2778.9 -> 426.2, 6x32768 26.6 -> 7.8,
                    #   6x131072 99.1 -> 21.7, 1536x131072 16702 -> 2512,
                    #   8192x131072 88832 -> 13328.
                    # fp32 must NOT take this branch: it is already at 32 B and
                    # the paired form costs 2-4x (256x131072 64.4 -> 418.4,
                    # prefill 3196 -> 13258), which is why the host gates it on
                    # element_size * BLOCK_SIZE < 32.
                    TP: tl.constexpr = TILE // 2
                    RUN: tl.constexpr = 2 * triton.next_power_of_2(BLOCK_SIZE)
                    pcols = (
                        start
                        + tile_id * (TILE * BLOCK_SIZE)
                        + tl.arange(0, RUN)[:, None]
                        + tl.arange(0, TP)[None, :] * RUN
                    )
                    paddr = logits + row * stride_row + pcols * stride_col
                    if (tile_id + 1) * TILE <= num_full:
                        pval = tl.load(paddr).to(tl.float32)
                    else:
                        pval = tl.load(
                            paddr, pcols < col_end, other=-float("inf")
                        ).to(tl.float32)
                    # R17/A2 (masked axis-0 reduce): splitting the paired lane
                    # axis with `reshape(TP, 2, BLOCK)` + axis-2 reduce costs
                    # 5.8x over the load floor, and the cost is dtype specific
                    # while the load is not (probe, 256x131072, TILE=512,
                    # split=2, no bounds: pair load + one axis-0 reduce =
                    # 144us bf16 / 136us fp32; current 3D form = 833/756;
                    # 3D load without the reshape = 505/494). Two masked
                    # axis-0 reduces keep the vector-friendly axis and land at
                    # 203/198; `tl.interleave` restores block order for +115.
                    # Block order is a contract of `scores`/`valid_blocks`.
                    # In the op itself this form is 1.4x over the 3D one:
                    # decode-n1 638 -> 446us, decode-n6 3653 -> 2606us,
                    # prefill 20128 -> 14248us, while the fp32 / strided /
                    # short-row cases stay put (they take the unpaired path).
                    half = tl.arange(0, RUN)[:, None] < triton.next_power_of_2(
                        BLOCK_SIZE
                    )
                    lo = tl.where(half, pval, -float("inf"))
                    hi = tl.where(half, -float("inf"), pval)
                    reduced = tl.interleave(
                        tl.reduce(lo, 0, _max_with_nan),
                        tl.reduce(hi, 0, _max_with_nan),
                    )
                elif (tile_id + 1) * TILE <= num_full:
                    if POW2_BS:
                        values = tl.load(addr).to(tl.float32)
                    else:
                        values = tl.load(
                            addr,
                            elems_range[:, None] < BLOCK_SIZE,
                            other=-float("inf"),
                        ).to(tl.float32)
                    reduced = tl.reduce(values, 0, _max_with_nan)
                else:
                    if POW2_BS:
                        # R12/B11 (rejected): the block-granular equivalent of
                        # this mask — `(blocks * BLOCK_SIZE < col_end - start)`
                        # broadcast over the elems axis, valid whenever the clip
                        # is block aligned — is 1-15% *slower*: the [1, TILE]
                        # predicate needs a layout conversion on 910B3, so the
                        # load loses its element mask but gains a broadcast
                        # (packed-prefill-8192-128K 741/743 -> 748/751us,
                        # decode-B256-128K 86.5/93.2 -> 107.1/106.6us, aiv_vec
                        # 0.08 -> 0.49). Keep the [ELEMS, TILE] element compare.
                        values = tl.load(
                            addr,
                            cols < col_end,
                            other=-float("inf"),
                        ).to(tl.float32)
                    else:
                        values = tl.load(
                            addr,
                            (elems_range[:, None] < BLOCK_SIZE) & (cols < col_end),
                            other=-float("inf"),
                        ).to(tl.float32)
                    reduced = tl.reduce(values, 0, _max_with_nan)
            # R5/BS-new-1: pin is applied only by the tile that owns it.
            if has_pin & (tile_id == pin // TILE):
                reduced = tl.where(blocks == pin, float("inf"), reduced)
            if EXACT_TILES:
                tl.store(scores + row * stride_scores + blocks, reduced)
            else:
                tl.store(scores + row * stride_scores + blocks, reduced, blocks < nblocks)
        elif not WIDE_FILL:
            neg = tl.full([TILE], -float("inf"), tl.float32)
            if EXACT_TILES:
                tl.store(scores + row * stride_scores + blocks, neg)
            else:
                tl.store(scores + row * stride_scores + blocks, neg, blocks < nblocks)
    # R10/B2 (packed tail fill): everything past `first_empty * TILE` is a
    # constant -inf region, and on packed-prefill-8192-128K it is 99.98% of the
    # row (16 valid columns inside 131072). The per-tile store above writes it
    # in TILE-wide (512 B) descriptors — 1M of them across the case.
    #
    # R13/W1 (segment width): `scores` holds one f32 *per block*, so the old
    # fixed `8 * TILE` chunk is only 8*128*4 = 4 KiB at TILE=128 — measurable
    # only at 989 GB/s on the pure-write probe (opt_runs/probes/
    # probe_store_bw.py: 4 KiB 989, 8 KiB 1263, 16 KiB 1315, 32 KiB 1313,
    # 64 KiB 1283 GB/s), i.e. 93.75% of this case's bytes sat on the *worst*
    # rung. WIDE_MULT is set from the host so every case gets a 16 KiB chunk
    # (4096 blocks, the probe's plateau); the UB cost is 16 KiB, which the
    # non-strided tile buffers tolerate.
    # R13/W2 (masked tail): with 4x wider chunks `nblocks - wide_lo` is no
    # longer a multiple of WIDE, and flooring would hand the 896-block
    # remainder back to 512 B descriptors — exactly the cost being removed.
    # WTAIL closes it with one masked WIDE store instead.
    first_empty = tl.cdiv(num_valid, TILE)
    WIDE: tl.constexpr = WIDE_MULT * TILE
    if WIDE_FILL:
        wide_lo = first_empty * TILE
        if WTAIL:
            n_wide = tl.maximum(tl.cdiv(nblocks - wide_lo, WIDE), 0)
        else:
            n_wide = tl.maximum((nblocks - wide_lo) // WIDE, 0)
        for w_id in range(tl.program_id(1), n_wide, tl.num_programs(1)):
            off = wide_lo + w_id * WIDE + tl.arange(0, WIDE)
            neg = tl.full([WIDE], -float("inf"), tl.float32)
            if WTAIL and (wide_lo + (w_id + 1) * WIDE > nblocks):
                tl.store(scores + row * stride_scores + off, neg, off < nblocks)
            else:
                tl.store(scores + row * stride_scores + off, neg)
        lo_tile = first_empty + n_wide * WIDE_MULT
        for tile_id in range(lo_tile + tl.program_id(1), num_tiles, tl.num_programs(1)):
            blocks = tile_id * TILE + tl.arange(0, TILE)
            neg = tl.full([TILE], -float("inf"), tl.float32)
            if EXACT_TILES:
                tl.store(scores + row * stride_scores + blocks, neg)
            else:
                tl.store(scores + row * stride_scores + blocks, neg, blocks < nblocks)


# ----- upstream_repos/mojo_opset_prs/pr538_mojo_opset_kernels_npu_a2_triton_candidate_blocks.py#L364-L409 -----
# (dropped L364-L364)
@triton.jit(do_not_specialize=["k"])
def _store_candidates_kernel(
    values,
    indices,
    output,
    out_stride_row,
    out_stride_col,
    k,
    OUT_K: tl.constexpr,
    TILE: tl.constexpr,
    K_FULL: tl.constexpr,
    STORE_EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    # P16 constant-boundary elimination: the grid covers exactly OUT_K
    # columns, so `cols < OUT_K` is provably all-true whenever TILE divides
    # OUT_K (STORE_EXACT); and when k == OUT_K the two load masks are
    # likewise vacuous (K_FULL). On the masked 910B3 baseline these three
    # per-line compares scalarize the whole copy (aiv_vec ~0.004).
    if K_FULL:
        value = tl.load(values + row * k + cols)
        index = tl.load(indices + row * k + cols)
    else:
        value = tl.load(values + row * k + cols, cols < k, other=-float("inf"))
        index = tl.load(indices + row * k + cols, cols < k, other=-1)
    # Round 2: topk indices are int64 but `output` is int32, so narrowing
    # before the padding select keeps the whole select chain in int32 (block
    # ids are < 2**15, exactly representable). The int64 select chain — not
    # the store — was the cost: opt_runs/probes/probe_round2.py on
    # decode-B256-128K measures st_where_i64 405.2us vs st_where_i32 5.2us
    # (78x), against a pure contiguous write floor of 4.1us (st_no_values).
    index = index.to(tl.int32)
    # NaN scores can occur during warmup; only -inf denotes padding.
    if STORE_EXACT:
        tl.store(
            output + row * out_stride_row + cols * out_stride_col,
            tl.where(value != -float("inf"), index, -1),
        )
    else:
        tl.store(
            output + row * out_stride_row + cols * out_stride_col,
            tl.where(value != -float("inf"), index, -1),
            cols < OUT_K,
        )


# ----- upstream_repos/mojo_opset_prs/pr538_mojo_opset_kernels_npu_a2_triton_candidate_blocks.py#L905-L1106 -----
def _select_candidate_blocks_impl(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    out: torch.Tensor,
    row_repeat: int = 1,
) -> None:
    """Select local block IDs by maximum score, pinning each row's newest block.

    Row bounds are in packed column space; absent starts mean zero.
    Decode rows share bounds in groups of ``row_repeat``. Output is -1 padded.
    """
    rows, width = logits.shape
    if not rows:
        return
    if not width:
        out.fill_(-1)
        return
    nblocks = triton.cdiv(width, block_size)
    scores = logits.new_empty((rows, nblocks))
    valid_blocks = torch.empty(rows, dtype=torch.int32, device=logits.device)
    # P12 + P33, rescanned for 910B3 (the A5 values — split<=32, TILE=512 —
    # degenerate here: one 512-block tile per program, so every program pays
    # the start/end load + num_valid prologue). Measured _block_scores_kernel
    # duration on an idle 910B3 over the 10 select shapes:
    #   decode regime (rows<=2048, wide row): TILE=512 beats 128 by 1.22-2.77x,
    #       and ~4 tiles/program (split=ceil(num_tiles/4)) beats split=32 by up
    #       to 42% (decode-B256-128K 76.5 -> 72.0us, mixed 49.2 -> 43.4us).
    #   prefill regime (rows>2048 or narrow row): TILE=512 with split=1 — the
    #       old "TILE=512 costs 1.9x" note predates the i32 fix and is inverted
    #       now (see R14/B15 below); rows alone already fills the cores, so
    #       every extra program is pure prologue (split=32 -> 11569us vs
    #       split=1 -> 9403us).
    #   non-unit column stride (CUDA-graph strided view): TILE=512 fails to
    #       compile (UB overflow — strided addressing needs a wider address
    #       buffer), so that shape stays on 128 with split=4 (14445us vs
    #       15567us at split=32).
    # TILE is also capped by UB: TILE*next_pow2(BLOCK_SIZE) above 4096 elements
    # overflows once strided/multi-buffered.
    if logits.stride(1) != 1:
        # R10/B1: the strided path reads a contiguous 2*BLOCK window per block
        # (see the STRIDED branch), so the old UB cap that forced TILE=128 no
        # longer applies. Single-case A/B (decode-strided-B256-128K, cold):
        # 128/4 14711us (old path) -> 1344 / 1150 (256/4) / 1082 (512/4) /
        # 1061 (512/8) / 1055 (512/16). The window tile costs 2x the UB of the
        # old layout, so it is capped at 4096 elements (TILE*2*BLOCK): TILE=512
        # compiles on the 8-wide decode shape but overflows once the accuracy
        # cases add starts/masked stores, TILE=1024 overflows everywhere.
        tile = 256
        while tile > 1 and tile * 2 * triton.next_power_of_2(block_size) > 4096:
            tile //= 2
        num_tiles = triton.cdiv(nblocks, tile)
        split = min(16, num_tiles)
    elif rows > 2048 or nblocks < 2048 or 512 * triton.next_power_of_2(block_size) > 4096:
        # R14/B15: this tier used to be pinned at TILE=128, on the old note that
        # TILE=512 "costs 1.9x on prefill-8192of128K (UB pressure/multi-buffer)".
        # That measurement predates the R12 i32 fix, which removed the scalar
        # chain that the wide tile amplified; re-measured cold it inverts.
        # The tier reads a [ELEMS, TILE] tile = 8*TILE*4B: 4 KiB at TILE=128,
        # and the read-shape probe puts 4 KiB contiguous segments at 827 GB/s
        # versus 1433 at 16 KiB (opt_runs/probes/probe_bs_read_seg.py), which is
        # exactly what prefill-8192of128K was paying (effective read 754 GB/s at
        # mte2 0.958). TILE=512 makes one 16 KiB segment: 5645.2 -> 3791.3us
        # (1.49x, effective read 1133 GB/s); prefill-1024of8K 71.1 -> 51.3us
        # (1.39x). TILE=1024 overflows UB (needs 216 KiB of the 192 KiB).
        # Known cost, measured: in the same kernel a 512-wide tile also drags the
        # -inf fill off the 16 KiB write plateau (packed-prefill-8192-128K
        # 1533 -> 1180 GB/s, 353 -> 455us). WIDE_MULT (8/16/32 KiB chunks),
        # WTAIL, num_stages and a [WIDE_MULT, TILE]-shaped store were all tried
        # and none of them recovers it (the 2D store scalarises outright); the
        # only fix left is a density test the host cannot make without a sync.
        # Across the case set the tier still wins by 1.8 ms, so TILE=128 stays
        # only as the UB fallback.
        fits = 512 * triton.next_power_of_2(block_size) <= 4096
        tile = 512 if fits else 128
        num_tiles = triton.cdiv(nblocks, tile)
        split = 1 if rows > 2048 else min(num_tiles, max(1, num_tiles // 4))
    elif nblocks <= 4096 and rows <= 16:
        # Narrow-row decode tier (e.g. packed 6x32768 -> 4096 blocks): with only
        # a handful of rows the decode ladder's `num_tiles // 4` leaves the cores
        # idle (6 rows x split 2 = 12 programs). Measured on that case (bf16,
        # warm, same kernel): TILE=256/split=16 27.2us vs TILE=512/split=2
        # 47.0us (1.73x). The 2048-column-per-program target is the one P12/P33
        # swept; only the row count no longer supplies the parallelism here, so
        # `split` takes over.
        # The `rows <= 16` gate is measured, not stylistic: the same rule on a
        # 256x32768 row-major shape (4096 blocks) starves the read instead —
        # TILE=256/split=8 34.2us vs TILE=512/split=2 26.4us (+29.5%), because
        # 256 rows already provide 512 programs and the narrow tile drops the
        # per-program read segment from 16 KiB to 8 KiB.
        fits = 256 * triton.next_power_of_2(block_size) <= 4096
        tile = 256 if fits else 128
        num_tiles = triton.cdiv(nblocks, tile)
        split = min(32, num_tiles, triton.cdiv(2048, rows))
    else:
        tile = 512
        num_tiles = triton.cdiv(nblocks, tile)
        split = min(32, max(1, num_tiles // 4))
    # R13/W1: fix the wide-fill chunk at 16 KiB (4096 blocks f32) instead of
    # the old "8 tiles", which only reached 4 KiB at TILE=128 — the worst rung
    # of the pure-write probe (989 vs 1315 GB/s at 16 KiB). The strided shape
    # keeps 8 tiles (8 KiB): its window tile already costs 16 KiB of UB.
    # The chunk is also capped at `nblocks // tile`, i.e. at the row length: a
    # narrow row (prefill-1024of8K, 1024 blocks = 4 KiB total) can never use a
    # wider store, yet the 16 KiB constant still inflates the compile's UB
    # footprint — A/B on that case: 4096-wide chunk 75.35us vs 1024-wide
    # 69.24us (-8.8%) with the wide loop never executing.
    wide_mult = 8 if logits.stride(1) != 1 else max(
        1, min(4096 // tile, nblocks // tile))
    # R13/W2b: the masked tail costs ~8% on a row that is only one chunk long
    # (prefill-1024of8K: 74.6 vs 69.2us over 3 interleaved rounds) even though
    # that loop never runs there — the extra 4096-lane predicated store inflates
    # the compile's UB/lowering. It is also neutral-to-negative on the decode
    # tier (decode-B256-128K: 3 rounds 109.0/98.7/104.4 vs 108.0/95.0/96.2,
    # inside that case's +-9% placement noise) where the old floor+tile loop is
    # only 7 descriptors. So keep it on the prefill tier only — the one with a
    # row per program and a fill region spanning many chunks.
    wtail = (wide_mult * tile < nblocks) and (rows > 2048 or nblocks < 2048)
    # R18/B14 fix: the STRIDED branch reads a 2*next_pow2(BLOCK_SIZE) window per
    # block, which is exactly the block's physical span only when BLOCK_SIZE is
    # a power of two. For a non-power-of-two BLOCK_SIZE the last complete block
    # of the last row would read 2*(next_pow2(BS) - BS) lanes past the tensor,
    # since the tile-level `(tile_id + 1) * TILE <= num_full` test is block
    # granularity, not window granularity. Such shapes keep the generic masked
    # path (its `elems_range < BLOCK_SIZE` mask never leaves the block).
    strided = logits.stride(1) == 2 and triton.next_power_of_2(block_size) == block_size
    # R14/B14: only the strided case takes this constexpr, so the other cases'
    # compiled kernels keep their previous constexpr set bit for bit.
    sc2 = strided
    # R17/A1: pair adjacent blocks only when the natural inner run is under the
    # 32 B DMA burst — i.e. bf16/fp16 with BLOCK_SIZE=8 (16 B). fp32 at 8 is
    # already 32 B and regresses 2-4x on the paired form (see the kernel note).
    # The strided branch reads its own 2*BLOCK window instead.
    pair = (
        logits.element_size() * block_size < 32
        and not strided
        and triton.next_power_of_2(block_size) == block_size
        and tile % 2 == 0
    )
    _block_scores_kernel[(rows, split)](
        logits,
        row_ks,
        row_ke,
        scores,
        valid_blocks,
        *logits.stride(),
        row_ks.stride(0) if row_ks is not None else 0,
        row_ke.stride(0),
        scores.stride(0),
        width,
        nblocks,
        block_size,
        row_ks is not None,
        row_repeat,
        TILE=tile,
        EXACT_TILES=width % (tile * block_size) == 0,
        STRIDED=strided,
        WIDE_FILL=True,
        WIDE_MULT=wide_mult,
        WTAIL=wtail,
        SPLIT2=True,
        SC2=sc2,
        HOIST=True,
        # The perf-harness prefill cases hand over i64 bounds; the cast at the
        # boundary keeps the scalar chain i32 (see the kernel's I32 note).
        I32=True,
        PAIR=pair,
    )
    # Keep the existing top-k tie behavior.
    top = scores.topk(min(topk_blocks, nblocks), dim=-1)
    # P12 + P33, rescanned for 910B3 (opt_runs/scan_store_tile.py). Long-row
    # prefill (rows > 2048) prefers TILE=2048 — fewer programs, so the
    # per-program prologue is amortised over a 2048-wide row: packed
    # 6833 -> 6404us, prefill-8192 13616 -> 13192us. The decode regime must
    # stay at 256: 512/1024 trade a <=1% win on decode-B256 for a 41% loss on
    # decode-B8 (16 programs cannot fill 40 cores) and a 10% loss on the
    # mixed-length batch, so the no-regression tier wins (Q3).
    # R0/S3 (#15 store_tile rescan, post i32-select): the old tier table
    # (2048 above 2048 rows, else 256) was measured while the select chain was
    # still int64 and scalarised. With the i32 chain, one 2048-wide write per
    # row wins everywhere: decode-B256-128K 14.4 -> 6.6us (2.18x),
    # n6-dspark 66.5 -> 18.8us (3.54x), B8 4.2 -> 2.2us (1.93x),
    # prefill-1024of8K 42.2 -> 25.9us (1.63x), long prefill unchanged
    # (1.01-1.02x). A non-unit out stride needs the wider address buffer that
    # 2048 overflows (UB: 2.0M bits vs 1.5M), so it keeps 256.
    store_tile = 2048 if out.stride(1) == 1 else 256
    while store_tile > 256 and topk_blocks % store_tile:
        store_tile //= 2
    store_k = top.values.shape[1]
    _store_candidates_kernel[(rows, triton.cdiv(topk_blocks, store_tile))](
        top.values,
        top.indices,
        out,
        *out.stride(),
        store_k,
        topk_blocks,
        store_tile,
        store_k == topk_blocks and topk_blocks % store_tile == 0,
        topk_blocks % store_tile == 0,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden =====
def _golden_select(logits, row_ks, row_ke, topk_blocks, block_size, row_repeat):
    """按源码契约复算 select_candidate_blocks 的 int32 块 id。

    行 r 的块 b 覆盖打包列 [start + b*bs, start + (b+1)*bs)，分数为落在
    [start, min(end, width)) 内各列的最大值（NaN 传播）；没有有效列的块为 -inf；
    每行最新块 ((end-start-1)//bs) 置为 +inf；topk 后分数为 -inf 的位置写 -1。
    分数先转成 logits 的 dtype 再 topk，对应上游 scores = logits.new_empty(...)。
    """
    rows, width = logits.shape
    dev = logits.device
    nblocks = -(-width // block_size)
    group = torch.arange(rows, device=dev) // row_repeat
    ends = row_ke[group].to(torch.int64)
    if row_ks is None:
        starts = torch.zeros(rows, dtype=torch.int64, device=dev)
    else:
        starts = row_ks[group].to(torch.int64)
    length = (ends.clamp(max=width) - starts).clamp(min=0)
    blk = torch.arange(nblocks, device=dev)[:, None]
    off = torch.arange(block_size, device=dev)[None, :]
    rel = blk * block_size + off
    idx = (starts[:, None, None] + rel[None]).reshape(rows, -1)
    idx = idx.clamp(min=0, max=width - 1)
    vals = logits.float().gather(1, idx).view(rows, nblocks, block_size)
    inside = rel[None] < length[:, None, None]
    scores = vals.masked_fill(~inside, float("-inf")).amax(dim=-1)
    # 块内任一有效列为 NaN 时分数为 NaN（对应 _max_with_nan），不依赖归约的 NaN 语义。
    scores = torch.where(torch.isnan(vals).any(dim=-1), float("nan"), scores)
    last = (ends - starts - 1).div(block_size, rounding_mode="floor")
    pinned = (ends > starts) & (last < nblocks)
    scores[pinned, last[pinned]] = float("inf")
    top = scores.to(logits.dtype).topk(min(topk_blocks, nblocks), dim=-1)
    expected = torch.full((rows, topk_blocks), -1, dtype=torch.int32, device=dev)
    expected[:, : top.indices.shape[1]] = torch.where(
        top.values != float("-inf"), top.indices, -1
    ).to(torch.int32)
    return expected


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== 泛化性测试 =====
def _bounds(vals, device):
    return torch.tensor(vals, dtype=torch.int32, device=device)


def _make_logits(rows, width, dtype, strided, device):
    gen = torch.Generator().manual_seed(20271225)
    base = torch.randn(rows, width * 2 if strided else width, generator=gen)
    base = base.to(dtype).to(device)
    return base[:, ::2] if strided else base


# rows = len(ends) * repeat；starts 为 None 表示全 0 起点。nan = (row, col) 处写入一个 NaN。
_CASES = {
    "fp32_strided_tail_bs8": dict(
        width=73, bs=8, dtype=torch.float32, strided=True, repeat=1,
        starts=[0, 5, 3, 0, 7, 1], ends=[0, 73, 72, 1, 11, 73]),
    "bf16_contig_decode_repeat2": dict(
        width=113, bs=8, dtype=torch.bfloat16, strided=False, repeat=2,
        starts=None, ends=[0, 1, 113, 60]),
    "fp32_contig_bs3_nan": dict(
        width=97, bs=3, dtype=torch.float32, strided=False, repeat=1,
        starts=[0, 4, 9, 0, 2], ends=[97, 0, 40, 7, 97], nan=(2, 12)),
    "fp32_contig_bs16_wide_fill": dict(
        width=4100, bs=16, dtype=torch.float32, strided=False, repeat=1,
        starts=[0, 8], ends=[4100, 700]),
}


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", sorted(_CASES))
def test_select_candidate_blocks(case):
    cfg = _CASES[case]
    topk_blocks = 16
    rows = len(cfg["ends"]) * cfg["repeat"]
    logits = _make_logits(rows, cfg["width"], cfg["dtype"], cfg["strided"], DEVICE)
    if "nan" in cfg:
        logits[cfg["nan"]] = float("nan")
    row_ks = None if cfg["starts"] is None else _bounds(cfg["starts"], DEVICE)
    row_ke = _bounds(cfg["ends"], DEVICE)
    if cfg["strided"]:
        out = torch.empty(rows, topk_blocks * 2, dtype=torch.int32, device=DEVICE)[:, ::2]
    else:
        out = torch.empty(rows, topk_blocks, dtype=torch.int32, device=DEVICE)
    expected = _golden_select(
        logits, row_ks, row_ke, topk_blocks, cfg["bs"], cfg["repeat"]
    )
    _select_candidate_blocks_impl(
        logits, row_ks, row_ke, topk_blocks, cfg["bs"], out, cfg["repeat"]
    )
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()
    nblocks = -(-cfg["width"] // cfg["bs"])
    assert out.shape == expected.shape
    assert out.dtype == expected.dtype == torch.int32
    assert bool(((out >= -1) & (out < nblocks)).all())
    assert bool(torch.isfinite(out.to(torch.float32)).all())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
