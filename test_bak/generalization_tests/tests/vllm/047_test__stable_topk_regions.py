# SPDX-License-Identifier: Apache-2.0
"""_stable_topk_regions 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/sparse_indexer.py#L493
Local source: upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer.py#L493 (commit 59e27f2)
Semantics: Stable top-k region selection from FP32 scores [rows, regions] given per-row history length (current). A general path keeps every chosen region whose score exceeds the cutoff, then fills ties at the cutoff in increasing region order; SORT=True emits ascending region ids (left-padded with -1, current region id last unless history_only); SORT=False keeps the deterministic unsorted decode order. When the top-k contains the whole (finite) history, all regions are emitted directly. Output is INT64 [rows, k (+1)].
Generalization: 4 variants: complete short history (lengths 0, 3, 4 with k 4); sorted output with integer-valued tied scores at the cutoff; unsorted (SORT=False) contract with k 6; history_only output with mixed short/long rows. Scores use a row stride larger than regions and a huge invalid tail.
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Kernel sliced verbatim with its helpers _all_region_ids and _emit_prefill_pages (the latter is only reached with PREPARE_PREFILL, not exercised). The upstream launcher select_regions depends on the indexer top-k backends and platform detection, so the test builds the top-k indices itself (torch.topk, -1 padded) and calls the kernel with the per_row launch parameters (BLOCK_K, BLOCK_SCAN 1024, BLOCK_SORT). Golden mirrors the kernel contract in pure Python/torch; integer outputs compared exactly.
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
DEVICE = "cuda" if torch.cuda.is_available() else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer.py#L37-L66 -----
@triton.jit
def _emit_prefill_pages(
    selected,
    col,
    row,
    Owners,
    Table,
    Pages,
    Indptr,
    K,
    OWNER_STRIDE: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    INDPTR_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
):
    start = tl.load(Indptr + row * INDPTR_STRIDE)
    end = tl.load(Indptr + (row + 1) * INDPTR_STRIDE)
    compact_col = col - (K + 1 - (end - start))
    valid = (col <= K) & (compact_col >= 0)
    owner = tl.load(Owners + row * OWNER_STRIDE)
    physical = tl.load(
        Table + owner * TABLE_ROW + selected // (BLOCK_SIZE // 8) * TABLE_COL,
        valid,
        other=0,
    )
    page = physical * PAGE_STRIDE + selected % (BLOCK_SIZE // 8)
    tl.store(Pages + start + compact_col, page, valid)



# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer.py#L416-L421 -----
@triton.jit
def _all_region_ids(current, col, K, HISTORY_ONLY: tl.constexpr):
    start = 0 if HISTORY_ONLY else K - current
    region = col - start
    end = tl.minimum(current, K) if HISTORY_ONLY else current + 1
    return tl.where((region >= 0) & (region < end), region, -1)


# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer.py#L492-L627 -----
@triton.jit(do_not_specialize=["SCORE_STRIDE"])
def _stable_topk_regions(
    Scores,
    Current,
    Indices,
    Scratch,
    Output,
    SCORE_STRIDE,
    INDEX_STRIDE: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    BLOCK_SORT: tl.constexpr,
    Table=None,
    Pages=None,
    Indptr=None,
    TABLE_ROW: tl.constexpr = 0,
    TABLE_COL: tl.constexpr = 0,
    BLOCK_SIZE: tl.constexpr = 8,
    PAGE_STRIDE: tl.constexpr = 1,
    PREPARE_PREFILL: tl.constexpr = False,
    Owners=None,
    OWNER_STRIDE: tl.constexpr = 0,
    INDPTR_STRIDE: tl.constexpr = 1,
    SORT: tl.constexpr = True,
    HISTORY_ONLY: tl.constexpr = False,
    OUTPUT_ROW: tl.constexpr = 0,
    OUTPUT_WIDTH: tl.constexpr = 0,
):
    row = tl.program_id(0)
    length = tl.load(Current + row).to(tl.int32)
    if HISTORY_ONLY:
        length = tl.maximum(length, 0)
    output_row = row.to(tl.int64) * OUTPUT_ROW
    col = tl.arange(0, BLOCK_K)
    chosen = tl.load(Indices + row * INDEX_STRIDE + col, col < K, other=-1)
    valid = (col < K) & (chosen >= 0) & (chosen < length)
    values = tl.load(Scores + row * SCORE_STRIDE + chosen, valid, other=float("inf"))
    # When Top-K contains every historical region, its ordering is irrelevant.
    # Non-finite scores or an incomplete selection take the general path.
    complete = tl.sum(valid.to(tl.int32), 0) == length
    short_finite = False
    if (length <= K) & complete:
        history = tl.load(Scores + row * SCORE_STRIDE + col, col < length, other=0)
        nonfinite = (history != history) | (tl.abs(history) == float("inf"))
        short_finite = tl.sum(nonfinite.to(tl.int32), 0) == 0
    if short_finite:
        output_col = tl.arange(0, BLOCK_SORT)
        selected = _all_region_ids(length, output_col, K, HISTORY_ONLY)
    else:
        threshold = tl.min(values, 0)
        above = valid & (values > threshold)
        above_rank = tl.cumsum(above.to(tl.int32))
        num_above = tl.sum(above.to(tl.int32), 0)
        # Unsorted output keeps the decode contract (-1 left padding, current
        # last) in DeepSelect's deterministic order, skipping the 1024 sort.
        if SORT:
            output = Scratch + row * (K + 1)
            pad = 0
        else:
            output = Output + output_row
            pad = 0 if HISTORY_ONLY else K - tl.minimum(length, K)
        # Also initialize capture/dummy rows whose scores can be NaN.
        tl.store(output + col, -1, col < K)
        if not HISTORY_ONLY:
            tl.store(output + K, length)
        tl.debug_barrier()
        tl.store(output + pad + above_rank - 1, chosen, above)
        # Public top-k backends need not prefer smaller IDs at the cutoff.
        # Keep every score above the cutoff and fill ties in increasing region order.
        needed = tl.minimum(length, K) - num_above
        found = 0
        start = 0
        offsets = tl.arange(0, BLOCK_SCAN)
        while (found < needed) & (start < length):
            region = start + offsets
            scores = tl.load(
                Scores + row * SCORE_STRIDE + region,
                region < length,
                other=float("inf"),
            )
            equal = (region < length) & (scores == threshold)
            rank = tl.cumsum(equal.to(tl.int32))
            tl.store(
                output + pad + num_above + found + rank - 1,
                region,
                equal & (found + rank <= needed),
            )
            found += tl.sum(equal.to(tl.int32), 0)
            start += BLOCK_SCAN

        if SORT:
            tl.debug_barrier()
            sorted_col = tl.arange(0, BLOCK_SORT)
            valid_sort = (
                sorted_col < tl.minimum(length, K) if HISTORY_ONLY else sorted_col <= K
            )
            selected = tl.load(output + sorted_col, valid_sort, other=2147483647)
            selected = tl.sort(selected, descending=False)
            if HISTORY_ONLY:
                selected = tl.where(sorted_col < tl.minimum(length, K), selected, -1)
        elif PREPARE_PREFILL:
            # Page metadata reads the row back; the unsorted layout (-1 left
            # padding, current last) already matches its compact-page contract.
            tl.debug_barrier()
            sorted_col = tl.arange(0, BLOCK_SORT)
            selected = tl.load(output + sorted_col, sorted_col <= K, other=-1)
            selected = selected.to(tl.int32)
        else:
            selected = tl.full([BLOCK_SORT], -1, tl.int32)

    col = tl.arange(0, BLOCK_SORT)
    if SORT or short_finite:
        tl.store(
            Output + output_row + col,
            selected,
            col < OUTPUT_WIDTH,
        )
    if PREPARE_PREFILL:
        _emit_prefill_pages(
            selected,
            col,
            row,
            Owners,
            Table,
            Pages,
            Indptr,
            K,
            OWNER_STRIDE,
            TABLE_ROW,
            TABLE_COL,
            INDPTR_STRIDE,
            BLOCK_SIZE,
            PAGE_STRIDE,
        )




# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 select_regions 的 per_row 启动逻辑；Top-K 索引由测试直接构造）=====
def _launch(scores, current, indices, k, output, *, sort=True, history_only=False):
    # scores: FP32 [rows, regions] (row stride may differ); current: INT32 [rows];
    # indices: INT32 [rows, k] top-k region ids; output: INT64 [rows, k (+1)].
    rows, regions = scores.shape
    scratch = torch.empty((rows, k + 1), device=scores.device, dtype=torch.int32)
    _stable_topk_regions[(rows,)](
        scores,
        current,
        indices,
        scratch,
        output,
        scores.stride(0),
        indices.stride(0),
        k,
        triton.next_power_of_2(k),
        1024,
        triton.next_power_of_2(max(k + 1, output.shape[1])),
        HISTORY_ONLY=history_only,
        OUTPUT_ROW=output.stride(0),
        OUTPUT_WIDTH=output.shape[1],
        SORT=sort,
    )


def _topk_indices(scores, current, k):
    # Per-row top-k region ids (as the upstream per_row backend would emit them);
    # rows shorter than k are padded with -1.
    rows = scores.shape[0]
    out = torch.full((rows, k), -1, dtype=torch.int32, device=scores.device)
    for r in range(rows):
        length = max(int(current[r]), 0)
        if length >= k:
            out[r] = torch.topk(scores[r, :length], k).indices.to(torch.int32)
        else:
            out[r, :length] = torch.arange(length, dtype=torch.int32, device=scores.device)
    return out


# ===== PyTorch golden reference =====
def _golden_row(scores_row, length, chosen, k, sort, history_only):
    need = min(max(length, 0), k)
    values = [float(scores_row[c]) if 0 <= c < length else float("inf") for c in chosen]
    complete = sum(v < float("inf") for v in values) == length
    if length <= k and complete and bool(torch.isfinite(scores_row[:max(length, 0)]).all()):
        # Every historical region is selected: ascending ids, no sort needed.
        prefix = [-1] * (k - need)
        return list(range(need)) + [-1] * (k - need) if history_only \
            else prefix + list(range(need + 1))
    threshold = min(values)
    above = [c for c, v in zip(chosen, values) if v < float("inf") and v > threshold]
    needed = max(need - len(above), 0)
    ties = [r for r in range(length) if float(scores_row[r]) == threshold][:needed]
    buf = [-1] * (k if history_only else k + 1)
    if not history_only:
        buf[k] = length
    pad = 0 if (sort or history_only) else k - need
    buf[pad:pad + len(above)] = above
    buf[pad + len(above):pad + len(above) + len(ties)] = ties
    if sort:
        return sorted(buf[:need]) + [-1] * (k - need) if history_only else sorted(buf)
    return buf[:k]


def _golden(scores, current, indices, k, sort, history_only):
    rows = []
    for r in range(scores.shape[0]):
        rows.append(_golden_row(scores[r], int(current[r]), indices[r].tolist(), k, sort,
                                history_only))
    return torch.tensor(rows, dtype=torch.int64, device=scores.device)


# ===== launcher / PyTorch golden / 泛化性测试 =====

# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(k=4, lengths=[0, 3, 4], sort=True, history_only=False, tied=False),
                     id="short_complete"),
        pytest.param(dict(k=4, lengths=[9, 12, 7, 5], sort=True, history_only=False, tied=True),
                     id="sorted_ties"),
        pytest.param(dict(k=6, lengths=[20, 11, 8], sort=False, history_only=False, tied=True),
                     id="unsorted_order"),
        pytest.param(dict(k=4, lengths=[2, 9, 0, 6], sort=True, history_only=True, tied=False),
                     id="history_only"),
    ],
)
def test_stable_topk_regions(case):
    dev = "cuda"
    torch.manual_seed(0)
    k, lengths = case["k"], case["lengths"]
    sort, history_only = case["sort"], case["history_only"]
    rows, regions = len(lengths), max(lengths) + 3
    assert regions > k
    if case["tied"]:
        scores = torch.randint(0, 4, (rows, regions + 3), device=dev).float()
    else:
        scores = torch.randn(rows, regions + 3, device=dev)
    # Strided score rows (SCORE_STRIDE != regions) and a huge invalid tail that must
    # never be selected.
    scores[:, regions:] = 100.0
    scores = scores[:, :regions]
    for r in range(rows):
        scores[r, lengths[r]:] = 1000.0
    current = torch.tensor(lengths, device=dev, dtype=torch.int32)
    padded = torch.full((rows, k + 2), -1, device=dev, dtype=torch.int32)
    padded[:, :k] = _topk_indices(scores, current, k)
    indices = padded[:, :k]  # INDEX_STRIDE = k + 2
    output = torch.empty((rows, k if history_only else k + 1), device=dev,
                         dtype=torch.int64)
    _launch(scores, current, indices, k, output, sort=sort, history_only=history_only)
    torch.cuda.synchronize()
    ref = _golden(scores, current, indices, k, sort, history_only)
    assert output.shape == ref.shape and output.dtype == torch.int64
    torch.testing.assert_close(output, ref, rtol=0, atol=0)
