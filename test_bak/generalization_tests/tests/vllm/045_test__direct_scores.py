# SPDX-License-Identifier: Apache-2.0
"""_direct_scores 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/sparse_indexer_scores.py#L13
Local source: upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer_scores.py#L13 (commit 59e27f2)
Semantics: Decode step: for every (token, KV group) row, score each live region r by sum over 8 heads of relu(dot(mean[r], query[token, group, head])) * weight[token, group, head]; query is FP8 e4m3 [tokens, groups, 8, 256], mean is the raw FP8 summary cache [pages, R, 256] (uint8, block-outer stride allowed) indexed through block_table[request, r // R]; region keys with physical page < 0 or >= pages read as zero. Per-row metadata: active (slot >= 0), position = seq_len - 1 (0 when inactive; query_len > 1 subtracts the token offset), current = position >> 3, lengths = current + 1, topk_lengths = current. Only the 128-region rounded live prefix of each score row is written; the tail is unspecified.
Generalization: 3 variants: single token with capacity 128; two KV groups per token with non-power-of-two capacity 200 (tail tile, score row padded to 256); query_len 2 with an inactive slot (position forced to 0). Inputs are built in the test with tiny sizes.
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Kernel sliced verbatim from local source. Launcher mirrors decode_summary_scores without the upstream DecodeIndexerMetadata NamedTuple (returns the raw tensors). Requires FP8 tl.dot, so the test skips on compute capability < 8.9. Golden recomputes the scores in float64 from the FP8 inputs; scores compared on the live prefix only with rtol/atol 1e-4, metadata compared exactly.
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
# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer_scores.py#L12-L112 -----
@triton.jit
def _direct_scores(
    Q,
    W,
    Mean,
    Table,
    Slots,
    SeqLens,
    Scores,
    Active,
    Positions,
    Current,
    Lengths,
    TopKLengths,
    Q_TOKEN: tl.constexpr,
    Q_GROUP: tl.constexpr,
    W_TOKEN: tl.constexpr,
    W_GROUP: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SEQ_STRIDE: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    REGIONS_PER_BLOCK: tl.constexpr,
    MEAN_BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    SCORE_ROW: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    WORKERS: tl.constexpr,
    ROW_GROUPS: tl.constexpr,
    QUERY_LEN: tl.constexpr,
):
    worker = tl.program_id(0)
    row = tl.program_id(1)
    # Rows are (token, KV group) pairs; each request has QUERY_LEN tokens.
    # A token at offset i of its request sees seq_len - (QUERY_LEN - 1 - i).
    token = row // ROW_GROUPS
    kv_group = row % ROW_GROUPS
    request = token // QUERY_LEN
    active = tl.load(Slots + token * SLOT_STRIDE) >= 0
    seq = tl.load(SeqLens + request * SEQ_STRIDE).to(tl.int64) - (
        QUERY_LEN - 1 - token % QUERY_LEN
    )
    position = tl.where(active, seq - 1, 0)
    current = position >> 3
    length = current + 1
    if worker == 0:
        tl.store(Active + row, active)
        tl.store(Positions + row, position)
        tl.store(Current + row, current)
        tl.store(Lengths + row, length)
        tl.store(TopKLengths + row, current)
    live_tiles = tl.cdiv(tl.minimum(tl.maximum(length, 0), CAPACITY).to(tl.int32), TILE)
    for tile in range(worker, live_tiles, WORKERS):
        region = tile * TILE + tl.arange(0, TILE)
        col = region // REGIONS_PER_BLOCK
        physical = tl.load(
            Table + request * TABLE_ROW + col, col < TABLE_COLS, other=-1
        )
        valid = (region < CAPACITY) & (physical >= 0) & (physical < CACHE_PAGES)
        d = tl.arange(0, 256)
        h = tl.arange(0, 16)
        raw = tl.load(
            Mean
            + (physical.to(tl.int64) * MEAN_BLOCK + region % REGIONS_PER_BLOCK * 256)[
                :, None
            ]
            + d[None, :],
            valid[:, None],
            other=0,
        )
        key = raw.to(tl.float8e4nv, bitcast=True)
        query = tl.load(
            Q.to(tl.pointer_type(tl.uint8))
            + token * Q_TOKEN
            + kv_group * Q_GROUP
            + h[None, :] * 256
            + d[:, None],
            h[None, :] < HEADS,
            other=0,
        )
        query = query.to(tl.float8e4nv, bitcast=True)
        dot = tl.dot(key, query, out_dtype=tl.float32, max_num_imprecise_acc=0)
        dot = tl.maximum(dot, 0.0)
        w = tl.load(W + token * W_TOKEN + kv_group * W_GROUP + h, h < HEADS, other=0)
        # FI's FP32 epilogue has four independent FMA chains followed by
        # left-associated addition. Keep this order, not a tree reduction.
        sums = tl.full((TILE, 4), 0, tl.float32)
        lane = tl.arange(0, 4)
        for group in tl.static_range(HEADS // 4):
            index = group * 4 + lane
            a = tl.gather(dot, tl.broadcast_to(index[None, :], (TILE, 4)), 1)
            weights = tl.gather(w, index, 0)
            sums = tl.fma(a, weights[None, :], sums)
        a = tl.gather(sums, tl.full((TILE, 1), 0, tl.int32), 1).reshape((TILE,))
        b = tl.gather(sums, tl.full((TILE, 1), 1, tl.int32), 1).reshape((TILE,))
        c = tl.gather(sums, tl.full((TILE, 1), 2, tl.int32), 1).reshape((TILE,))
        e = tl.gather(sums, tl.full((TILE, 1), 3, tl.int32), 1).reshape((TILE,))
        result = ((a + b) + c) + e
        tl.store(Scores + row * SCORE_ROW + region, result, region < CAPACITY)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 decode_summary_scores 的启动逻辑）=====
def _launch(query, weights, mean, block_table, slots, seq_lens, capacity, num_sms,
            row_groups=1, query_len=1):
    # query: [tokens, groups, 8, 256] FP8; weights: [tokens, groups, 8];
    # mean: [pages, R, 256] uint8 (raw FP8 summaries, block-outer layout allowed).
    tokens, groups = query.shape[:2]
    batch = tokens * groups
    scores = torch.empty(
        (batch, triton.cdiv(capacity, 256) * 256), device=query.device, dtype=torch.float32
    )
    active = torch.empty(batch, device=query.device, dtype=torch.bool)
    positions = torch.empty(batch, device=query.device, dtype=torch.int64)
    current = torch.empty_like(positions)
    lengths = torch.empty(batch, device=query.device, dtype=torch.int32)
    topk_lengths = torch.empty_like(lengths)
    # Bound idle CTAs for short contexts; each worker walks its live tiles.
    workers = min(triton.cdiv(capacity, 128), triton.cdiv(2 * num_sms, batch))
    _direct_scores[(workers, batch)](
        query, weights, mean, block_table, slots, seq_lens,
        scores, active, positions, current, lengths, topk_lengths,
        query.stride(0), query.stride(1), weights.stride(0), weights.stride(1),
        block_table.shape[1], block_table.stride(0), slots.stride(0), seq_lens.stride(0),
        mean.shape[0], mean.shape[1], mean.stride(0), capacity, scores.stride(0),
        8, 128, workers, row_groups, query_len,
        num_warps=4, enable_fp_fusion=False,
    )
    return scores, active, positions, current, lengths, topk_lengths


# ===== PyTorch golden reference =====
def _golden(query, weights, mean, block_table, slots, seq_lens, capacity, row_groups,
            query_len):
    tokens, groups = query.shape[:2]
    batch = tokens * groups
    q = query.float().double()
    key = mean.view(torch.float8_e4m3fn).float().double()
    out = torch.zeros(batch, capacity, dtype=torch.float64, device=query.device)
    meta = []
    cols = block_table.shape[1]
    for row in range(batch):
        token, kv_group = row // row_groups, row % row_groups
        request = token // query_len
        is_active = int(slots[token]) >= 0
        seq = int(seq_lens[request]) - (query_len - 1 - token % query_len)
        position = seq - 1 if is_active else 0
        current = position >> 3
        length = current + 1
        meta.append((is_active, position, current, length, current))
        if length <= 0:
            continue
        region = torch.arange(capacity, device=query.device)
        col = region // mean.shape[1]
        table_row = block_table[request, col.clamp(max=cols - 1)].long()
        phys = torch.where(col < cols, table_row, torch.full_like(region, -1))
        valid = (phys >= 0) & (phys < mean.shape[0])
        k = key[phys.clamp(min=0), region % mean.shape[1]]
        k = torch.where(valid[:, None], k, torch.zeros_like(k))
        dot = (k @ q[token, kv_group].T).clamp(min=0)
        out[row] = dot @ weights[token, kv_group].double()
    return out, meta


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _require_sm(major, minor):
    dev_major, dev_minor = torch.cuda.get_device_capability()
    if (dev_major, dev_minor) < (major, minor):
        pytest.skip(f"needs SM{major}{minor}+ (FP8 tl.dot); device is SM{dev_major}{dev_minor}")


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(tokens=1, groups=1, query_len=1, capacity=128, rpb=16,
                          seq_lens=[37], inactive=()), id="single_token"),
        pytest.param(dict(tokens=3, groups=2, query_len=1, capacity=200, rpb=32,
                          seq_lens=[1, 205, 64], inactive=()), id="two_groups_tail_capacity"),
        pytest.param(dict(tokens=4, groups=1, query_len=2, capacity=256, rpb=64,
                          seq_lens=[50, 9], inactive=(0, 1)), id="query_len2_inactive"),
    ],
)
def test_direct_scores(case):
    _require_sm(8, 9)
    dev = "cuda"
    torch.manual_seed(0)
    tokens, groups = case["tokens"], case["groups"]
    capacity, rpb, query_len = case["capacity"], case["rpb"], case["query_len"]
    requests = len(case["seq_lens"])
    query = torch.randn(tokens, groups, 8, 256, device=dev).to(torch.float8_e4m3fn)
    weights = torch.randn(tokens, groups, 8, device=dev)
    pages = 6
    mean = torch.randn(pages, rpb, 256, device=dev).to(torch.float8_e4m3fn)
    mean = mean.view(torch.uint8)
    cols = triton.cdiv(capacity, rpb) + 1
    block_table = torch.randint(0, pages, (requests, cols), device=dev, dtype=torch.int32)
    block_table[:, cols - 1] = -1  # unallocated tail column, never live
    slots = torch.ones(tokens, device=dev, dtype=torch.int32)
    for token in case["inactive"]:
        slots[token] = -1
    seq_lens = torch.tensor(case["seq_lens"], device=dev, dtype=torch.int32)
    scores, active, positions, current, lengths, topk = _launch(
        query, weights, mean, block_table, slots, seq_lens, capacity, num_sms=8,
        row_groups=groups, query_len=query_len,
    )
    torch.cuda.synchronize()
    ref, meta = _golden(query, weights, mean, block_table, slots, seq_lens, capacity,
                        groups, query_len)
    assert scores.shape == (tokens * groups, 256) and scores.dtype == torch.float32
    for row, (is_active, position, cur, length, topk_len) in enumerate(meta):
        assert bool(active[row]) == is_active
        assert int(positions[row]) == position and int(current[row]) == cur
        assert int(lengths[row]) == length and int(topk[row]) == topk_len
        live = min(max(length, 0), capacity)
        assert live > 0
        assert torch.isfinite(scores[row, :live]).all()
        torch.testing.assert_close(scores[row, :live], ref[row, :live].float(),
                                   rtol=1e-4, atol=1e-4)
