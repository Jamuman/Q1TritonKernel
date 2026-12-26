# SPDX-License-Identifier: Apache-2.0
"""_paged_scores_sm90 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/sparse_indexer_scores.py#L195
Local source: upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer_scores.py#L195 (commit 59e27f2)
Semantics: Score Step5's packed FP8 summary pages on Hopper. Each output row (batch, next_n query pair) scores region r with sum over heads of relu(dot(key[r], query[batch, n, head])) * weight[row, head], multiplied by the FP32 scale stored after the key. kv_fused is uint8 [pages, page_size, 1, 260]: 256 FP8 key bytes then one FP32 scale per key; page ids come from block_tables[batch, r // page_size]. Regions at or beyond seq_lens[batch] (or beyond max_seq_len) are written as -inf; the result is FP32 [batch * next_n, max_seq_len].
Generalization: 3 variants: heads 4 with non-power-of-two max_seq_len 40 (tail tile); heads 8 with next_n 2 and page_size 16; heads 16 with mixed seq_lens (0, longer than max_seq_len, exactly max_seq_len). Tiles stay 32 as in upstream.
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Kernel sliced verbatim from local source; launcher mirrors paged_mqa_logits_sm90. Requires the SM90 FP8 path (FP8 tl.dot), so the test skips on compute capability < 9.0. Golden recomputes the scores in float64 from the FP8 keys/queries; finite entries use rtol/atol 1e-4 and the -inf mask is compared exactly.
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
# ----- upstream_repos/vllm/vllm/models/step5/common/ops/sparse_indexer_scores.py#L194-L273 -----
@triton.jit(do_not_specialize=["TABLE_ROW", "REGIONS"])
def _paged_scores_sm90(
    Q,
    KV,
    W,
    Lengths,
    Table,
    Output,
    Q_BATCH: tl.constexpr,
    Q_NEXT: tl.constexpr,
    Q_HEAD: tl.constexpr,
    W_ROW: tl.constexpr,
    W_HEAD: tl.constexpr,
    KV_PAGE: tl.constexpr,
    TABLE_ROW,
    TABLE_COL: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    REGIONS,
    NEXT_N: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    batch = row // NEXT_N
    region = tl.program_id(1) * TILE + tl.arange(0, TILE)
    length = tl.load(Lengths + batch * LENGTH_STRIDE)
    valid = (region < REGIONS) & (region < length)
    physical = tl.load(
        Table + batch * TABLE_ROW + (region // PAGE_SIZE) * TABLE_COL,
        valid,
        other=0,
    ).to(tl.int64)
    d = tl.arange(0, 256)
    h = tl.arange(0, 16)
    key = tl.load(
        KV
        + physical[:, None] * KV_PAGE
        + (region % PAGE_SIZE)[:, None] * 256
        + d[None, :],
        valid[:, None],
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    query = tl.load(
        Q.to(tl.pointer_type(tl.uint8))
        + batch * Q_BATCH
        + (row % NEXT_N) * Q_NEXT
        + h[None, :] * Q_HEAD
        + d[:, None],
        h[None, :] < HEADS,
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    dot = tl.dot(key, query, out_dtype=tl.float32, max_num_imprecise_acc=0)
    dot = tl.maximum(dot, 0.0)
    weights = tl.load(W + row * W_ROW + h * W_HEAD, h < HEADS, other=0)
    # Match the four independent FP32 FMA chains used by the decode indexer.
    sums = tl.full((TILE, 4), 0, tl.float32)
    lane = tl.arange(0, 4)
    for group in tl.static_range(HEADS // 4):
        index = group * 4 + lane
        a = tl.gather(dot, tl.broadcast_to(index[None, :], (TILE, 4)), 1)
        w = tl.gather(weights, index, 0)
        sums = tl.fma(a, w[None, :], sums)
    a = tl.gather(sums, tl.full((TILE, 1), 0, tl.int32), 1).reshape((TILE,))
    b = tl.gather(sums, tl.full((TILE, 1), 1, tl.int32), 1).reshape((TILE,))
    c = tl.gather(sums, tl.full((TILE, 1), 2, tl.int32), 1).reshape((TILE,))
    e = tl.gather(sums, tl.full((TILE, 1), 3, tl.int32), 1).reshape((TILE,))
    scales = tl.load(
        (KV + physical * KV_PAGE + PAGE_SIZE * 256 + (region % PAGE_SIZE) * 4).to(
            tl.pointer_type(tl.float32)
        ),
        valid,
        other=0,
    )
    result = (((a + b) + c) + e) * scales
    tl.store(
        Output + row * REGIONS + region,
        tl.where(valid, result, float("-inf")),
        region < REGIONS,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 paged_mqa_logits_sm90 的启动逻辑）=====
def _launch(q, kv_fused, weights, block_tables, seq_lens, max_seq_len):
    # q: [batch, next_n, heads, 256] FP8; kv_fused: [pages, page_size, 1, 260] uint8
    # (256 FP8 key bytes followed by one FP32 scale); weights: [batch * next_n, heads].
    batch, next_n, heads, dim = q.shape
    assert q.dtype == torch.float8_e4m3fn and dim == 256
    assert heads in (4, 8, 16) and q.stride(-1) == 1
    assert kv_fused.dtype == torch.uint8 and kv_fused.is_contiguous()
    assert kv_fused.shape[2:] == (1, 260)
    assert weights.shape == (batch * next_n, heads)
    output = torch.empty(
        (batch * next_n, max_seq_len), dtype=torch.float32, device=q.device
    )
    if batch and max_seq_len:
        _paged_scores_sm90[(batch * next_n, triton.cdiv(max_seq_len, 32))](
            q,
            kv_fused,
            weights,
            seq_lens,
            block_tables,
            output,
            *q.stride()[:3],
            *weights.stride(),
            kv_fused.stride(0),
            *block_tables.stride(),
            seq_lens.stride(0),
            max_seq_len,
            next_n,
            heads,
            kv_fused.shape[1],
            32,
            num_warps=4,
        )
    return output


def _pack_pages(keys, scales, page_size):
    # keys: [pages * page_size, 256] FP8; scales: [pages * page_size] FP32
    rows = keys.shape[0]
    fused = torch.empty(rows, 260, dtype=torch.uint8, device=keys.device)
    fused[:, :256] = keys.view(torch.uint8)
    fused[:, 256:] = scales.reshape(rows, 1).view(torch.uint8)
    return fused.view(-1, page_size, 1, 260)


# ===== PyTorch golden reference =====
def _golden(q, keys, scales, weights, block_tables, seq_lens, page_size, max_seq_len):
    batch, next_n, heads, _ = q.shape
    qf = q.float().double()
    kf = keys.float().double()
    out = torch.full((batch * next_n, max_seq_len), float("-inf"),
                     dtype=torch.float64, device=q.device)
    for row in range(batch * next_n):
        b, n = row // next_n, row % next_n
        length = int(seq_lens[b])
        region = torch.arange(max_seq_len, device=q.device)
        cols = block_tables.shape[1]
        page = block_tables[b, (region // page_size).clamp(max=cols - 1)].long()
        slot = page * page_size + region % page_size
        dot = (kf[slot] @ qf[b, n].T).clamp(min=0)
        result = (dot @ weights[row].double()) * scales[slot].double()
        valid = region < length
        out[row] = torch.where(valid, result, torch.full_like(result, float("-inf")))
    return out


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _require_sm(major, minor):
    dev_major, dev_minor = torch.cuda.get_device_capability()
    if (dev_major, dev_minor) < (major, minor):
        pytest.skip(f"needs SM{major}{minor}+; device is SM{dev_major}{dev_minor}")


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(heads=4, next_n=1, batch=1, page_size=8, max_seq_len=40,
                          seq_lens=[33]), id="h4_tail_tile"),
        pytest.param(dict(heads=8, next_n=2, batch=2, page_size=16, max_seq_len=64,
                          seq_lens=[64, 7]), id="h8_next2"),
        pytest.param(dict(heads=16, next_n=1, batch=3, page_size=8, max_seq_len=17,
                          seq_lens=[0, 100, 17]), id="h16_mixed_len"),
    ],
)
def test_paged_scores_sm90(case):
    _require_sm(9, 0)
    dev = "cuda"
    torch.manual_seed(0)
    heads, next_n, batch = case["heads"], case["next_n"], case["batch"]
    page_size, max_seq_len = case["page_size"], case["max_seq_len"]
    pages = 5
    q = torch.randn(batch, next_n, heads, 256, device=dev).to(torch.float8_e4m3fn)
    keys = torch.randn(pages * page_size, 256, device=dev).to(torch.float8_e4m3fn)
    scales = torch.empty(pages * page_size, device=dev).uniform_(0.5, 2.0)
    kv_fused = _pack_pages(keys, scales, page_size)
    weights = torch.randn(batch * next_n, heads, device=dev)
    cols = triton.cdiv(max_seq_len, page_size)
    block_tables = torch.randint(0, pages, (batch, cols), device=dev, dtype=torch.int32)
    seq_lens = torch.tensor(case["seq_lens"], device=dev, dtype=torch.int32)
    output = _launch(q, kv_fused, weights, block_tables, seq_lens, max_seq_len)
    torch.cuda.synchronize()
    ref = _golden(q, keys, scales, weights, block_tables, seq_lens, page_size,
                  max_seq_len)
    assert output.shape == (batch * next_n, max_seq_len)
    assert output.dtype == torch.float32
    valid = torch.isfinite(ref)
    # Regions at or beyond the sequence length (or beyond max_seq_len) are -inf.
    assert torch.equal(torch.isneginf(output), ~valid)
    assert torch.isfinite(output[valid]).all()
    torch.testing.assert_close(output[valid], ref[valid].float(), rtol=1e-4, atol=1e-4)
