# SPDX-License-Identifier: Apache-2.0
"""_qsa_mqa_paged_prefill_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L112
Local source: upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L117 (commit 59e27f2)
Semantics: Prefill 侧 paged MQA 打分：q[num_tokens, heads, head_dim]、压缩 key cache k_cache[blocks, page_size, 1, head_dim]、page_table[num_requests, page_table_width]、query_start_loc[num_requests+1]（qsl[0] 为共享 backing tensor 的基址，可为非 0）、visible_blocks[num_tokens]；只对绝对行 [query_offset, query_offset+num_queries) 打分，行 a 属于最后一个 qsl[r] <= a + qsl[0] 的 request，输出 fp32 logits[a - query_offset, column] = sum_h relu(dot(K[column], q[a, h]))（column < min(visible[a], page_table_width*page_size)），其余位置不写。
Generalization: 3 个变体：bf16 极小规模、含空 request（qsl 相邻两项相等）、单 k-tile 且列数非 BLOCK_N 整数倍；fp16 的 query_offset=4 分块（窗口跨 2 个 request 且不含首尾行）、非 2 的幂 page_size=5、列数 65 的尾 tile；bf16 的 qsl 基址为 5、空 request、q/logits 非连续 stride、heads=4/dim=16。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 启动参数取上游非 SM100 的安全默认 TILE_R=32, STAGES=2, num_warps=8, BLOCK_N=64, K_TILES=16（SM100 的 TILE_R=64 调优配置未覆盖）；golden 在 CPU 上以 float64 计算；仅覆盖 bf16/fp16，fp8 cache 未覆盖；分配锚点 L112 位于上一个 kernel 内部，克隆 commit 上本 kernel 装饰器实际起始于 L117。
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
# ----- upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L117-L232 -----
@triton.jit(
    do_not_specialize=["num_rows", "query_offset"],
    do_not_specialize_on_alignment=[
        "page_table_ptr",
        "query_start_loc_ptr",
        "visible_blocks_ptr",
    ],
)
def _qsa_mqa_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    query_offset,
    page_table_width,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    num_columns = page_table_width * PAGE_SIZE
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.load(
        visible_blocks_ptr + absolute_rows,
        mask=valid_rows,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None],
        mask=(heads[None, :] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[None, :] < request_end)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        # With an fp8 cache, SM90 lowers this dot to reduced-precision wgmma
        # accumulation; SM100 tcgen05 accumulates in fp32. The SM90 error
        # (~1e-4 relative) is far below the e4m3 quantization noise floor.
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        store_mask = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns)
        )
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=store_mask,
        )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 _prefill_logits 的启动逻辑：非 SM100 的安全默认配置）=====
def _launch_prefill(q, k_cache, page_table, query_start_loc, visible_blocks, logits,
                    query_offset, max_query_len):
    num_queries = logits.shape[0]
    logits_width = logits.shape[1]
    TILE_R, STAGES, num_warps = 32, 2, 8
    BLOCK_N = 64
    K_TILES = 16
    grid = (
        page_table.shape[0],
        triton.cdiv(min(num_queries, max_query_len), TILE_R),
        triton.cdiv(logits_width, BLOCK_N * K_TILES),
    )
    _qsa_mqa_paged_prefill_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        num_queries,
        query_offset,
        page_table.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        TILE_R=TILE_R,
        BLOCK_N=BLOCK_N,
        K_TILES=K_TILES,
        STAGES=STAGES,
        num_warps=num_warps,
    )


def _golden_prefill(q, k_cache, page_table, query_start_loc, visible_blocks,
                    query_offset, num_queries):
    """logits[a - query_offset, c] = sum_h relu(dot(K[page(req(a), c)], q[a, h])) for c < visible[a]."""
    page_size, width = k_cache.shape[1], page_table.shape[1]
    num_columns = page_size * width
    keys = k_cache[:, :, 0, :].double()
    starts = query_start_loc.to(torch.int64)
    out = torch.zeros(num_queries, num_columns, dtype=torch.float64)
    token_offsets = torch.arange(num_columns) % page_size
    for j in range(num_queries):
        absolute = query_offset + j
        limit = min(int(visible_blocks[absolute]), num_columns)
        if limit == 0:
            continue
        # 最后一个 qsl[r] <= a + qsl[0] 的 request（qsl[0] 为共享 backing tensor 的基址）
        base = int(starts[0])
        request = int(torch.searchsorted(starts[:-1], absolute + base, right=True)) - 1
        pages = page_table[request].repeat_interleave(page_size)[:limit]
        scores = torch.relu(keys[pages, token_offsets[:limit]] @ q[absolute].double().T)
        out[j, :limit] = scores.sum(dim=1)
    return out


# ===== launcher / PyTorch golden / 泛化性测试 =====
_SENTINEL = -12345.0


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=23)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(seed=11, dtype=torch.bfloat16, heads=4, dim=24, page=4, width=3,
                 qsl=[0, 1, 1, 5], offset=0, num_queries=5, logit_width=12,
                 visible=[0, 2, 1, 5, 12], strided=False),
            id="bf16_empty_request_single_tile",
        ),
        pytest.param(
            dict(seed=12, dtype=torch.float16, heads=8, dim=32, page=5, width=13,
                 qsl=[0, 3, 7, 12], offset=4, num_queries=6, logit_width=65,
                 visible=[1, 3, 65, 2, 5, 60, 61, 7, 9, 11, 65, 4], strided=False),
            id="fp16_chunked_offset_nonpow2_page",
        ),
        pytest.param(
            dict(seed=13, dtype=torch.bfloat16, heads=4, dim=16, page=3, width=21,
                 qsl=[5, 6, 6, 9, 13], offset=0, num_queries=8, logit_width=63,
                 visible=[63, 0, 1, 30, 63, 7, 40, 2], strided=True),
            id="bf16_nonzero_base_strided_inputs",
        ),
    ],
)
def test_qsa_mqa_paged_prefill_kernel(case):
    gen = torch.Generator().manual_seed(case["seed"])
    starts = torch.tensor(case["qsl"], dtype=torch.int32)
    rows = int(starts[-1] - starts[0])
    page, width = case["page"], case["width"]
    columns = page * width
    num_queries, offset = case["num_queries"], case["offset"]
    heads, dim = case["heads"], case["dim"]
    max_query_len = max(1, int((starts[1:] - starts[:-1]).max()))
    assert 0 <= offset <= offset + num_queries <= rows
    assert case["logit_width"] <= columns
    if case["strided"]:
        q = torch.randn(heads, rows, dim, generator=gen).permute(1, 0, 2)
    else:
        q = torch.randn(rows, heads, dim, generator=gen)
    q = q.to(case["dtype"])
    k_cache = torch.randn(2 * width + 3, page, 1, dim, generator=gen).to(case["dtype"])
    table = torch.randint(0, k_cache.shape[0], (starts.numel() - 1, width),
                           dtype=torch.int32, generator=gen)
    visible = torch.tensor(case["visible"], dtype=torch.int32)
    # 契约：visible <= logits_width <= page_table_width * page_size
    assert visible.numel() == rows and int(visible.max()) <= case["logit_width"]
    pad = 3 if case["strided"] else 0
    logits = torch.full((num_queries, case["logit_width"] + pad), _SENTINEL)
    q, k_cache, table, starts, visible, logits = (
        t.to(DEVICE) for t in (q, k_cache, table, starts, visible, logits))
    logits_view = logits[:, :case["logit_width"]]
    _launch_prefill(q, k_cache, table, starts, visible, logits_view, offset, max_query_len)
    torch.cuda.synchronize()

    assert logits_view.shape == (num_queries, case["logit_width"])
    assert logits_view.dtype == torch.float32
    actual = logits_view.to(torch.float64).cpu()
    expected = _golden_prefill(q.cpu(), k_cache.cpu(), table.cpu(), starts.cpu(),
                               visible.cpu(), offset, num_queries)
    absolute = offset + torch.arange(num_queries)
    written = torch.arange(columns)[None, :] < visible.cpu()[absolute, None].to(torch.int64)
    assert torch.isfinite(actual[written]).all()
    # bf16/fp16 输入、fp32 累加，仅累加顺序不同：1e-3 已是保守容差
    torch.testing.assert_close(actual[written], expected[written], rtol=1e-3, atol=1e-3)
    # 未写入位置（c >= visible[row]）必须保持哨兵值
    assert torch.all(actual[~written] == _SENTINEL)
    assert torch.all(logits.cpu()[:, case["logit_width"]:] == _SENTINEL)
