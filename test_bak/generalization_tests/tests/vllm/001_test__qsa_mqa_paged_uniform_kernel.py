# SPDX-License-Identifier: Apache-2.0
"""_qsa_mqa_paged_uniform_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L20
Local source: upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L20 (commit 59e27f2)
Semantics: Decode 侧 paged MQA 打分：q[num_requests*DECODE_QUERY_LEN, heads, head_dim]、压缩 key cache k_cache[blocks, page_size, 1, head_dim]、page_table[num_requests, page_table_width]、visible_blocks[num_rows]；对每个 (request, query row, head) 计算 relu(dot(K[column], q)) 并对 head 求和，写入 fp32 logits[row, column]（column < min(visible[row], page_table_width*page_size)），其余位置不写。
Generalization: 3 个变体：bf16 极小规模单 tile 含尾块；fp16 的 DECODE_QUERY_LEN=2、非 2 的幂 head_dim=48/num_heads=8、非 2 的幂 page_size=6、同 request 内各 row visible 不同（含 0）且列数非 BLOCK_N 整数倍；bf16 的 DECODE_QUERY_LEN=4、num_heads=4、TILES_PER_PROG=2 多 tile、整个 request visible 全 0 提前返回、q/logits 非连续 stride。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: launch_pdl=False、num_warps=2、STAGES=2、BLOCK_N=_DECODE_BLOCK_N(64) 与上游 qsa_select_paged_decode 一致；tl.dot 的 N=next_pow2(DECODE_QUERY_LEN)*next_pow2(num_heads) 在所有变体中保持 >=16；golden 在 CPU 上以 float64 计算；仅覆盖 bf16/fp16（上游声明支持的 dtype），fp8 cache 需 SM89+ 未覆盖；分配锚点 L20 即 kernel 装饰器行。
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
# ----- upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L17-L17 -----
_DECODE_BLOCK_N = 64


# ----- upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L20-L114 -----
@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(
        visible_blocks_ptr + rows,
        mask=valid_query_offsets,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query = tl.load(
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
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
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(
            scores,
            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),
        )
        score = tl.sum(scores, axis=2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_query_offsets[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 qsa_select_paged_decode 的启动逻辑；launch_pdl=False）=====
def _launch_decode(q, k_cache, page_table, visible_blocks, logits, decode_query_len,
                   tiles_per_program):
    num_requests = page_table.shape[0]
    columns = page_table.shape[1] * k_cache.shape[1]
    grid = (
        num_requests,
        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
    )
    _qsa_mqa_paged_uniform_kernel[grid](
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        DECODE_QUERY_LEN=decode_query_len,
        BLOCK_N=_DECODE_BLOCK_N,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        launch_pdl=False,
        num_warps=2,
    )


def _golden_decode(q, k_cache, page_table, visible_blocks, decode_query_len):
    """logits[row, c] = sum_h relu(dot(K[page(req, c)], q[row, h])) for c < visible[row]."""
    rows = q.shape[0]
    page_size, width = k_cache.shape[1], page_table.shape[1]
    num_columns = page_size * width
    keys = k_cache[:, :, 0, :].double()
    out = torch.zeros(rows, num_columns, dtype=torch.float64)
    token_offsets = torch.arange(num_columns) % page_size
    for row in range(rows):
        limit = min(int(visible_blocks[row]), num_columns)
        if limit == 0:
            continue
        request = row // decode_query_len
        pages = page_table[request].repeat_interleave(page_size)[:limit]
        scores = torch.relu(keys[pages, token_offsets[:limit]] @ q[row].double().T)
        out[row, :limit] = scores.sum(dim=1)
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
            dict(seed=1, dtype=torch.bfloat16, reqs=1, dql=1, heads=16, dim=32, page=4,
                 width=3, tiles=1, visible=[7], strided=False),
            id="bf16_single_tile_tail",
        ),
        pytest.param(
            dict(seed=2, dtype=torch.float16, reqs=3, dql=2, heads=8, dim=48, page=6,
                 width=20, tiles=1, visible=[3, 65, 0, 64, 120, 61], strided=False),
            id="fp16_dql2_nonpow2_ragged_visible",
        ),
        pytest.param(
            dict(seed=3, dtype=torch.bfloat16, reqs=2, dql=4, heads=4, dim=16, page=2,
                 width=97, tiles=2, visible=[194, 0, 64, 193, 0, 0, 0, 0], strided=True),
            id="bf16_dql4_strided_two_tiles_per_program",
        ),
    ],
)
def test_qsa_mqa_paged_uniform_kernel(case):
    gen = torch.Generator().manual_seed(case["seed"])
    rows, page, width = case["reqs"] * case["dql"], case["page"], case["width"]
    columns, dim, heads = page * width, case["dim"], case["heads"]
    # head_dim 必须连续；row/head stride 取非标准布局以覆盖 strided 输入
    q = torch.randn(heads, rows, dim, generator=gen).permute(1, 0, 2).to(case["dtype"])
    blocks = 2 * width + 3
    k_cache = torch.randn(blocks, page, 1, dim, generator=gen).to(case["dtype"])
    table = torch.randint(0, blocks, (case["reqs"], width), dtype=torch.int32,
                           generator=gen)
    visible = torch.tensor(case["visible"], dtype=torch.int32)
    assert visible.numel() == rows and int(visible.max()) <= columns
    pad = 5 if case["strided"] else 0
    logits = torch.full((rows, columns + pad), _SENTINEL)
    q, k_cache, table, visible, logits = (
        t.to(DEVICE) for t in (q, k_cache, table, visible, logits))
    logits_view = logits[:, :columns]
    _launch_decode(q, k_cache, table, visible, logits_view, case["dql"], case["tiles"])
    torch.cuda.synchronize()

    assert logits_view.shape == (rows, columns)
    assert logits_view.dtype == torch.float32
    actual = logits_view.to(torch.float64).cpu()
    expected = _golden_decode(q.cpu(), k_cache.cpu(), table.cpu(), visible.cpu(),
                              case["dql"])
    written = torch.arange(columns)[None, :] < visible.cpu()[:, None].to(torch.int64)
    assert torch.isfinite(actual[written]).all()
    # bf16/fp16 输入、fp32 累加，仅累加顺序不同：1e-3 已是保守容差
    torch.testing.assert_close(actual[written], expected[written], rtol=1e-3, atol=1e-3)
    # 未写入位置（c >= visible[row]）必须保持哨兵值
    assert torch.all(actual[~written] == _SENTINEL)
    assert torch.all(logits.cpu()[:, columns:] == _SENTINEL)
