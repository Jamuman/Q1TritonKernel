# SPDX-License-Identifier: Apache-2.0
"""_score_paged_pool 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/hy_v4_flash/indexpool_scores.py#L71
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/indexpool_scores.py#L71 (commit ce2c39a)
Semantics: 对单个请求的 6 条 dense query 与 paged IndexPool cache 做分块打分：scores[q, g] = sum_h w[q, h] * relu(<q[q, h], key[g]>)。key[g] 是按 pool_key_addresses 分布在 cache 行尾 lane 上的 BF16 向量（group g 对应 token g*RATIO，页号取自 block_table）。仅当 visible[q] // RATIO > BUDGET 时该行为 recall 行，且只有 g < min(visible[q] // RATIO, MAX_GROUPS) 的位置有效；其余位置（非 recall 行、越界 group）写 -inf。query 在 kernel 内转 BF16，tl.dot 以 FP32 累加，输出 FP32 [6, MAX_GROUPS]。
Generalization: 3 个变体：(1) NPU 生产路径 GROUP_MAJOR=True（6x16x128、RATIO=4、BUDGET=511、64-group tile、BF16 query/weights），覆盖 end_group 超过 MAX_GROUPS 的截断、非 2 的幂尾块和 budget 边界行；(2) GROUP_MAJOR=False 查询优先布局，FP32 query/weights（取 BF16 可精确表示的值）、RATIO=2、page=16、ROW_WIDTH=128、MAX_GROUPS=70 尾块、int32 table + int64 visible、end_group == BUDGET 边界；(3) 极小可见规模 + 多 tile：RATIO=8、page=8、MAX_GROUPS=300 但仅 5 个 group 可见，其余 program 走 -inf 写入分支，BF16 query + FP32 weights。所有变体使用乱序（非恒等）block table 和随机 BF16 cache。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: launcher 逐行照搬上游 write_pool_scores（含输入校验、group_major 判定、num_warps=1 / enable_fp_fusion=False / multibuffer=False；multibuffer 是 triton-ascend 的启动参数）。pool_key_addresses 取自 indexpool_cache.py，INDEX_DIM 取自 attention_geometry.py。kernel 未使用其他 Ascend 专有 Triton 特性。假设 query 为小幅度随机值、weights 为正（源码未约束权重符号）。fp32 变体的输入取 BF16 可精确表示的值，以消除 kernel 内 BF16 转换的歧义。输出含语义允许的 -inf，因此用 isnan 检查代替 isfinite；容差为 FP32 默认 rtol=atol=1e-4（差异仅来自 FP32 累加顺序）。3 个变体的 constexpr 不同，首次运行需 3 次 JIT 编译。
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
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/attention_geometry.py#L44-L44 -----
INDEX_DIM = 128


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/indexpool_scores.py#L11-L23 -----
_QUERIES = 6

_GROUP_TILE = 128

_GROUP_MAJOR_TILE = 64

_GROUP_MAJOR_HEADS = 16

_GROUP_MAJOR_INDEX_DIM = 128

_GROUP_MAJOR_RATIO = 4

_GROUP_MAJOR_BUDGET = 511


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/indexpool_cache.py#L17-L37 -----
@triton.jit
def pool_key_addresses(
    block_table,
    group,
    lane,
    live,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    LANES_PER_ROW: tl.constexpr,
):
    token = group * RATIO
    block = tl.load(block_table + token // BLOCK_SIZE, mask=live, other=0).to(tl.int64)
    slot = block * BLOCK_SIZE + token % BLOCK_SIZE
    # Spread each key across the spare lanes of its group's token rows.
    return (
        (slot[:, None] + lane[None, :] // LANES_PER_ROW) * ROW_WIDTH
        + ROW_WIDTH
        - LANES_PER_ROW
        + lane[None, :] % LANES_PER_ROW
    )


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/indexpool_scores.py#L26-L141 -----
@triton.jit
def _score_query_block(
    query,
    head_weight,
    visible,
    scores,
    key,
    group,
    QUERY_START: tl.constexpr,
    QUERY_BLOCK: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    GROUP_MAJOR: tl.constexpr,
):
    qid = QUERY_START + tl.arange(0, QUERY_BLOCK)
    q_head = QUERY_START * HEADS + tl.arange(0, QUERY_BLOCK * HEADS)
    lane = tl.arange(0, WIDTH)
    # IndexPool encodes E4M3 values with power-of-two row scales. The
    # reconstructed query values, like the pooled keys, fit in BF16.
    q = tl.load(query + q_head[:, None] * WIDTH + lane[None, :]).to(tl.bfloat16)
    weight = tl.load(head_weight + q_head)
    if GROUP_MAJOR:
        # Keep the head axis contiguous through the vector epilogue. Only the
        # reduced [group, query] tensor is transposed for query-major stores.
        qk = tl.dot(key, tl.trans(q), out_dtype=tl.float32)
        weighted = tl.maximum(qk, 0.0) * weight[None, :]
        score = tl.trans(tl.sum(weighted.reshape((GROUP_TILE, QUERY_BLOCK, HEADS)), axis=2))
    else:
        qk = tl.dot(q, tl.trans(key), out_dtype=tl.float32)
        weighted = tl.maximum(qk, 0.0) * weight[:, None]
        score = tl.sum(weighted.reshape((QUERY_BLOCK, HEADS, GROUP_TILE)), axis=1)
    end_group = tl.load(visible + qid) // RATIO
    recall = (end_group[:, None] > BUDGET) & (group[None, :] < end_group[:, None])
    tl.store(
        scores + qid[:, None] * MAX_GROUPS + group[None, :],
        tl.where(recall, score, float("-inf")),
        group[None, :] < MAX_GROUPS,
    )


@triton.jit
def _score_paged_pool(
    query,
    head_weight,
    cache,
    block_table,
    visible,
    scores,
    MAX_GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    QUERIES: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    GROUP_MAJOR: tl.constexpr,
):
    start = tl.program_id(0) * GROUP_TILE
    group = start + tl.arange(0, GROUP_TILE)
    qid = tl.arange(0, QUERY_TILE)
    end_group = tl.load(visible + qid, qid < QUERIES, -1) // RATIO
    recall = (end_group > BUDGET) & (qid < QUERIES)
    max_visible = tl.max(tl.where(recall, end_group, 0), axis=0)
    if start < max_visible:
        lane = tl.arange(0, WIDTH)
        live = (group < max_visible) & (group < MAX_GROUPS)
        address = pool_key_addresses(block_table, group, lane, live, ROW_WIDTH, PAGE_SIZE, RATIO, WIDTH // RATIO)
        key = tl.load(cache + address, live[:, None], 0)
        # Both layouts share one key tile across the same 4+2 query split.
        _score_query_block(
            query,
            head_weight,
            visible,
            scores,
            key,
            group,
            0,
            4,
            MAX_GROUPS,
            WIDTH,
            HEADS,
            RATIO,
            BUDGET,
            GROUP_TILE,
            GROUP_MAJOR,
        )
        _score_query_block(
            query,
            head_weight,
            visible,
            scores,
            key,
            group,
            4,
            2,
            MAX_GROUPS,
            WIDTH,
            HEADS,
            RATIO,
            BUDGET,
            GROUP_TILE,
            GROUP_MAJOR,
        )
    else:
        tl.store(
            scores + qid[:, None] * MAX_GROUPS + group[None, :],
            float("-inf"),
            (qid[:, None] < QUERIES) & (group[None, :] < MAX_GROUPS),
        )


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/indexpool_scores.py#L144-L207 -----
def write_pool_scores(query, weights, cache, table, visible, page_size, max_groups, ratio, budget, scores):
    """Write one request's scores into a contiguous FP32 destination."""
    if (
        query.ndim != 3
        or query.shape[0] != _QUERIES
        or query.shape[2] != INDEX_DIM
        or query.shape[1] <= 0
        or query.shape[1] & (query.shape[1] - 1)
        or query.dtype not in (torch.bfloat16, torch.float32)
        or weights.dtype not in (torch.bfloat16, torch.float32)
        or weights.shape != query.shape[:2]
        or visible.shape != (_QUERIES,)
        or visible.dtype not in (torch.int32, torch.int64)
        or scores.shape != (_QUERIES, max_groups)
        or scores.dtype != torch.float32
        or cache.ndim != 2
        or cache.dtype not in (torch.uint8, torch.bfloat16)
        or table.ndim != 1
        or table.dtype not in (torch.int32, torch.int64)
        or max_groups <= 0
        or page_size <= 0
        or ratio <= 0
        or page_size % ratio
        or INDEX_DIM % ratio
        or any(not tensor.is_contiguous() for tensor in (query, weights, cache, table, visible, scores))
        or any(tensor.device != query.device for tensor in (weights, cache, table, visible, scores))
    ):
        raise ValueError("IndexPool scoring requires six dense queries and matching contiguous input/output layouts")
    cache = cache.view(torch.bfloat16)
    # Specialize the measured six-query/16-head path. Other shapes retain the
    # original query-major layout and 128-group tile. The smaller group-major
    # tile limits live key/accumulator storage without padding extra queries.
    group_major = (
        query.device.type == "npu"
        and query.shape == (_QUERIES, _GROUP_MAJOR_HEADS, INDEX_DIM)
        and weights.shape == (_QUERIES, _GROUP_MAJOR_HEADS)
        and visible.shape == (_QUERIES,)
        and INDEX_DIM == _GROUP_MAJOR_INDEX_DIM
        and ratio == _GROUP_MAJOR_RATIO
        and budget == _GROUP_MAJOR_BUDGET
    )
    group_tile = _GROUP_MAJOR_TILE if group_major else _GROUP_TILE
    _score_paged_pool[(triton.cdiv(max_groups, group_tile),)](
        query,
        weights,
        cache,
        table,
        visible,
        scores,
        max_groups,
        INDEX_DIM,
        query.shape[1],
        cache.shape[-1],
        page_size,
        ratio,
        budget,
        group_tile,
        _QUERIES,
        triton.next_power_of_2(_QUERIES),
        group_major,
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _build_inputs(spec, seed):
    """按 write_pool_scores 的契约构造最小合法输入（CPU 生成，返回 BF16 视角的 cache）。"""
    page_size = spec["page_size"]
    pages = (max(spec["visible"]) + page_size - 1) // page_size + 3
    gen = torch.Generator().manual_seed(seed)
    # 先落到 BF16 再转成目标 dtype：fp32 变体的取值可被 BF16 精确表示，
    # 与 kernel 内 .to(tl.bfloat16) 的转换结果一致。
    query = (torch.randn(_QUERIES, spec["heads"], INDEX_DIM, generator=gen) * 0.5).to(torch.bfloat16)
    weights = (torch.rand(_QUERIES, spec["heads"], generator=gen) * 0.75 + 0.25).to(torch.bfloat16)
    cache = (torch.randn(pages * page_size, spec["row_width"], generator=gen) * 0.5).to(torch.bfloat16)
    table = torch.randperm(pages, generator=gen).to(spec["table_dtype"])
    visible = torch.tensor(spec["visible"], dtype=spec["visible_dtype"])
    return query.to(spec["qdtype"]), weights.to(spec["wdtype"]), cache, table, visible


def _golden(query, weights, cache, table, visible, spec):
    """纯 torch 复算：recall 行（visible // RATIO > BUDGET）在 g < min(end_group, MAX_GROUPS)
    上为 sum_h w[q, h] * relu(<q[q, h], key[g]>)，其余为 -inf。key 按 pool_key_addresses 的
    行分布取出：每个 key 占 RATIO 行、每行 WIDTH // RATIO 个 lane，位于 cache 行尾。"""
    ratio, page_size = spec["ratio"], spec["page_size"]
    max_groups, budget = spec["max_groups"], spec["budget"]
    queries, heads, width = query.shape
    lanes_per_row = width // ratio
    scores = torch.full((queries, max_groups), float("-inf"), dtype=torch.float32)
    lane = torch.arange(width)
    for q in range(queries):
        end = min(int(visible[q]) // ratio, max_groups)
        if end <= budget:
            continue
        token = torch.arange(end) * ratio
        slot = table[token // page_size].long() * page_size + token % page_size
        row = slot[:, None] + lane[None, :] // lanes_per_row
        column = cache.shape[1] - lanes_per_row + lane[None, :] % lanes_per_row
        key = cache[row, column].float()
        qk = (query[q].to(torch.bfloat16).float() @ key.T).clamp_min(0)
        scores[q, :end] = (qk * weights[q].float()[:, None]).sum(0)
    return scores


# ===== launcher / PyTorch golden / 泛化性测试 =====
_CASES = {
    # NPU 生产路径（GROUP_MAJOR=True）：end_group 超过 MAX_GROUPS 的截断、非 2 的幂尾块、
    # budget 边界行（end_group == BUDGET 及更小均为 -inf）。
    "npu_group_major_bf16_clip_tail": dict(
        heads=16, ratio=4, budget=511, page_size=64, row_width=64, max_groups=600,
        visible=[2604, 2300, 2044, 1800, 2301, 3], qdtype=torch.bfloat16,
        wdtype=torch.bfloat16, table_dtype=torch.int64, visible_dtype=torch.int32,
    ),
    # 查询优先布局（GROUP_MAJOR=False）：FP32 输入、RATIO=2、单 tile 内的尾块。
    "query_major_fp32_ratio2_tail": dict(
        heads=8, ratio=2, budget=100, page_size=16, row_width=128, max_groups=70,
        visible=[251, 230, 200, 13, 1, 0], qdtype=torch.float32, wdtype=torch.float32,
        table_dtype=torch.int32, visible_dtype=torch.int64,
    ),
    # 极小可见规模 + 多 tile：仅 5 个 group 可见，其余 program 走 -inf 写入分支。
    "query_major_bf16_ratio8_tiny": dict(
        heads=32, ratio=8, budget=2, page_size=8, row_width=32, max_groups=300,
        visible=[40, 24, 7, 0, 8, 9], qdtype=torch.bfloat16, wdtype=torch.float32,
        table_dtype=torch.int32, visible_dtype=torch.int32,
    ),
}


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", list(_CASES))
def test_score_paged_pool(case):
    spec = _CASES[case]
    query, weights, cache, table, visible = _build_inputs(spec, seed=20261225)
    expected = _golden(query, weights, cache, table, visible, spec)
    query, weights, table, visible = (t.to(DEVICE) for t in (query, weights, table, visible))
    cache = cache.view(torch.uint8).to(DEVICE)
    # 预填 NaN：kernel 必须写入 scores 的每个位置。
    scores = torch.full((_QUERIES, spec["max_groups"]), float("nan"), dtype=torch.float32, device=DEVICE)
    write_pool_scores(
        query,
        weights,
        cache,
        table,
        visible,
        spec["page_size"],
        spec["max_groups"],
        spec["ratio"],
        spec["budget"],
        scores,
    )
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()
    actual = scores.cpu()
    assert actual.shape == expected.shape and actual.dtype == torch.float32
    # 语义允许 -inf（非 recall 行 / 越界 group），因此只排除未写入的 NaN 位置。
    assert not torch.isnan(actual).any()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
