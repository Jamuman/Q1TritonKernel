# SPDX-License-Identifier: Apache-2.0
"""_expand_paged_indexer_groups 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/hy_v4_flash/select_indexpool.py#L371
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/select_indexpool.py#L371 (commit ce2c39a)
Semantics: ordered[b,q,:]=该 query 升序选中的 group id（不足 BUDGET 个用 SENTINEL=max_groups 填充，均小于 cutoff=position>>log2(RATIO)）；visible[b,q]=该 query 可见的最后一个 token 位置（int32，-1 为 padding 行）。输出 int64 [batch,queries,(BUDGET+1)*RATIO]：cutoff<=BUDGET 时为 dense（lane<=position 取 lane，否则 -1）；cutoff>BUDGET 时为 sparse：第 j<BUDGET 个槽存放 group ordered[j] 的 RATIO 个 token（ordered[j]==SENTINEL 则为 -1），最后一个槽存放尾部组 cutoff*RATIO..position（超出 position 为 -1）。
Generalization: 4 个变体：生产配置 ratio=4/budget=511（BLOCK=2048）；小规模 ratio=4/budget=5 覆盖 dense、cutoff==BUDGET、cutoff==BUDGET+1、position%RATIO==0 边界；ratio=2/budget=7 且 visible 为转置非连续视图（stride 路径）；ratio=8/budget=1 极小槽位。各行覆盖全部槽位选中、无选中、半数选中（SENTINEL 填充）以及 -1 padding 行。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: kernel 为通用 Triton 写法，未使用 Ascend 专有特性；launcher 照搬上游 paged_indexer_candidates 的启动参数与 num_warps=4，仅把固定的 BUDGET/RATIO 参数化为 constexpr 变体（ratio 取 2 的幂，与 LOG2_RATIO=RATIO.bit_length()-1 一致）。上游 paged_indexer_candidates 固定使用 BUDGET=511/RATIO=4，其余 ratio/budget 组合依据 kernel 的 constexpr 契约及同文件 select_pages 的 ratio/budget 参数与非融合 torch 路径构造。ordered 由测试按契约直接构造（升序 group id + SENTINEL 填充），不经过上游 _mask_paged_indexer_groups。分配中的 #L371 仅为锚点，实际切片为 select_indexpool.py L418-L446；常量 RATIO/BUDGET 切自 attention_geometry.py L50/L53。输出为索引，精确比较（rtol=atol=0）。本机无 NPU，未实跑。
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
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/attention_geometry.py#L50-L50 -----
RATIO = 4


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/attention_geometry.py#L53-L53 -----
BUDGET = 511


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/select_indexpool.py#L418-L446 -----
@triton.jit
def _expand_paged_indexer_groups(
    ordered,
    visible,
    output,
    QUERIES: tl.constexpr,
    VISIBLE_ROW_STRIDE: tl.constexpr,
    VISIBLE_COLUMN_STRIDE: tl.constexpr,
    BUDGET: tl.constexpr,
    RATIO: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    SENTINEL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    position = tl.load(visible + row // QUERIES * VISIBLE_ROW_STRIDE + row % QUERIES * VISIBLE_COLUMN_STRIDE)
    cutoff = position >> LOG2_RATIO
    group_lane = lane // RATIO
    group = tl.load(ordered + row * BUDGET + group_lane, group_lane < BUDGET, other=SENTINEL)
    history = (group * RATIO).to(tl.int64) + lane % RATIO
    history = tl.where(group == SENTINEL, -1, history)
    tail = (cutoff * RATIO).to(tl.int64) + lane % RATIO
    tail = tl.where(tail > position, -1, tail)
    sparse = tl.where(group_lane < BUDGET, history, tail)
    dense = tl.where(lane > position, -1, lane.to(tl.int64))
    value = tl.where(cutoff > BUDGET, sparse, dense)
    tl.store(output + row * WIDTH + lane, value, lane < WIDTH)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 paged_indexer_candidates 中对 _expand_paged_indexer_groups 的启动）=====
def _launch_expand(ordered, visible, max_groups, ratio, budget):
    batch, queries = visible.shape
    width = (budget + 1) * ratio
    output = torch.empty((batch, queries, width), dtype=torch.int64, device=visible.device)
    _expand_paged_indexer_groups[(batch * queries,)](
        ordered,
        visible,
        output,
        queries,
        *visible.stride(),
        budget,
        ratio,
        ratio.bit_length() - 1,
        max_groups,
        width,
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return output


# ===== PyTorch golden（按槽位契约复算，CPU 上计算）=====
def _golden(ordered, visible, ratio, budget, sentinel):
    batch, queries = visible.shape
    width = (budget + 1) * ratio
    pos = visible.to(torch.int64).reshape(batch * queries)
    sel = ordered.to(torch.int64).reshape(batch * queries, budget)
    cutoff = torch.div(pos, ratio, rounding_mode="floor")
    offsets = torch.arange(ratio)
    # slot j < budget: the RATIO tokens of group sel[:, j] (-1 when sel == sentinel)
    history = sel[:, :, None] * ratio + offsets
    history = history.masked_fill(sel[:, :, None] == sentinel, -1)
    # last slot: tail group cutoff * ratio .. position
    tail = cutoff[:, None] * ratio + offsets
    tail = tail.masked_fill(tail > pos[:, None], -1)
    sparse = torch.cat((history.flatten(1), tail), dim=1)
    lanes = torch.arange(width)
    dense = lanes.expand(pos.numel(), width).masked_fill(lanes[None, :] > pos[:, None], -1)
    out = torch.where((cutoff > budget)[:, None], sparse, dense)
    return out.reshape(batch, queries, width)


def _make_ordered(positions, ratio, budget, sentinel, generator):
    """Ascending group ids (< cutoff) per row, sentinel padded; rows cycle full / none / half slots."""
    rows = positions.reshape(-1)
    ordered = torch.full((rows.numel(), budget), sentinel, dtype=torch.int32)
    for r in range(rows.numel()):
        cutoff = int(rows[r]) >> (ratio.bit_length() - 1)
        slots = min(max(cutoff, 0), budget)
        mode = r % 3
        count = slots if mode == 0 else (slots // 2 if mode == 2 else 0)
        if count:
            ordered[r, :count] = torch.randperm(cutoff, generator=generator)[:count].sort().values
    return ordered.reshape(*positions.shape, budget)


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(ratio=RATIO, budget=BUDGET, positions=[[10, 3000], [5000, 2047], [-1, 6000]]),
            id="prod_ratio4_budget511",
        ),
        pytest.param(
            dict(ratio=4, budget=5, positions=[[-1, 5, 23, 24, 27, 60]]),
            id="small_ratio4_budget5_dense_sparse_edge",
        ),
        pytest.param(
            dict(ratio=2, budget=7, positions=[[-1, 7], [15, 16], [17, 40]], strided=True),
            id="ratio2_budget7_strided_visible",
        ),
        pytest.param(
            dict(ratio=8, budget=1, positions=[[15, 16], [31, 100]]),
            id="ratio8_budget1_min_slots",
        ),
    ],
)
def test_expand_paged_indexer_groups(case):
    ratio, budget, sentinel = case["ratio"], case["budget"], 4096
    positions = torch.tensor(case["positions"], dtype=torch.int32)
    ordered = _make_ordered(positions, ratio, budget, sentinel, torch.Generator().manual_seed(2027))
    expected = _golden(ordered, positions, ratio, budget, sentinel)
    visible = positions.to(DEVICE)
    if case.get("strided"):
        visible = positions.t().contiguous().to(DEVICE).t()
    actual = _launch_expand(ordered.to(DEVICE), visible, sentinel, ratio, budget)
    torch.npu.synchronize()
    actual = actual.cpu()
    assert actual.shape == expected.shape and actual.dtype == torch.int64
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # every valid token index lies within the visible range of its query row
    pos = positions.to(torch.int64)[..., None]
    assert ((actual == -1) | ((actual >= 0) & (actual <= pos))).all()
