# SPDX-License-Identifier: Apache-2.0
"""_expand_paged_indexer_groups 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/hy_v4_flash/select_indexpool.py#L371
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/select_indexpool.py#L371 (commit ce2c39a)
上游参考: test_npu/upstream/vllm_ascend__test_hy4_select_indexpool.py
  （hy4 select_indexpool 上游测试移植；该文件只通过 select_pages / native_indexpool_select 等
  wrapper 端到端验证整条多 kernel 链路，无法拆分出单独调用 _expand_paged_indexer_groups 的用例，
  故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试 test_npu/092_test__expand_paged_indexer_groups.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: ordered[b,q,:]=该 query 升序选中的 group id（不足 BUDGET 个用 SENTINEL=max_groups 填充，均小于 cutoff=position>>log2(RATIO)）；visible[b,q]=该 query 可见的最后一个 token 位置（int32，-1 为 padding 行）。输出 int64 [batch,queries,(BUDGET+1)*RATIO]：cutoff<=BUDGET 时为 dense（lane<=position 取 lane，否则 -1）；cutoff>BUDGET 时为 sparse：第 j<BUDGET 个槽存放 group ordered[j] 的 RATIO 个 token（ordered[j]==SENTINEL 则为 -1），最后一个槽存放尾部组 cutoff*RATIO..position（超出 position 为 -1）。
Generalization: 4 个变体：生产配置 ratio=4/budget=511（BLOCK=2048）；小规模 ratio=4/budget=5 覆盖 dense、cutoff==BUDGET、cutoff==BUDGET+1、position%RATIO==0 边界；ratio=2/budget=7 且 visible 为转置非连续视图（stride 路径）；ratio=8/budget=1 极小槽位。各行覆盖全部槽位选中、无选中、半数选中（SENTINEL 填充）以及 -1 padding 行。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: kernel 为通用 Triton 写法，未使用 Ascend 专有特性；launcher 照搬上游 paged_indexer_candidates 的启动参数与 num_warps=4，仅把固定的 BUDGET/RATIO 参数化为 constexpr 变体（ratio 取 2 的幂，与 LOG2_RATIO=RATIO.bit_length()-1 一致）。上游 paged_indexer_candidates 固定使用 BUDGET=511/RATIO=4，其余 ratio/budget 组合依据 kernel 的 constexpr 契约及同文件 select_pages 的 ratio/budget 参数与非融合 torch 路径构造。ordered 由测试按契约直接构造（升序 group id + SENTINEL 填充），不经过上游 _mask_paged_indexer_groups。分配中的 #L371 仅为锚点，实际切片为 select_indexpool.py L418-L446；常量 RATIO/BUDGET 切自 attention_geometry.py L50/L53。输出为索引，精确比较（rtol=atol=0）。本机无 NPU，未实跑。
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_expand_paged_indexer_groups_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同参数、同数量、同顺序）；输入按精度用例
  的构造方式（sentinel=4096、seed=2027、同 dtype/数值范围，strided 用例保持非连续视图）
  构造后直接放到目标设备上，fn_triton 只调用 _launch_expand launcher（不含 golden/断言），
  统一交给 test_common.profiling_test(fn_triton, device_type, torch.device(DEVICE)) 采集，
  device_type 为目标设备类型字符串（npu）；_profiling_test 不可用或无设备时 skip。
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


# ---------------------------------------------------------------------------
# 性能用例：复用 Q1TritonKernel/test_common.py 的 profiling_test（Q4 格式）
#   NPU  -> torch_npu.profiler，产出 ./result_dir/.../kernel_details.csv
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# 必须与精度用例的 parametrize 完全一致：同 shape/参数、同数量、同顺序
_CASES = [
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
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（sentinel=4096、seed=2027、同 dtype/数值范围）构造后放到目标设备上。"""
    ratio, budget, sentinel = case["ratio"], case["budget"], 4096
    positions = torch.tensor(case["positions"], dtype=torch.int32)
    ordered = _make_ordered(positions, ratio, budget, sentinel, torch.Generator().manual_seed(2027))
    visible = positions.to(device)
    if case.get("strided"):
        visible = positions.t().contiguous().to(device).t()
    return ordered.to(device), visible, sentinel, ratio, budget


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_expand_paged_indexer_groups_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_expand。"""
    device = torch.device(DEVICE)
    device_type = device.type
    ordered, visible, sentinel, ratio, budget = _make_perf_inputs(case, device)

    def fn_triton():
        _launch_expand(ordered, visible, sentinel, ratio, budget)

    fn_triton()  # 预热一次（触发编译缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
