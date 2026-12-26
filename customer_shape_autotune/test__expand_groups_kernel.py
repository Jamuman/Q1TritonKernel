# SPDX-License-Identifier: Apache-2.0
"""_expand_groups_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L427
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L427 (commit 59e27f2)
上游参考: test_bak/upstream_cuda/vllm__test_hy_v4_flash_kernels.py
  （归档的 vllm 链接测试；上游测试为 CUDA 专用，归档在 test_bak/upstream_cuda/：
  上游 select_expand_groups 通过整条 kernel 链（SparseIndexerTopk + expand）测试且从 vllm
  导入，无法拆成单 kernel 用例；按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/vllm/019_test__expand_groups_kernel.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: 每行取 COUNT 个候选 group 索引(-1 表示无)，升序排序后保留 0<=group<position//RATIO 的项，展开为连续 token 索引 group*RATIO+member 顺序写入，再追加当前未满组(<=position)的尾部 token，其余位置填 -1；logical 为负或 active 为假的行全填 -1。输出 [rows, budget*RATIO+RATIO] int32。
Generalization: RATIO=2/3/4/8、COUNT=2/3/4/8(含非 2 的幂与行距 32 字节的 Indices 布局)、OUT_WIDTH 尾部、含 -1/越界候选、padded 与 inactive 行、position 恰在组边界。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 select_expand_groups 依赖 vLLM 内部 SparseIndexerTopk 产生候选索引；此处按同样的 [rows, count] int32 布局(32 字节行距)直接构造候选索引，仅提取 _expand_groups_kernel 的启动逻辑。索引输出精确比较。
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_expand_groups_kernel_performance，参数化与精度用例完全一致（同一 _CASES 列表：
  同参数、同数量、同顺序）；输入按精度用例的构造方式（同 seed/dtype/数值范围）
  直接建在目标设备上，fn_triton 只调用 _launch launcher（不含 golden/断言），
  热身一次后统一交给 test_common.profiling_test(fn_triton, "cuda", torch.device(DEVICE))
  采集；_profiling_test 不可用或 CUDA 不可用时 skip。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
import random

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
# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L426-L466 -----
@triton.jit(do_not_specialize=["COUNT"])
def _expand_groups_kernel(
    Indices,
    Logical,
    Active,
    Out,
    COUNT,
    INDEX_ROW,
    COUNT_P2: tl.constexpr,
    RATIO: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    OUT_P2: tl.constexpr,
    OUT_ROW,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, COUNT_P2)
    selected = k < COUNT
    index = tl.load(Indices + row * INDEX_ROW + k, selected, -1)
    sentinel: tl.constexpr = 2147483647
    group = tl.sort(tl.where(index >= 0, index, sentinel))

    position = tl.load(Logical + row)
    live = (position >= 0) & tl.load(Active + row).to(tl.int1)
    upper = tl.where(live, position // RATIO, 0)
    valid = live & (group != sentinel) & (group >= 0) & (group < upper)
    member = tl.arange(0, RATIO)
    out = Out + row * OUT_ROW
    destination = tl.cumsum(valid.to(tl.int32), 0) - 1
    tl.store(
        out + destination[:, None] * RATIO + member[None, :],
        group[:, None] * RATIO + member[None, :],
        valid[:, None],
    )
    history = tl.sum(valid.to(tl.int32), 0) * RATIO
    tail = upper * RATIO + member
    tail_valid = live & (tail <= position)
    tail_destination = history + tl.cumsum(tail_valid.to(tl.int32), 0) - 1
    tl.store(out + tail_destination, tail.to(tl.int32), tail_valid)
    filled = history + tl.sum(tail_valid.to(tl.int32), 0)
    column = tl.arange(0, OUT_P2)
    tl.store(out + column, -1, (column >= filled) & (column < OUT_WIDTH))



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch(indices, logical, active, ratio, budget):
    rows, count = indices.shape
    out_width = budget * ratio + ratio
    out = torch.empty((rows, out_width), dtype=torch.int32, device=indices.device)
    _expand_groups_kernel[(rows,)](
        indices,
        logical,
        active,
        out,
        COUNT=count,
        INDEX_ROW=indices.stride(0),
        COUNT_P2=triton.next_power_of_2(count),
        RATIO=ratio,
        OUT_WIDTH=out_width,
        OUT_P2=triton.next_power_of_2(out_width),
        OUT_ROW=out.stride(0),
        num_warps=4,
    )
    return out


def _inputs(rows, count, ratio, seed, dead, padded):
    rng = random.Random(seed)
    logical = torch.tensor([rng.randrange(0, 5 * ratio) for _ in range(rows)],
                           dtype=torch.int64)
    logical[padded] = -1
    active = torch.ones(rows, dtype=torch.bool)
    active[dead] = False
    # 32-byte row pitch, as in the upstream launcher; -1 marks unused slots.
    indices = torch.full((rows, (count + 7) // 8 * 8), -1, dtype=torch.int32)
    for r in range(rows):
        upper = max(int(logical[r]) // ratio, 1)
        candidates = list(range(upper + ratio))
        picked = rng.sample(candidates, min(count, len(candidates)))
        indices[r, :len(picked)] = torch.tensor(picked, dtype=torch.int32)
    return indices.to(DEVICE), logical.to(DEVICE), active.to(DEVICE)


def _golden(indices, logical, active, ratio, out_width):
    rows = indices.shape[0]
    expected = torch.full((rows, out_width), -1, dtype=torch.int32)
    for r in range(rows):
        position = int(logical[r])
        if position < 0 or not bool(active[r]):
            continue
        upper = position // ratio
        groups = sorted(int(v) for v in indices[r].tolist() if 0 <= v < upper)
        filled = [g * ratio + m for g in groups for m in range(ratio)]
        filled += [upper * ratio + m for m in range(ratio)
                   if upper * ratio + m <= position]
        assert len(filled) <= out_width
        expected[r, :len(filled)] = torch.tensor(filled, dtype=torch.int32)
    return expected


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((3, 4, 4, 4, 1, [], []), id="ratio4_count4"),
        pytest.param((5, 8, 2, 6, 2, [1, 4], [3]), id="ratio2_count8_padded_inactive"),
        pytest.param((4, 3, 3, 3, 3, [2], [0]), id="ratio3_count3_nonpow2"),
        pytest.param((2, 2, 8, 2, 4, [], []), id="ratio8_count2_boundary"),
    ],
)
def test_expand_groups_kernel(case):
    rows, count, ratio, budget, seed, dead, padded = case
    indices, logical, active = _inputs(rows, count, ratio, seed, dead, padded)
    out = _launch(indices, logical, active, ratio, budget)
    torch.cuda.synchronize(DEVICE)
    expected = _golden(indices.cpu(), logical.cpu(), active.cpu(), ratio,
                       budget * ratio + ratio)
    assert out.shape == expected.shape and out.dtype == torch.int32
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 性能用例：复用 Q1TritonKernel/test_common.py 的 profiling_test（Q4 格式）
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# 必须与精度用例的 parametrize 完全一致：同参数、同数量、同顺序
_CASES = [
    pytest.param((3, 4, 4, 4, 1, [], []), id="ratio4_count4"),
    pytest.param((5, 8, 2, 6, 2, [1, 4], [3]), id="ratio2_count8_padded_inactive"),
    pytest.param((4, 3, 3, 3, 3, [2], [0]), id="ratio3_count3_nonpow2"),
    pytest.param((2, 2, 8, 2, 4, [], []), id="ratio8_count2_boundary"),
]


def _make_perf_inputs(rows, count, ratio, seed, dead, padded, device):
    """按精度用例的构造方式（同 seed/dtype/数值范围）直接建在目标设备上。"""
    rng = random.Random(seed)
    logical_list = [rng.randrange(0, 5 * ratio) for _ in range(rows)]
    for r in padded:
        logical_list[r] = -1
    active_list = [True] * rows
    for r in dead:
        active_list[r] = False
    # 32-byte row pitch, as in the upstream launcher; -1 marks unused slots.
    indices = torch.full((rows, (count + 7) // 8 * 8), -1, dtype=torch.int32)
    for r in range(rows):
        upper = max(logical_list[r] // ratio, 1)
        candidates = list(range(upper + ratio))
        picked = rng.sample(candidates, min(count, len(candidates)))
        indices[r, :len(picked)] = torch.tensor(picked, dtype=torch.int32)
    logical = torch.tensor(logical_list, dtype=torch.int64, device=device)
    active = torch.tensor(active_list, dtype=torch.bool, device=device)
    return indices.to(device), logical, active


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_expand_groups_kernel_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch。"""
    rows, count, ratio, budget, seed, dead, padded = case
    device = torch.device(DEVICE)
    perf_args = _make_perf_inputs(rows, count, ratio, seed, dead, padded, device)

    def fn_triton():
        _launch(*perf_args, ratio, budget)

    fn_triton()  # 预热一次（完成 JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, "cuda", torch.device(DEVICE))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
