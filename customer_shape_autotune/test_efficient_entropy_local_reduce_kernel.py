# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_local_reduce_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L293
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L293 (commit 0e2a5c6)
上游参考: test_npu/upstream/verl__test_linear_cross_entropy_on_gpu.py
  （verl 上游测试移植；其中针对本 kernel 的 test_local_reduce_matches_pytorch 经
  q1kernels.verl.workers.kernel.linear_cross_entropy.triton._get_backend_kernels 的
  封装入口 linear_cross_entropy_fwd_local_reduce 间接调用，且仅覆盖 NPU，无法作为单
  kernel 用例直接拆出，故按 Q4_FORMAT.md 使用已有的单 kernel 泛化测试
  test_npu/072_test_efficient_entropy_local_reduce_kernel.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Merges vocabulary-split softmax statistics of shape (num_tokens, num_splits): rank_max = max_s(max[m, s]), rank_accu = sum_s exp(max[m, s] - rank_max) * accu[m, s], rank_entropy_b = sum_s exp(max[m, s] - rank_max) * entropy_b[m, s]; outputs three fp32 vectors of length num_tokens. Used in the TP branch of efficient_entropy_forward before the all_reduce(MAX) of the maxima.
Generalization: 4 variants: num_splits = 1, 3, 20 (tail of BLOCK_SIZE_N) and 130 (several BLOCK_SIZE_N blocks with online rescaling); num_tokens = 4, 5, 33, 70 (tail of BLOCK_SIZE_M, several tiles); BLOCK_SIZE_M/N = (32, 64) as upstream and (16, 64); contiguous and column-strided inputs; grid capped to one program so the tile loop iterates.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Kernel sliced verbatim; launcher reproduces the upstream epi_grid launch (BLOCK_SIZE_M=32, BLOCK_SIZE_N=64). The kernel uses only generic tl ops (no tl.dot or triton-ascend specific arguments), so device=any: on NPU the grid comes from torch.npu vector_core_num as upstream, on CUDA from the SM count. No autotune. fp32 outputs rtol=atol=1e-4, rank_max compared exactly.
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_efficient_entropy_local_reduce_kernel_performance，参数化用例与精度用例完全一致
  （同一 _CASES 列表：同 shape、同数量、同顺序，4 组）；输入按精度用例的构造方式
  （torch.manual_seed(0)、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用
  _run_local_reduce launcher（不含 golden/断言），热身一次后统一交给
  test_common.profiling_test(fn_triton, device_type, torch.device(device_type)) 采集，
  _profiling_test 不可用或无加速器时 skip。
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
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else ("cuda" if torch.cuda.is_available() else None)

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_asc.py#L306-L374 -----
@triton.jit
def efficient_entropy_local_reduce_kernel(
    max_ptr,
    stride_max_m: tl.int64,
    stride_max_n,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n,
    num_tokens,
    num_splits,
    local_max_ptr,
    stride_local_max,
    local_accu_ptr,
    stride_local_accu,
    local_entropy_b_ptr,
    stride_local_entropy_b,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """Merge vocabulary-split partial statistics on one rank."""
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    num_tiles = tl.cdiv(num_tokens, BLOCK_SIZE_M)

    for tile_m in range(pid, num_tiles, num_programs):
        offs_m = tile_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        mask_m = offs_m < num_tokens
        offs_m_i64 = offs_m.to(tl.int64)

        rank_max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
        rank_accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
        rank_entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)

        for split_blk in range(0, tl.cdiv(num_splits, BLOCK_SIZE_N)):
            offs_n = split_blk * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            mask_mn = mask_m[:, None] & (offs_n[None, :] < num_splits)

            _max = tl.load(
                max_ptr + offs_m_i64[:, None] * stride_max_m + offs_n[None, :] * stride_max_n,
                mask=mask_mn,
                other=-float("inf"),
            )
            _accu = tl.load(
                accu_ptr + offs_m_i64[:, None] * stride_accu_m + offs_n[None, :] * stride_accu_n,
                mask=mask_mn,
                other=0.0,
            )
            _entropy_b = tl.load(
                entropy_b_ptr + offs_m_i64[:, None] * stride_entropy_b_m + offs_n[None, :] * stride_entropy_b_n,
                mask=mask_mn,
                other=0.0,
            )

            _max_old = rank_max
            _local_max = tl.max(_max, axis=1)
            rank_max = tl.maximum(rank_max, _local_max)
            safe_max = tl.where(mask_m, rank_max, 0.0)

            _scale = tl.exp(_max - safe_max[:, None])
            _coeff = tl.exp(tl.where(mask_m, _max_old - safe_max, 0.0))
            rank_accu = _coeff * rank_accu + tl.sum(_scale * _accu, axis=1)
            rank_entropy_b = _coeff * rank_entropy_b + tl.sum(_scale * _entropy_b, axis=1)

        tl.store(local_max_ptr + offs_m_i64 * stride_local_max, rank_max, mask=mask_m)
        tl.store(local_accu_ptr + offs_m_i64 * stride_local_accu, rank_accu, mask=mask_m)
        tl.store(local_entropy_b_ptr + offs_m_i64 * stride_local_entropy_b, rank_entropy_b, mask=mask_m)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 efficient_entropy_forward TP 分支的 local reduce 启动逻辑）=====
def _sync():
    if DEVICE == "npu":
        torch_npu.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _num_vec_cores(device):
    """Mirror _get_npu_core_counts (vector core count); CUDA falls back to the SM count."""
    if device.type == "npu":
        idx = device.index if device.index is not None else torch_npu.npu.current_device()
        return torch.npu.get_device_properties(idx).vector_core_num
    return torch.cuda.get_device_properties(device).multi_processor_count


def _run_local_reduce(partial_max, partial_sum, partial_weighted_sum, block_m, block_n, grid_cap):
    """Launch efficient_entropy_local_reduce_kernel with the upstream epi_grid sizing.

    upstream: epi_grid = (min(cdiv(num_tokens, epi_block_m), num_vec_cores),), BLOCK_SIZE_M=32, BLOCK_SIZE_N=64
    """
    num_tokens, num_splits = partial_max.shape
    dev = partial_max.device
    local_max = torch.empty((num_tokens,), device=dev, dtype=torch.float32)
    local_sum = torch.empty((num_tokens,), device=dev, dtype=torch.float32)
    local_weighted_sum = torch.empty((num_tokens,), device=dev, dtype=torch.float32)
    num_tiles = triton.cdiv(num_tokens, block_m)
    grid = min(num_tiles, _num_vec_cores(dev))
    if grid_cap is not None:
        grid = min(grid, grid_cap)
    efficient_entropy_local_reduce_kernel[(grid,)](
        partial_max,
        partial_max.stride(0),
        partial_max.stride(1),
        partial_sum,
        partial_sum.stride(0),
        partial_sum.stride(1),
        partial_weighted_sum,
        partial_weighted_sum.stride(0),
        partial_weighted_sum.stride(1),
        num_tokens,
        num_splits,
        local_max,
        local_max.stride(0),
        local_sum,
        local_sum.stride(0),
        local_weighted_sum,
        local_weighted_sum.stride(0),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
    )
    return local_max, local_sum, local_weighted_sum


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _golden(partial_max, partial_sum, partial_weighted_sum):
    """rank_max = max_s(max_s); rank_accu = sum_s exp(max_s - rank_max) * accu_s; same for entropy_b."""
    rank_max = torch.amax(partial_max, dim=1)
    scale = torch.exp(partial_max - rank_max[:, None])
    return rank_max, torch.sum(scale * partial_sum, dim=1), torch.sum(scale * partial_weighted_sum, dim=1)


def _strided(t):
    """Column-strided view (row stride doubled) holding a copy of t, to exercise the stride args."""
    wide = torch.zeros((t.shape[0], 2 * t.shape[1]), dtype=t.dtype, device=t.device)
    view = wide[:, ::2]
    view.copy_(t)
    return view


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(m=4, splits=1, bm=32, bn=64, strided=False, cap=None), id="single_split"),
        pytest.param(dict(m=33, splits=20, bm=32, bn=64, strided=False, cap=None), id="splits_tail_two_tiles"),
        pytest.param(dict(m=5, splits=130, bm=16, bn=64, strided=True, cap=None), id="multiblock_splits_strided"),
        pytest.param(dict(m=70, splits=3, bm=32, bn=64, strided=False, cap=1), id="multi_tile_single_program"),
    ],
)
def test_efficient_entropy_local_reduce_kernel(case):
    device = torch.device(DEVICE)
    torch.manual_seed(0)
    m, s = case["m"], case["splits"]
    pm = (torch.randn(m, s) * 3.0).to(device)
    ps = (torch.rand(m, s) * 50.0 + 0.5).to(device)
    pw = (torch.randn(m, s) * 2.0).to(device)
    if case["strided"]:
        pm, ps, pw = _strided(pm), _strided(ps), _strided(pw)
    outs = _run_local_reduce(pm, ps, pw, case["bm"], case["bn"], case["cap"])
    _sync()
    ref = _golden(pm.cpu(), ps.cpu(), pw.cpu())
    for got, exp in zip(outs, ref):
        got = got.cpu()
        assert got.shape == (m,) and got.dtype == torch.float32
        assert torch.isfinite(got).all()
    torch.testing.assert_close(outs[0].cpu(), ref[0], rtol=0, atol=0)
    for got, exp in zip(outs[1:], ref[1:]):
        torch.testing.assert_close(got.cpu(), exp, rtol=1e-4, atol=1e-4)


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

# 必须与精度用例的 parametrize 完全一致：同 shape、同数量、同顺序
_CASES = [
    pytest.param(dict(m=4, splits=1, bm=32, bn=64, strided=False, cap=None), id="single_split"),
    pytest.param(dict(m=33, splits=20, bm=32, bn=64, strided=False, cap=None), id="splits_tail_two_tiles"),
    pytest.param(dict(m=5, splits=130, bm=16, bn=64, strided=True, cap=None), id="multiblock_splits_strided"),
    pytest.param(dict(m=70, splits=3, bm=32, bn=64, strided=False, cap=1), id="multi_tile_single_program"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=0、同 dtype/数值范围）直接建在目标设备上。"""
    torch.manual_seed(0)
    m, s = case["m"], case["splits"]
    pm = torch.randn(m, s, device=device) * 3.0
    ps = torch.rand(m, s, device=device) * 50.0 + 0.5
    pw = torch.randn(m, s, device=device) * 2.0
    if case["strided"]:
        pm, ps, pw = _strided(pm), _strided(ps), _strided(pw)
    return pm, ps, pw


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_efficient_entropy_local_reduce_kernel_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _run_local_reduce。"""
    device = torch.device(DEVICE)
    device_type = device.type
    pm, ps, pw = _make_perf_inputs(case, device)

    def fn_triton():
        _run_local_reduce(pm, ps, pw, case["bm"], case["bn"], case["cap"])

    fn_triton()  # 预热一次（触发编译并建好 launcher 内部输出张量）后再进入 profiler
    _profiling_test(fn_triton, device_type, torch.device(DEVICE))
