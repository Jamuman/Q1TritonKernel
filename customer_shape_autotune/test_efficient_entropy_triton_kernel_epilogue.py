# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_triton_kernel_epilogue 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L403
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L403 (commit 0e2a5c6)
上游参考: test_npu/upstream/verl__test_linear_cross_entropy_on_gpu.py
  （verl 上游测试移植；该文件只通过整条 kernel 链的 wrapper linear_cross_entropy 测试前向/反向，
  针对本 kernel 的 test_local_reduce_matches_pytorch 也只覆盖 NPU 的 local_reduce 且经
  _get_backend_kernels 间接调用，无法拆出针对 cuda 版 epilogue kernel 的单 kernel 用例，
  故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/verl/063_test_efficient_entropy_triton_kernel_epilogue.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Forward epilogue of the fused linear cross entropy: merges per-token per-split (max, accu, entropy_b) produced by the mainloop into global max, sum(exp(l - max)), entropy_b = sum(p * l), entropy = log(accu) + max - entropy_b, and the selected logprob (logit_label - max - log(accu)) reduced by none/sum/mean. Inputs are fp32 [num_tokens, num_splits]; outputs fp32 [num_tokens] (logprobs is a scalar for sum/mean).
Generalization: 4 variants over num_tokens (tail rows, 7..32) x num_splits (1, 3, 64 exact, 65 with a masked second N-block) x reduction (0 none, 1 sum, 2 mean).
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Single upstream autotune config (BLOCK_SIZE_M=16, BLOCK_SIZE_N=64) kept. Per-split statistics are generated in torch following the mainloop output contract (random split logits of width 37) and the kernel is compared with a fp64 torch reduction; entropy is additionally checked against the Shannon entropy of the full logit distribution. Default fp32 tolerance rtol=atol=1e-4. Not run locally: no accelerator on this machine.
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_efficient_entropy_triton_kernel_epilogue_performance，参数化与精度用例完全一致（同一 _CASES 列表：
  同参数、同数量、同顺序，4 组）；输入按精度用例的构造方式（torch.manual_seed(0)、同 dtype/数值范围，
  每个 split 的 width=37 随机 logits 归约为 (max, accu, entropy_b)）直接建在目标设备上，fn_triton 只调用
  _run_epilogue launcher（不含 golden/断言），热身一次（触发 autotune/JIT 编译）后统一交给
  test_common.profiling_test(fn_triton, "cuda", torch.device("cuda")) 采集；
  _profiling_test 不可用或 CUDA 不可用时 skip。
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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L390-L411 -----
@triton.jit
def _store_selected_logprobs(
    logits_ptr,
    row_stride,
    scalar_ptr,
    rows,
    num_tokens,
    maximum,
    log_accu,
    reduction,
    TOPK: tl.constexpr,
):
    row_ptrs = logits_ptr + rows * row_stride
    for q in range(TOPK):
        selected = (tl.load(row_ptrs + q, mask=rows < num_tokens, other=0.0) - maximum) - log_accu
        if reduction == 0:
            tl.store(row_ptrs + q, selected, mask=rows < num_tokens)
        else:
            total = tl.sum(tl.where(rows < num_tokens, selected, 0.0), axis=0)
            if reduction == 2:
                total /= num_tokens
            tl.atomic_add(scalar_ptr, total)


# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L414-L504 -----
@triton.autotune(configs=[triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64})], key=["num_tokens", "num_splits"])
@triton.jit
def efficient_entropy_triton_kernel_epilogue(
    max_ptr,
    stride_max_m: tl.int64,
    stride_max_n,
    num_tokens,
    num_splits,
    global_max_ptr,
    stride_global_max,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n,
    global_accu_ptr,
    stride_global_accu,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n,
    global_entropy_b_ptr,
    stride_global_entropy_b,
    global_entropy_ptr,
    stride_global_entropy,
    global_logprobs_ptr,
    stride_global_logprobs,
    global_logprobs_scalar_ptr,
    reduction: int,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    TOPK: tl.constexpr = 1,
):
    """
    foward epilogue
    """
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    global_max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    global_accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    global_entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for pid_n in range(0, tl.cdiv(num_splits, BLOCK_SIZE_N)):
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        max_ptrs = max_ptr + offs_m[:, None] * stride_max_m + offs_n[None, :] * stride_max_n

        _max = tl.load(
            max_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=-float("inf")
        )

        accu_ptrs = accu_ptr + offs_m[:, None] * stride_accu_m + offs_n[None, :] * stride_accu_n
        _accu = tl.load(accu_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=0.0)

        entropy_b_ptrs = entropy_b_ptr + offs_m[:, None] * stride_entropy_b_m + offs_n[None, :] * stride_entropy_b_n
        _entropy_b = tl.load(
            entropy_b_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=0.0
        )

        # local reduction
        _max_old = global_max
        _local_max = tl.max(_max, axis=1)
        global_max = tl.maximum(global_max, _local_max)

        _scale = tl.exp(_max - global_max[:, None])
        _coeff = tl.exp(_max_old - global_max)
        global_accu = _coeff * global_accu + tl.sum(_scale * _accu, axis=1)
        global_entropy_b = _coeff * global_entropy_b + tl.sum(_scale * _entropy_b, axis=1)

    # store
    maximum_ptrs = global_max_ptr + offs_m * stride_global_max
    tl.store(maximum_ptrs, global_max, mask=offs_m < num_tokens)

    # store entropy_b
    global_entropy_b = tl.fdiv(global_entropy_b, global_accu)  # entropy_b
    tl.store(global_entropy_b_ptr + offs_m * stride_global_entropy_b, global_entropy_b, mask=offs_m < num_tokens)

    # store entropy
    global_accu_ptrs = global_accu_ptr + offs_m * stride_global_accu
    tl.store(global_accu_ptrs, global_accu, mask=offs_m < num_tokens)
    log_accu = tl.log(global_accu)
    global_entropy = log_accu + (global_max - global_entropy_b)  # entropy_a
    global_entropy_ptrs = global_entropy_ptr + offs_m * stride_global_entropy
    tl.store(global_entropy_ptrs, global_entropy, mask=offs_m < num_tokens)
    _store_selected_logprobs(
        global_logprobs_ptr,
        stride_global_logprobs,
        global_logprobs_scalar_ptr,
        offs_m,
        num_tokens,
        global_max,
        log_accu,
        reduction,
        TOPK,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 efficient_entropy_forward 中 dist_process_group is None 分支的 epilogue 启动逻辑）=====
def _run_epilogue(_max, _accu, _entropy_b, _logprobs, reduction):
    num_tokens, num_splits = _max.shape
    maximum = torch.empty((num_tokens,), device=_max.device, dtype=torch.float32)
    accumulate = torch.empty_like(maximum)
    entropy_b = torch.empty_like(maximum)
    entropy = torch.empty_like(maximum)
    if reduction == 0:
        logprobs = torch.empty((num_tokens,), device=_max.device, dtype=torch.float32)
    else:
        logprobs = torch.zeros((), device=_max.device, dtype=torch.float32)

    def epilogue_grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]),)

    efficient_entropy_triton_kernel_epilogue[epilogue_grid](
        _max,
        _max.stride(0),
        _max.stride(1),
        num_tokens,
        num_splits,
        maximum,
        maximum.stride(0),
        _accu,
        _accu.stride(0),
        _accu.stride(1),
        accumulate,
        accumulate.stride(0),
        _entropy_b,
        _entropy_b.stride(0),
        _entropy_b.stride(1),
        entropy_b,
        entropy_b.stride(0),
        entropy,
        entropy.stride(0),
        _logprobs,
        _logprobs.stride(0),
        logprobs,
        reduction,
        TOPK=1,
    )
    torch.cuda.synchronize()
    return logprobs, entropy, maximum, accumulate, entropy_b


# ===== 输入构造：按 mainloop 输出契约生成每个 split 的 (max, accu, entropy_b) =====
def _make_split_stats(num_tokens, num_splits, width):
    _max = torch.empty((num_tokens, num_splits), device=DEVICE, dtype=torch.float32)
    _accu = torch.empty_like(_max)
    _entropy_b = torch.empty_like(_max)
    raw = []
    for n in range(num_splits):
        blk = torch.randn(num_tokens, width, device=DEVICE)
        m = blk.max(dim=1).values
        e = torch.exp(blk - m[:, None])
        _max[:, n] = m
        _accu[:, n] = e.sum(dim=1)
        _entropy_b[:, n] = (blk * e).sum(dim=1)
        raw.append(blk)
    return _max, _accu, _entropy_b, torch.cat(raw, dim=1)


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _golden_epilogue(_max, _accu, _entropy_b, _logprobs, reduction):
    _max, _accu, _entropy_b, _logprobs = (t.double() for t in (_max, _accu, _entropy_b, _logprobs))
    gmax = _max.max(dim=1).values
    scale = torch.exp(_max - gmax[:, None])
    gaccu = (scale * _accu).sum(dim=1)
    geb = (scale * _entropy_b).sum(dim=1) / gaccu
    entropy = torch.log(gaccu) + gmax - geb
    selected = _logprobs - gmax - torch.log(gaccu)
    if reduction == 0:
        logprobs = selected
    elif reduction == 1:
        logprobs = selected.sum()
    else:
        logprobs = selected.mean()
    return logprobs, entropy, gmax, gaccu, geb


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(num_tokens=20, num_splits=3, reduction=0), id="tail_rows_3_splits_none"),
        pytest.param(dict(num_tokens=16, num_splits=65, reduction=1), id="65_splits_two_n_blocks_sum"),
        pytest.param(dict(num_tokens=7, num_splits=1, reduction=2), id="single_split_mean"),
        pytest.param(dict(num_tokens=32, num_splits=64, reduction=0), id="exact_64_splits_none"),
    ],
)
def test_efficient_entropy_triton_kernel_epilogue(case):
    torch.manual_seed(0)
    nt, ns, reduction = case["num_tokens"], case["num_splits"], case["reduction"]
    _max, _accu, _entropy_b, raw = _make_split_stats(nt, ns, 37)
    _logprobs = torch.randn(nt, device=DEVICE)
    outs = _run_epilogue(_max, _accu, _entropy_b, _logprobs, reduction)
    refs = _golden_epilogue(_max, _accu, _entropy_b, _logprobs, reduction)
    for act, ref in zip(outs, refs):
        assert act.shape == ref.shape and act.dtype == torch.float32
        assert torch.isfinite(act).all()
        torch.testing.assert_close(act.double(), ref, rtol=1e-4, atol=1e-4)
    # 独立校验：entropy 应等于完整 logits 分布的 Shannon 熵
    logits = raw.double()
    full = torch.logsumexp(logits, dim=1)
    entropy_ref = full - (torch.softmax(logits, dim=1) * logits).sum(dim=1)
    torch.testing.assert_close(outs[1].double(), entropy_ref, rtol=1e-4, atol=1e-4)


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
    pytest.param(dict(num_tokens=20, num_splits=3, reduction=0), id="tail_rows_3_splits_none"),
    pytest.param(dict(num_tokens=16, num_splits=65, reduction=1), id="65_splits_two_n_blocks_sum"),
    pytest.param(dict(num_tokens=7, num_splits=1, reduction=2), id="single_split_mean"),
    pytest.param(dict(num_tokens=32, num_splits=64, reduction=0), id="exact_64_splits_none"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=0、同 dtype/数值范围）直接建在目标设备上。"""
    torch.manual_seed(0)
    nt, ns, reduction = case["num_tokens"], case["num_splits"], case["reduction"]
    _max = torch.empty((nt, ns), device=device, dtype=torch.float32)
    _accu = torch.empty_like(_max)
    _entropy_b = torch.empty_like(_max)
    for n in range(ns):
        blk = torch.randn(nt, 37, device=device)
        m = blk.max(dim=1).values
        e = torch.exp(blk - m[:, None])
        _max[:, n] = m
        _accu[:, n] = e.sum(dim=1)
        _entropy_b[:, n] = (blk * e).sum(dim=1)
    _logprobs = torch.randn(nt, device=device)
    return _max, _accu, _entropy_b, _logprobs, reduction


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_efficient_entropy_triton_kernel_epilogue_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _run_epilogue。"""
    device = torch.device(DEVICE)
    device_type = DEVICE
    _max, _accu, _entropy_b, _logprobs, reduction = _make_perf_inputs(case, device)

    def fn_triton():
        _run_epilogue(_max, _accu, _entropy_b, _logprobs, reduction)

    fn_triton()  # 预热一次（触发 autotune/JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, device_type, torch.device(DEVICE))
