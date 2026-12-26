# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_kernel_general_mainloop 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L193
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L193 (commit 0e2a5c6)
上游参考: test_npu/upstream/verl__test_linear_cross_entropy_on_gpu.py
  （verl 上游测试移植；其中用例经 q1kernels.verl.workers.kernel.linear_cross_entropy.linear_cross_entropy
  的封装入口覆盖整条 LCE 前向/反向链路、且走 NPU 版 lce_asc.py 后端，无法拆成本 CUDA kernel
  (lce_cuda.py) 的单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/verl/062_test_efficient_entropy_kernel_general_mainloop.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Fused linear cross entropy forward mainloop. logits = (hidden @ weight.T + optional bias) scaled by 1/temperature (or tanh softcap); for each vocab split (vocab_per_split columns) it stores per-token per-split running max, sum(exp(l - max)), sum(l * exp(l - max)) and the scaled logit of the label (0 when the label is outside the split). hidden [num_tokens, hidden_size], weight [vocab_size, hidden_size], labels [num_tokens] int64.
Generalization: 3 variants: fp32 with vocab tail (3 splits), bf16 with fp32 bias and temperature 0.7, fp32 with bias + softcap and 2 N-blocks per split (hidden 128/256, vocab <= 768).
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Single upstream autotune config kept. USE_TMA=False (non-TMA path, BLOCK_SIZE_K=32). fp32 tolerance rtol=1e-3 (instead of 1e-4) because tl.dot on fp32 inputs may use TF32 on NVIDIA GPUs; bf16 rtol=2e-2. _logprobs buffer is zero-initialized (upstream uses torch.empty) so tokens whose label is outside the split have a defined value. Not run locally: no accelerator on this machine.
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_efficient_entropy_kernel_general_mainloop_performance，参数化与精度用例完全一致
  （同一 _CASES 列表：同参数、同数量、同顺序，3 组）；输入按精度用例的构造方式
  （torch.manual_seed(0)、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用
  _run_mainloop launcher（不含 golden/断言），热身一次（autotune）后统一交给
  test_common.profiling_test(fn_triton, "cuda", torch.device("cuda")) 采集；
  _profiling_test 不可用或 CUDA 不可用时 skip。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L197-L387 -----
@triton.autotune(
    configs=[triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128}, num_stages=3, num_warps=8)],
    key=["num_tokens", "hidden_size", "vocab_size", "HAS_BIAS", "HAS_SOFTCAP"],
)
@triton.jit
def efficient_entropy_kernel_general_mainloop(
    rank,
    hidden_ptr,
    weight_ptr,
    labels_ptr,
    bias_ptr,
    num_tokens,
    hidden_size,
    vocab_size,
    vocab_per_split,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    stride_weight_n: tl.int64,
    stride_weight_k,
    max_ptr,
    stride_max_m: tl.int64,
    stride_max_n,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n,
    global_logprobs_ptr,
    stride_global_logprobs,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    TOPK: tl.constexpr = 1,
    QUERY_BLOCK_SIZE: tl.constexpr = 1,
    HAS_BIAS: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
):
    """
    forward mainloop
    """
    pid = tl.program_id(axis=0)
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(vocab_per_split, BLOCK_SIZE_N)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    # create pointers for the first blocks of hidden
    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    if USE_TMA:
        # using TMA and device-side descriptor creation
        hidden_desc = tl.make_tensor_descriptor(
            hidden_ptr,
            shape=[num_tokens, hidden_size],
            strides=[stride_hidden_m, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
        )

        weight_desc = tl.make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_size],
            strides=[stride_weight_n, 1],
            block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
        )

    else:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)

    # load labels for this block
    if TOPK == 1:
        labels = tl.load(labels_ptr + offs_am, mask=offs_am < num_tokens)

    # traverse over N dimension
    # _max = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    _accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _logprobs = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    vocab_bound = min((pid_n + 1) * vocab_per_split, vocab_size)
    for n in range(0, num_pid_n):
        start_offs_bn = pid_n * vocab_per_split + n * BLOCK_SIZE_N
        offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)

        logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if not USE_TMA:
            # weight_ptrs = weight_ptr + (offs_k[:, None] * stride_weight_k + offs_bn[None, :] * stride_weight_n)
            weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

        # iterate over K dimension
        for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
            if USE_TMA:
                # load the next block of hidden and weight
                start_offs_k = k * BLOCK_SIZE_K
                _hidden = hidden_desc.load([start_offs_am, start_offs_k])
                _weight = weight_desc.load([start_offs_bn, start_offs_k])
            else:
                # load the next block of hidden and weight
                _hidden = tl.load(
                    hidden_ptrs,
                    mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                    other=0.0,
                )

                _weight = tl.load(
                    weight_ptrs,
                    mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K)
                    & (offs_bn[:, None] < (min((pid_n + 1) * vocab_per_split, vocab_size))),
                    other=0.0,
                )

                # advance the ptrs to the next K block
                hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
                weight_ptrs += BLOCK_SIZE_K * stride_weight_k

            # GEMM
            logits = tl.dot(_hidden, _weight.trans(), logits)

        if not USE_TMA:
            # reset hidden_ptrs for next iteration
            hidden_ptrs -= hidden_size * stride_hidden_k

        if HAS_BIAS:
            _bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < vocab_bound, other=0.0)
            logits += _bias[None, :]

        # apply optional softcap and scale logits by temperature
        if HAS_SOFTCAP:
            logits = libdevice.tanh(logits * inv_softcap) * (softcap * rcp_temperature)
        else:
            logits *= rcp_temperature

        logits_for_lse = tl.where(offs_bn[None, :] < vocab_bound, logits, float("-inf"))

        # update global maximum
        _max_old = _max
        m_pid_n = tl.max(logits_for_lse, axis=1)
        _max = tl.maximum(_max_old, m_pid_n)

        exp_logits = tl.exp(logits_for_lse - _max[:, None])
        coeff = tl.exp(_max_old - _max)
        _accu = coeff * _accu + tl.sum(exp_logits, axis=1)

        _entropy_b = _entropy_b * coeff + tl.sum(logits * exp_logits, axis=1)

        if TOPK == 1:
            label_mask = (offs_bn + rank * vocab_size)[None, :] == labels[:, None]
            _logprobs += tl.sum(logits * label_mask, axis=1)
        elif start_offs_bn < vocab_bound:
            tile_end = tl.minimum(start_offs_bn + BLOCK_SIZE_N, vocab_bound)
            row_base = offs_am.to(tl.int64) * TOPK
            row_valid = offs_am < num_tokens
            for q_start in range(0, TOPK, QUERY_BLOCK_SIZE):
                cols = q_start + tl.arange(0, QUERY_BLOCK_SIZE)
                query_mask = row_valid[:, None] & (cols[None, :] < TOPK)
                query_offsets = row_base[:, None] + cols[None, :]
                local_ids = tl.load(labels_ptr + query_offsets, mask=query_mask, other=-1) - rank * vocab_size
                owned = query_mask & (local_ids >= start_offs_bn) & (local_ids < tile_end)
                if tl.max(owned.to(tl.int32)) != 0:
                    indices = ((local_ids - start_offs_bn) & (BLOCK_SIZE_N - 1)).to(tl.int32)
                    selected = tl.gather(logits, indices, axis=1)
                    tl.store(global_logprobs_ptr + query_offsets, selected, mask=owned)

    # store maximum
    offs_max_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_max_n = pid_n
    maximum_ptrs = max_ptr + offs_max_n * stride_max_n + offs_max_m * stride_max_m
    tl.store(maximum_ptrs, _max, mask=(offs_max_m < num_tokens) & (offs_max_n < num_splits))

    # store entropy
    accu_ptrs = accu_ptr + offs_max_n * stride_accu_n + offs_max_m * stride_accu_m
    tl.store(accu_ptrs, _accu, mask=(offs_max_m < num_tokens) & (offs_max_n[None] < num_splits))
    entropy_b_ptrs = entropy_b_ptr + offs_max_n * stride_entropy_b_n + offs_max_m * stride_entropy_b_m
    tl.store(entropy_b_ptrs, _entropy_b, mask=(offs_max_m < num_tokens) & (offs_max_n < num_splits))
    # store logprobs
    if TOPK == 1:
        vocab_left_idx = pid_n * vocab_per_split + rank * vocab_size
        vocab_right_idx = min((pid_n + 1) * vocab_per_split, vocab_size) + rank * vocab_size
        mask = (labels >= vocab_left_idx) & (labels < vocab_right_idx)
        mask &= offs_am < num_tokens
        global_logprobs_ptrs = global_logprobs_ptr + offs_am * stride_global_logprobs
        # tl.atomic_add(global_logprobs_ptrs, _logprobs, mask=mask)
        tl.store(global_logprobs_ptrs, _logprobs, mask=mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 efficient_entropy_forward 对该 kernel 的启动逻辑；USE_TMA=False，BLOCK_SIZE_K=32）=====
def _run_mainloop(hidden, weight, labels, vocab_per_split, bias=None, softcap=None, temperature=1.0):
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]
    has_bias, has_softcap = bias is not None, softcap is not None
    softcap_val = float(softcap) if has_softcap else 0.0
    inv_softcap_val = (1.0 / softcap_val) if has_softcap else 0.0
    bias_arg = bias if has_bias else hidden
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split
    _max = torch.empty((num_tokens, num_splits), device=hidden.device, dtype=torch.float32)
    _accu = torch.empty_like(_max)
    _entropy_b = torch.empty_like(_max)
    # 上游为 torch.empty；这里置零以使“label 不在本 split”的 token 有确定值 0
    _logprobs = torch.zeros((num_tokens,), device=hidden.device, dtype=torch.float32)

    def mainloop_grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * num_splits,)

    efficient_entropy_kernel_general_mainloop[mainloop_grid](
        0,
        hidden,
        weight,
        labels,
        bias_arg,
        num_tokens,
        hidden_size,
        vocab_size,
        vocab_per_split,
        hidden.stride(0),
        hidden.stride(1),
        weight.stride(0),
        weight.stride(1),
        _max,
        _max.stride(0),
        _max.stride(1),
        _accu,
        _accu.stride(0),
        _accu.stride(1),
        _entropy_b,
        _entropy_b.stride(0),
        _entropy_b.stride(1),
        _logprobs,
        _logprobs.stride(0),
        1.0 / temperature,
        softcap_val,
        inv_softcap_val,
        BLOCK_SIZE_K=32,
        USE_TMA=False,
        TOPK=1,
        QUERY_BLOCK_SIZE=1,
        HAS_BIAS=has_bias,
        HAS_SOFTCAP=has_softcap,
    )
    torch.cuda.synchronize()
    return _max, _accu, _entropy_b, _logprobs


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference（按 vocab_per_split 分块复现 online-softmax 中间量）=====
def _golden_mainloop(hidden, weight, labels, vocab_per_split, bias, softcap, temperature):
    logits = hidden.double() @ weight.double().t()
    if bias is not None:
        logits = logits + bias.double()
    scaled = torch.tanh(logits / softcap) * (softcap / temperature) if softcap is not None else logits / temperature
    vocab_size, num_tokens = scaled.shape[1], scaled.shape[0]
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split
    max_list, accu_list, eb_list = [], [], []
    for n in range(num_splits):
        lo, hi = n * vocab_per_split, min((n + 1) * vocab_per_split, vocab_size)
        blk = scaled[:, lo:hi]
        mx = blk.max(dim=1).values
        e = torch.exp(blk - mx[:, None])
        max_list.append(mx)
        accu_list.append(e.sum(dim=1))
        eb_list.append((blk * e).sum(dim=1))
    logprobs = torch.zeros(num_tokens, dtype=torch.float64, device=scaled.device)
    for n in range(num_splits):
        lo, hi = n * vocab_per_split, min((n + 1) * vocab_per_split, vocab_size)
        hit = (labels >= lo) & (labels < hi)
        logprobs[hit] = scaled[hit, labels[hit].long()]
    return torch.stack(max_list, 1), torch.stack(accu_list, 1), torch.stack(eb_list, 1), logprobs


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(num_tokens=5, hidden_size=128, vocab_size=300, vocab_per_split=128, dtype=torch.float32,
                 bias=False, softcap=None, temperature=1.0),
            id="fp32_tail_3_splits",
        ),
        pytest.param(
            dict(num_tokens=37, hidden_size=128, vocab_size=512, vocab_per_split=512, dtype=torch.bfloat16,
                 bias=True, softcap=None, temperature=0.7),
            id="bf16_bias_temperature",
        ),
        pytest.param(
            dict(num_tokens=3, hidden_size=256, vocab_size=768, vocab_per_split=256, dtype=torch.float32,
                 bias=True, softcap=20.0, temperature=1.0),
            id="fp32_bias_softcap_multi_nblocks",
        ),
    ],
)
def test_efficient_entropy_kernel_general_mainloop(case):
    torch.manual_seed(0)
    dt, vc = case["dtype"], case["vocab_size"]
    hidden = torch.randn(case["num_tokens"], case["hidden_size"], device=DEVICE, dtype=dt)
    weight = torch.randn(vc, case["hidden_size"], device=DEVICE, dtype=dt) * 0.05
    labels = torch.randint(0, vc, (case["num_tokens"],), device=DEVICE)
    bias = torch.randn(vc, device=DEVICE, dtype=torch.float32) * 0.1 if case["bias"] else None
    args = (case["vocab_per_split"], bias, case["softcap"], case["temperature"])
    outs = _run_mainloop(hidden, weight, labels, *args)
    refs = _golden_mainloop(hidden, weight, labels, *args)
    rtol, atol = (1e-3, 1e-3) if dt == torch.float32 else (2e-2, 1e-3)
    for act, ref in zip(outs, refs):
        assert act.shape == ref.shape and act.dtype == torch.float32
        assert torch.isfinite(act).all()
        torch.testing.assert_close(act.double(), ref, rtol=rtol, atol=atol)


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

# 必须与精度用例的 parametrize 完全一致：同参数、同数量、同顺序（3 组）
_CASES = [
    pytest.param(
        dict(num_tokens=5, hidden_size=128, vocab_size=300, vocab_per_split=128, dtype=torch.float32,
             bias=False, softcap=None, temperature=1.0),
        id="fp32_tail_3_splits",
    ),
    pytest.param(
        dict(num_tokens=37, hidden_size=128, vocab_size=512, vocab_per_split=512, dtype=torch.bfloat16,
             bias=True, softcap=None, temperature=0.7),
        id="bf16_bias_temperature",
    ),
    pytest.param(
        dict(num_tokens=3, hidden_size=256, vocab_size=768, vocab_per_split=256, dtype=torch.float32,
             bias=True, softcap=20.0, temperature=1.0),
        id="fp32_bias_softcap_multi_nblocks",
    ),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（torch.manual_seed(0)、同 dtype/数值范围）直接建在目标设备上。"""
    torch.manual_seed(0)
    dt, vc = case["dtype"], case["vocab_size"]
    hidden = torch.randn(case["num_tokens"], case["hidden_size"], device=device, dtype=dt)
    weight = torch.randn(vc, case["hidden_size"], device=device, dtype=dt) * 0.05
    labels = torch.randint(0, vc, (case["num_tokens"],), device=device)
    bias = torch.randn(vc, device=device, dtype=torch.float32) * 0.1 if case["bias"] else None
    return hidden, weight, labels, bias


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_efficient_entropy_kernel_general_mainloop_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _run_mainloop。"""
    device = torch.device(DEVICE)
    device_type = "cuda"
    hidden, weight, labels, bias = _make_perf_inputs(case, device)
    args = (case["vocab_per_split"], bias, case["softcap"], case["temperature"])

    def fn_triton():
        _run_mainloop(hidden, weight, labels, *args)

    fn_triton()  # 预热一次（@triton.autotune 调优 + JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, device_type, torch.device(DEVICE))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
