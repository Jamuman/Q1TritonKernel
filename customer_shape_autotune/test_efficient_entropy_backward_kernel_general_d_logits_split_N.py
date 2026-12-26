# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_backward_kernel_general_d_logits_split_N 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1581
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1581 (commit 0e2a5c6)
上游参考: test_npu/upstream/verl__test_linear_cross_entropy_on_gpu.py
  （verl 上游测试移植；其中用例均经 q1kernels.verl.workers.kernel.linear_cross_entropy.linear_cross_entropy
  的封装入口覆盖整条 LCE 前向/反向链路、且走 NPU 版 lce_asc.py 后端，只有
  test_triton_all_backward_modes_bias_and_softcap 的 "split_n" 参数通过 BackwardEnum._Split_Dlogits_N
  间接覆盖本 kernel，无法拆成本 CUDA kernel (lce_cuda.py) 的单 kernel 用例，故按 Q4_FORMAT.md 退回
  使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/verl/065_test_efficient_entropy_backward_kernel_general_d_logits_split_N.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Backward d_logits step of the fused linear cross entropy (BackwardEnum._Split_Dlogits_N): for one vocabulary slice [vocab_start, vocab_start + split_width) it recomputes logits = hidden @ weight.T (+ bias, softcap, temperature), p = exp(l - maximum) / acc, and stores d_logits = (d_entropy * (-p) * (l - entropy_b) + (-d_logprobs) * (p - onehot(label))) scaled by the temperature/softcap chain rule into a [num_tokens, split_width] buffer (dtype of hidden); optional d_bias (column sums) is accumulated with atomic_add.
Generalization: 3 variants: fp32 with 3 splits (tail split width 44) and reduction none; bf16 d_logits single split with bias + bias grad and reduction sum; fp32 with bias + softcap, temperature 0.7, reduction mean and 3 splits (hidden 128/256, vocab 256..300).
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Single upstream autotune config kept. USE_TMA=False (non-TMA path), BLOCK_SIZE_M=128 as upstream. The launcher follows the upstream _Split_Dlogits_N loop but uses a smaller split size (128/256 instead of min(9504, vocab_size)) so that multiple splits and a tail split are exercised with a small vocab. Forward statistics are recomputed in torch. fp32 tolerance rtol=1e-3 (TF32 in tl.dot), bf16 rtol=2e-2. Not run locally: no accelerator on this machine.
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_efficient_entropy_backward_d_logits_split_N_performance，参数化与精度用例完全一致
  （同一 _CASES 列表：同参数、同数量、同顺序，3 组）；输入按精度用例的构造方式
  （torch.manual_seed(0)、同 dtype/数值范围，经 _make_inputs 直接建在目标设备上），
  fn_triton 只调用 _run_split_n launcher（不含 golden/断言/比较），
  热身一次（@triton.autotune 调优 + JIT 编译）后统一交给
  test_common.profiling_test(fn_triton, "cuda", torch.device(DEVICE)) 采集；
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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L853-L905 -----
@triton.jit
def _selected_logprob_grad(
    d_logits,
    probs,
    labels,
    d_logprobs,
    labels_ptr,
    stride_labels,
    d_logprobs_ptr,
    stride_d_logprobs,
    offs_am,
    global_ids,
    num_tokens,
    TOPK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    QUERY_BLOCK_SIZE: tl.constexpr = 1,
):
    mask = global_ids[None, :] == labels[:, None]
    d_logits += d_logprobs[:, None] * (probs - mask)
    if TOPK > 1:
        # Every query contributes to the softmax term, even on other TP ranks.
        # Keep its accumulation order independent of the local matches.
        total_extra = tl.full((BLOCK_SIZE_M,), 0, tl.float32)
        for q in range(1, TOPK):
            if QUERY_BLOCK_SIZE == 1:
                label = tl.load(labels_ptr + offs_am * stride_labels + q, mask=offs_am < num_tokens, other=-1)
            grad = tl.load(d_logprobs_ptr + offs_am * stride_d_logprobs + q, mask=offs_am < num_tokens, other=0.0)
            total_extra += grad
            if QUERY_BLOCK_SIZE == 1:
                match = global_ids[None, :] == label[:, None]
                d_logits += tl.where(match, grad[:, None], 0.0)

        if QUERY_BLOCK_SIZE > 1:
            # For wide queries, only touch the full logits tile for local matches.
            # Pop the first matching column per row so repeated IDs retain query order.
            tile_start = tl.min(global_ids, axis=0)
            tile_end = tile_start + global_ids.shape[0]
            label_rows = labels_ptr + offs_am.to(tl.int64) * stride_labels
            grad_rows = d_logprobs_ptr + offs_am.to(tl.int64) * stride_d_logprobs
            for start in range(1, TOPK, QUERY_BLOCK_SIZE):
                cols = start + tl.arange(0, QUERY_BLOCK_SIZE)
                valid = (offs_am[:, None] < num_tokens) & (cols[None, :] < TOPK)
                ids = tl.load(label_rows[:, None] + cols[None, :], mask=valid, other=-1)
                pending = tl.where((ids >= tile_start) & (ids < tile_end), cols[None, :], TOPK)
                first = tl.min(pending, axis=1)
                while tl.min(first, axis=0) < TOPK:
                    label = tl.load(label_rows + first, mask=first < TOPK, other=-1)
                    grad = tl.load(grad_rows + first, mask=first < TOPK, other=0.0)
                    d_logits += tl.where(global_ids[None, :] == label[:, None], grad[:, None], 0.0)
                    pending = tl.where(pending == first[:, None], TOPK, pending)
                    first = tl.min(pending, axis=1)
        d_logits -= probs * total_extra[:, None]
    return d_logits


# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1611-L1785 -----
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size", "HAS_BIAS", "COMPUTE_BIAS_GRAD", "HAS_SOFTCAP"],
)
@triton.jit
def efficient_entropy_backward_kernel_general_d_logits_split_N(
    vocab_start: int,
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    split_width: int,
    rank: int,
    hidden_ptr,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    weight_ptr,
    stride_weight_n: tl.int64,
    stride_weight_k,
    labels_ptr,
    stride_labels,
    bias_ptr,
    maximum_ptr,
    stride_maximum,
    accu_ptr,
    stride_accu,
    d_entropy_ptr,
    stride_d_entropy,
    d_logprobs_ptr,
    stride_d_logprobs,
    reduction: int,
    entropy_b_ptr,
    stride_entropy_b,
    d_logits_ptr,
    stride_d_logits_m: tl.int64,
    stride_d_logits_n,
    d_bias_ptr,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    USE_TMA: tl.constexpr,
    TOPK: tl.constexpr = 1,
    QUERY_BLOCK_SIZE: tl.constexpr = 1,
    HAS_BIAS: tl.constexpr = False,
    COMPUTE_BIAS_GRAD: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(split_width, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    start_offs_bn = vocab_start + pid_n * BLOCK_SIZE_N
    offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    maximum = tl.load(maximum_ptr + offs_am * stride_maximum, mask=offs_am < num_tokens, other=0.0)
    accu = tl.load(accu_ptr + offs_am * stride_accu, mask=offs_am < num_tokens, other=1e-6)
    accu_rcp = tl.fdiv(1.0, accu)
    d_entropy = tl.load(d_entropy_ptr + offs_am * stride_d_entropy, mask=offs_am < num_tokens, other=0.0)
    if reduction == 0:
        d_logprobs = tl.load(d_logprobs_ptr + offs_am * stride_d_logprobs, mask=offs_am < num_tokens, other=0.0)
    elif reduction == 1:
        d_logprobs = tl.load(d_logprobs_ptr)
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    else:
        d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    d_logprobs = -1 * d_logprobs
    entropy_b = tl.load(entropy_b_ptr + offs_am * stride_entropy_b, mask=offs_am < num_tokens, other=0.0)
    labels = tl.load(labels_ptr + offs_am * stride_labels, mask=offs_am < num_tokens, other=0)

    logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    vocab_right_bound = vocab_start + split_width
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
        weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        if USE_TMA:
            start_offs_k = k * BLOCK_SIZE_K
            _hidden = hidden_desc.load([start_offs_am, start_offs_k])
            _weight = weight_desc.load([start_offs_bn, start_offs_k])
        else:
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                other=0.0,
            )
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_right_bound),
                other=0.0,
            )
            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k
        logits = tl.dot(_hidden, _weight.T, logits)

    if HAS_BIAS:
        _bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < vocab_right_bound, other=0.0)
        logits += _bias[None, :]

    if HAS_SOFTCAP:
        tanh_val = libdevice.tanh(logits * inv_softcap)
        logits = tanh_val * (softcap * rcp_temperature)
    else:
        logits *= rcp_temperature

    probs = tl.exp(logits - maximum[:, None]) * accu_rcp[:, None]
    d_logits = d_entropy[:, None] * (-probs) * (logits - entropy_b[:, None])
    d_logits = _selected_logprob_grad(
        d_logits,
        probs,
        labels,
        d_logprobs,
        labels_ptr,
        stride_labels,
        d_logprobs_ptr,
        stride_d_logprobs,
        offs_am,
        offs_bn + rank * vocab_size,
        num_tokens,
        TOPK,
        BLOCK_SIZE_M,
        QUERY_BLOCK_SIZE,
    )

    if HAS_SOFTCAP:
        d_logits *= (1.0 - tanh_val * tanh_val) * rcp_temperature
    else:
        d_logits *= rcp_temperature

    # filter d_logits with mask
    result_offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = (offs_am[:, None] < num_tokens) & (result_offs_n[None, :] < split_width)

    tl.store(
        d_logits_ptr + offs_am[:, None] * stride_d_logits_m + result_offs_n[None, :] * stride_d_logits_n, d_logits, mask
    )

    if COMPUTE_BIAS_GRAD:
        valid_mn = (offs_am[:, None] < num_tokens) & (offs_bn[None, :] < vocab_right_bound)
        _d_bias = tl.sum(tl.where(valid_mn, d_logits, 0.0), axis=0)
        tl.atomic_add(d_bias_ptr + offs_bn, _d_bias, mask=offs_bn < vocab_right_bound)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 efficient_entropy_backward 的 _Split_Dlogits_N 分支启动逻辑；USE_TMA=False）=====
def _run_split_n(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, reduction, split_size,
                 bias=None, softcap=None, temperature=1.0, compute_bias_grad=False):
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]
    has_bias, has_softcap = bias is not None, softcap is not None
    softcap_val = float(softcap) if has_softcap else 0.0
    inv_softcap_val = (1.0 / softcap_val) if has_softcap else 0.0
    bias_arg = bias if has_bias else hidden
    need_bias_grad = has_bias and compute_bias_grad
    d_bias = torch.zeros((vocab_size,), dtype=torch.float32, device=hidden.device) if need_bias_grad else None
    d_bias_arg = d_bias if need_bias_grad else torch.empty((1,), dtype=torch.float32, device=hidden.device)
    outs = []
    # 上游 split_size 固定为 min(9504, vocab_size)；这里用小 vocab 并缩短 split 以覆盖多段与尾段
    for vocab_start in range(0, vocab_size, split_size):
        split_width = min(split_size, vocab_size - vocab_start)
        d_logits = torch.empty((num_tokens, split_width), device=hidden.device, dtype=hidden.dtype)
        # 上游 d_logits_grid(meta) = cdiv(num_tokens, BLOCK_SIZE_M) * cdiv(split_width, BLOCK_SIZE_N)
        grid = (triton.cdiv(num_tokens, 128) * triton.cdiv(split_width, 128),)
        efficient_entropy_backward_kernel_general_d_logits_split_N[grid](
            vocab_start,
            num_tokens,
            hidden_size,
            vocab_size,
            split_width,
            0,
            hidden,
            hidden.stride(0),
            hidden.stride(1),
            weight,
            weight.stride(0),
            weight.stride(1),
            labels,
            labels.stride(0),
            bias_arg,
            maximum,
            maximum.stride(0),
            acc,
            acc.stride(0),
            dentropy,
            dentropy.stride(0),
            dlogprobs,
            dlogprobs.stride(0) if reduction == 0 else 0,
            reduction,
            entropy_b,
            entropy_b.stride(0),
            d_logits,
            d_logits.stride(0),
            d_logits.stride(1),
            d_bias_arg,
            1.0 / temperature,
            softcap_val,
            inv_softcap_val,
            BLOCK_SIZE_K=32,
            USE_TMA=False,
            TOPK=1,
            QUERY_BLOCK_SIZE=1,
            BLOCK_SIZE_M=128,
            HAS_BIAS=has_bias,
            COMPUTE_BIAS_GRAD=need_bias_grad,
            HAS_SOFTCAP=has_softcap,
        )
        outs.append(d_logits)
    torch.cuda.synchronize()
    return torch.cat(outs, dim=1), d_bias


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _forward_stats(hidden, weight, bias, softcap, temperature):
    """torch 复现 forward：返回与 epilogue 输出契约一致的 (maximum, acc, entropy_b)，fp32."""
    logits = hidden.double() @ weight.double().t()
    if bias is not None:
        logits = logits + bias.double()
    scaled = torch.tanh(logits / softcap) * softcap if softcap is not None else logits
    scaled = scaled / temperature
    e = torch.exp(scaled - scaled.max(dim=1, keepdim=True).values)
    accu = e.sum(dim=1)
    return scaled.max(dim=1).values.float(), accu.float(), ((scaled * e).sum(dim=1) / accu).float()


def _golden_d_logits(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, reduction,
                     bias, softcap, temperature):
    """d_logits = d_entropy * (-p) * (l - entropy_b) + (-d_logprobs) * (p - onehot(label))，再乘温度/softcap 链式系数."""
    num_tokens, vocab_size = hidden.shape[0], weight.shape[0]
    logits = hidden.double() @ weight.double().t()
    if bias is not None:
        logits = logits + bias.double()
    tanh_val = torch.tanh(logits / softcap) if softcap is not None else None
    scaled = (tanh_val * softcap if softcap is not None else logits) / temperature
    probs = torch.exp(scaled - maximum.double()[:, None]) / acc.double()[:, None]
    onehot = (torch.arange(vocab_size, device=hidden.device)[None, :] == labels[:, None]).double()
    if reduction == 0:
        g = -dlogprobs.double()
    else:
        g = (-dlogprobs.double() / (num_tokens if reduction == 2 else 1)).expand(num_tokens)
    d = dentropy.double()[:, None] * (-probs) * (scaled - entropy_b.double()[:, None])
    d = d + g[:, None] * (probs - onehot)
    if softcap is not None:
        return d * (1.0 - tanh_val * tanh_val) / temperature
    return d / temperature


def _make_inputs(case):
    """按上游 backward 的输入契约构造 hidden/weight/labels/梯度及 forward 中间量."""
    dt, vc = case["dtype"], case["vocab_size"]
    nt, hd, reduction = case["num_tokens"], case["hidden_size"], case["reduction"]
    hidden = torch.randn(nt, hd, device=DEVICE, dtype=dt)
    weight = torch.randn(vc, hd, device=DEVICE, dtype=dt) * 0.05
    labels = torch.randint(0, vc, (nt,), device=DEVICE)
    bias = torch.randn(vc, device=DEVICE, dtype=torch.float32) * 0.1 if case["bias"] else None
    dentropy = torch.randn(nt, device=DEVICE)
    dlogprobs = torch.randn(nt, device=DEVICE) if reduction == 0 else torch.randn((), device=DEVICE)
    stats = _forward_stats(hidden, weight, bias, case["softcap"], case["temperature"])
    return hidden, weight, labels, bias, dentropy, dlogprobs, stats


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(num_tokens=5, hidden_size=128, vocab_size=300, split_size=128, dtype=torch.float32,
                          reduction=0, bias=False, softcap=None, temperature=1.0), id="fp32_3_splits_tail_none"),
        pytest.param(dict(num_tokens=37, hidden_size=128, vocab_size=256, split_size=256, dtype=torch.bfloat16,
                          reduction=1, bias=True, softcap=None, temperature=1.0), id="bf16_single_split_bias_grad_sum"),
        pytest.param(dict(num_tokens=3, hidden_size=256, vocab_size=300, split_size=128, dtype=torch.float32,
                          reduction=2, bias=True, softcap=20.0, temperature=0.7), id="fp32_bias_softcap_mean"),
    ],
)
def test_efficient_entropy_backward_kernel_general_d_logits_split_N(case):
    torch.manual_seed(0)
    hidden, weight, labels, bias, dentropy, dlogprobs, (maximum, acc, entropy_b) = _make_inputs(case)
    d_logits, d_bias = _run_split_n(
        hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, case["reduction"],
        case["split_size"], bias, case["softcap"], case["temperature"], compute_bias_grad=True)
    d = _golden_d_logits(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy,
                         case["reduction"], bias, case["softcap"], case["temperature"])
    assert d_logits.shape == d.shape and d_logits.dtype == case["dtype"]
    assert torch.isfinite(d_logits).all()
    rtol, atol = (1e-3, 1e-5) if case["dtype"] == torch.float32 else (2e-2, 1e-5)
    torch.testing.assert_close(d_logits.double(), d, rtol=rtol, atol=atol)
    if d_bias is not None:
        assert torch.isfinite(d_bias).all()
        torch.testing.assert_close(d_bias.double(), d.sum(dim=0), rtol=1e-3, atol=1e-4)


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
    pytest.param(dict(num_tokens=5, hidden_size=128, vocab_size=300, split_size=128, dtype=torch.float32,
                      reduction=0, bias=False, softcap=None, temperature=1.0), id="fp32_3_splits_tail_none"),
    pytest.param(dict(num_tokens=37, hidden_size=128, vocab_size=256, split_size=256, dtype=torch.bfloat16,
                      reduction=1, bias=True, softcap=None, temperature=1.0), id="bf16_single_split_bias_grad_sum"),
    pytest.param(dict(num_tokens=3, hidden_size=256, vocab_size=300, split_size=128, dtype=torch.float32,
                      reduction=2, bias=True, softcap=20.0, temperature=0.7), id="fp32_bias_softcap_mean"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（torch.manual_seed(0)、同 dtype/数值范围）直接建在目标设备上。"""
    torch.manual_seed(0)
    dt, vc = case["dtype"], case["vocab_size"]
    nt, hd, reduction = case["num_tokens"], case["hidden_size"], case["reduction"]
    hidden = torch.randn(nt, hd, device=device, dtype=dt)
    weight = torch.randn(vc, hd, device=device, dtype=dt) * 0.05
    labels = torch.randint(0, vc, (nt,), device=device)
    bias = torch.randn(vc, device=device, dtype=torch.float32) * 0.1 if case["bias"] else None
    dentropy = torch.randn(nt, device=device)
    dlogprobs = torch.randn(nt, device=device) if reduction == 0 else torch.randn((), device=device)
    stats = _forward_stats(hidden, weight, bias, case["softcap"], case["temperature"])
    return hidden, weight, labels, bias, dentropy, dlogprobs, stats


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_efficient_entropy_backward_d_logits_split_N_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _run_split_n。"""
    device = torch.device(DEVICE)
    hidden, weight, labels, bias, dentropy, dlogprobs, (maximum, acc, entropy_b) = _make_perf_inputs(case, device)

    def fn_triton():
        _run_split_n(
            hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, case["reduction"],
            case["split_size"], bias, case["softcap"], case["temperature"], compute_bias_grad=True)

    fn_triton()  # 预热一次（@triton.autotune 调优 + JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, "cuda", torch.device(DEVICE))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
