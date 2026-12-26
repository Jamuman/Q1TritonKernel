# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_backward_kernel_general_mainloop_MN 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L889
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L889 (commit 0e2a5c6)
上游参考: test_npu/upstream/verl__test_linear_cross_entropy_on_gpu.py
  （verl 上游测试移植；其中用例经 q1kernels.verl.workers.kernel.linear_cross_entropy.linear_cross_entropy
  的封装入口覆盖整条 LCE 前向/反向链路、且走 NPU 版 lce_asc.py 后端，无法拆成本 CUDA kernel
  (lce_cuda.py) 的单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/verl/064_test_efficient_entropy_backward_kernel_general_mainloop_MN.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Backward mainloop of the fused linear cross entropy (BackwardEnum._Total_Fuse_MN): recomputes logits = hidden @ weight.T (+ bias, softcap, temperature), p = exp(l - maximum) / acc, d_logits = d_entropy * (-p) * (l - entropy_b) + (-d_logprobs) * (p - onehot(label)) scaled by the temperature/softcap chain rule, then fuses d_hidden = d_logits @ weight, d_weight = d_logits.T @ hidden (fp32, atomic accumulation) and optional d_bias = column sum of d_logits. Requires fp32 d_hidden / d_weight.
Generalization: 3 variants: fp32 with M/N tails and reduction none (per-token dlogprobs); bf16 inputs with fp32 gradients, bias + bias grad and reduction sum (scalar dlogprobs); fp32 with bias + softcap, temperature 0.7 and reduction mean (hidden 128/256, vocab 128..300).
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: The upstream autotune search space (3 configs) is reduced to its first config (BLOCK 128x128x32, GROUP_SIZE_M 16, num_stages 3, num_warps 8); key and reset_to_zero unchanged. USE_TMA=False (non-TMA path). Forward statistics (maximum, acc, entropy_b) are recomputed in torch following the forward contract. fp32 tolerance rtol=1e-3 (instead of 1e-4) because tl.dot on fp32 inputs may use TF32 on NVIDIA GPUs. Not run locally: no accelerator on this machine.
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_efficient_entropy_backward_mainloop_MN_performance，参数化与精度用例完全一致
  （同一 _CASES 列表：同参数、同数量、同顺序，3 组）；输入按精度用例的构造方式
  （torch.manual_seed(0) + _make_inputs：同 seed/dtype/数值范围，张量直接建在目标设备 DEVICE 上），
  fn_triton 只调用 _run_mn launcher（不含 golden/断言），热身一次（autotune）后统一交给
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


# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L908-L1163 -----
# (dropped L915-L924)
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size", "USE_TMA", "TOPK", "HAS_BIAS", "COMPUTE_BIAS_GRAD", "HAS_SOFTCAP"],
    reset_to_zero=["d_hidden_ptr", "d_weight_ptr", "d_bias_ptr"],
)
@triton.jit
def efficient_entropy_backward_kernel_general_mainloop_MN(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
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
    d_hidden_ptr,
    stride_d_hidden_m: tl.int64,
    stride_d_hidden_k,
    d_weight_ptr,
    stride_d_weight_n: tl.int64,
    stride_d_weight_k,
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
    HAS_BIAS: tl.constexpr = False,
    COMPUTE_BIAS_GRAD: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
):
    """
    backward mainloop, where d_logits & d_hidden & d_weight are fused
    """
    # block swizzling
    # pid = tl.program_id(axis=0)
    # num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    # pid_m = pid % num_pid_m
    # pid_n = pid // num_pid_m

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(vocab_size, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    start_offs_bn = pid_n * BLOCK_SIZE_N
    offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)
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

    maximum_ptrs = maximum_ptr + offs_am * stride_maximum
    maximum = tl.load(maximum_ptrs, mask=offs_am < num_tokens, other=0.0)
    accu_ptrs = accu_ptr + offs_am * stride_accu
    accu = tl.load(accu_ptrs, mask=offs_am < num_tokens, other=1e-6)  # epsilon to avoid division by zero
    accu_rcp = tl.fdiv(1.0, accu)

    d_entropy_ptrs = d_entropy_ptr + offs_am * stride_d_entropy
    d_entropy = tl.load(d_entropy_ptrs, mask=offs_am < num_tokens, other=0.0)
    if reduction == 0:  # none
        d_logprobs_ptrs = d_logprobs_ptr + offs_am * stride_d_logprobs
        d_logprobs = tl.load(d_logprobs_ptrs, mask=offs_am < num_tokens, other=0.0)
    elif reduction == 1:  # sum
        d_logprobs = tl.load(d_logprobs_ptr)
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    else:  # mean
        d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    d_logprobs = -1 * d_logprobs

    entropy_b_ptrs = entropy_b_ptr + offs_am * stride_entropy_b
    entropy_b = tl.load(entropy_b_ptrs, mask=offs_am < num_tokens, other=0.0)

    if not USE_TMA:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        # weight_ptrs = weight_ptr + (offs_k[:, None] * stride_weight_k + offs_bn[None, :] * stride_weight_n)
        weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)
    labels_ptrs = labels_ptr + offs_am * stride_labels
    labels = tl.load(labels_ptrs, mask=offs_am < num_tokens, other=0)

    d_hidden_ptrs = d_hidden_ptr + offs_am[:, None] * stride_d_hidden_m + offs_k[None, :] * stride_d_hidden_k
    # d_weight_ptrs = d_weight_ptr + offs_k[:, None] * stride_d_weight_k + offs_bn[None, :] * stride_d_weight_n
    d_weight_ptrs = d_weight_ptr + offs_bn[:, None] * stride_d_weight_n + offs_k[None, :] * stride_d_weight_k

    logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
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
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_size),
                other=0.0,
            )
            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k

        logits = tl.dot(_hidden, _weight.T, logits)

    if not USE_TMA:
        hidden_ptrs -= hidden_size * stride_hidden_k
        weight_ptrs -= hidden_size * stride_weight_k

    if HAS_BIAS:
        _bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < vocab_size, other=0.0)
        logits += _bias[None, :]

    # apply optional softcap and scale logits by temperature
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
    )

    # apply softcap chain rule and scale d_logits by temperature
    if HAS_SOFTCAP:
        d_logits *= (1.0 - tanh_val * tanh_val) * rcp_temperature
    else:
        d_logits *= rcp_temperature

    valid_mn = (offs_am[:, None] < num_tokens) & (offs_bn[None, :] < vocab_size)
    d_logits = tl.where(valid_mn, d_logits, 0.0)

    if COMPUTE_BIAS_GRAD:
        _d_bias = tl.sum(d_logits, axis=0)
        tl.atomic_add(d_bias_ptr + offs_bn, _d_bias, mask=offs_bn < vocab_size)

    # loop for d_weight & d_hidden
    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        start_offs_k = k * BLOCK_SIZE_K
        if USE_TMA:
            _hidden = hidden_desc.load([start_offs_am, start_offs_k])
        else:
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                other=0.0,
            )
            # _d_weight = tl.dot(tl.trans(_hidden).to(tl.float32), d_logits)
            # tl.atomic_add(d_weight_ptrs,
            #               _d_weight,
            #               mask=(offs_k[:, None] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[None, :] < vocab_size))
        _d_weight = tl.dot(d_logits.trans(), _hidden.to(tl.float32))
        tl.atomic_add(
            d_weight_ptrs,
            _d_weight,
            mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_size),
        )

        if USE_TMA:
            _weight = weight_desc.load([start_offs_bn, start_offs_k])
        else:
            # _weight = tl.load(
            #     weight_ptrs,
            #     mask=(offs_k[:, None] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[None, :] < vocab_size),
            #     other=0.0
            # )
            # _d_hidden = tl.dot(d_logits, tl.trans(_weight).to(tl.float32))
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_size),
                other=0.0,
            )
        _d_hidden = tl.dot(d_logits, _weight.to(tl.float32))
        tl.atomic_add(
            d_hidden_ptrs,
            _d_hidden,
            mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
        )

        if not USE_TMA:
            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k
        d_hidden_ptrs += BLOCK_SIZE_K * stride_d_hidden_k
        d_weight_ptrs += BLOCK_SIZE_K * stride_d_weight_k



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 efficient_entropy_backward 的 _Total_Fuse_MN 分支启动逻辑；USE_TMA=False）=====
def _run_mn(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, reduction,
            bias=None, softcap=None, temperature=1.0, compute_bias_grad=False):
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]
    has_bias, has_softcap = bias is not None, softcap is not None
    softcap_val = float(softcap) if has_softcap else 0.0
    inv_softcap_val = (1.0 / softcap_val) if has_softcap else 0.0
    bias_arg = bias if has_bias else hidden
    need_bias_grad = has_bias and compute_bias_grad
    # _Total_Fuse_MN 要求 d_hidden / d_weight 为 fp32（kernel 以 atomic_add 累加）
    d_hidden = torch.zeros_like(hidden, dtype=torch.float32)
    d_weight = torch.zeros_like(weight, dtype=torch.float32)
    d_bias = torch.zeros((vocab_size,), dtype=torch.float32, device=hidden.device) if need_bias_grad else None
    d_bias_arg = d_bias if need_bias_grad else torch.empty((1,), dtype=torch.float32, device=hidden.device)

    def mainloop_grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * triton.cdiv(vocab_size, meta["BLOCK_SIZE_N"]),)

    efficient_entropy_backward_kernel_general_mainloop_MN[mainloop_grid](
        num_tokens,
        hidden_size,
        vocab_size,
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
        d_hidden,
        d_hidden.stride(0),
        d_hidden.stride(1),
        d_weight,
        d_weight.stride(0),
        d_weight.stride(1),
        d_bias_arg,
        1.0 / temperature,
        softcap_val,
        inv_softcap_val,
        USE_TMA=False,
        TOPK=1,
        HAS_BIAS=has_bias,
        COMPUTE_BIAS_GRAD=need_bias_grad,
        HAS_SOFTCAP=has_softcap,
    )
    torch.cuda.synchronize()
    return d_hidden, d_weight, d_bias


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


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(num_tokens=5, hidden_size=128, vocab_size=300, dtype=torch.float32,
                          reduction=0, bias=False, softcap=None, temperature=1.0), id="fp32_tail_mn_none"),
        pytest.param(dict(num_tokens=37, hidden_size=128, vocab_size=256, dtype=torch.bfloat16,
                          reduction=1, bias=True, softcap=None, temperature=1.0), id="bf16_bias_grad_sum"),
        pytest.param(dict(num_tokens=3, hidden_size=256, vocab_size=128, dtype=torch.float32,
                          reduction=2, bias=True, softcap=20.0, temperature=0.7), id="fp32_bias_softcap_mean"),
    ],
)
def test_efficient_entropy_backward_kernel_general_mainloop_MN(case):
    torch.manual_seed(0)
    hidden, weight, labels, bias, dentropy, dlogprobs, (maximum, acc, entropy_b) = _make_inputs(case)
    d_hidden, d_weight, d_bias = _run_mn(
        hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, case["reduction"],
        bias, case["softcap"], case["temperature"], compute_bias_grad=True)
    d = _golden_d_logits(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy,
                         case["reduction"], bias, case["softcap"], case["temperature"])
    for act, ref in ((d_hidden, d @ weight.double()), (d_weight, d.t() @ hidden.double())):
        assert act.shape == ref.shape and act.dtype == torch.float32
        assert torch.isfinite(act).all()
        torch.testing.assert_close(act.double(), ref, rtol=1e-3, atol=1e-4)
    if d_bias is not None:
        assert d_bias.shape == (weight.shape[0],) and torch.isfinite(d_bias).all()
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
    pytest.param(dict(num_tokens=5, hidden_size=128, vocab_size=300, dtype=torch.float32,
                      reduction=0, bias=False, softcap=None, temperature=1.0), id="fp32_tail_mn_none"),
    pytest.param(dict(num_tokens=37, hidden_size=128, vocab_size=256, dtype=torch.bfloat16,
                      reduction=1, bias=True, softcap=None, temperature=1.0), id="bf16_bias_grad_sum"),
    pytest.param(dict(num_tokens=3, hidden_size=256, vocab_size=128, dtype=torch.float32,
                      reduction=2, bias=True, softcap=20.0, temperature=0.7), id="fp32_bias_softcap_mean"),
]


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_efficient_entropy_backward_mainloop_MN_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _run_mn。"""
    torch.manual_seed(0)
    hidden, weight, labels, bias, dentropy, dlogprobs, (maximum, acc, entropy_b) = _make_inputs(case)
    args = (case["reduction"], bias, case["softcap"], case["temperature"])

    def fn_triton():
        _run_mn(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, *args,
                compute_bias_grad=True)

    fn_triton()  # 预热一次（@triton.autotune 调优 + JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, "cuda", torch.device(DEVICE))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
