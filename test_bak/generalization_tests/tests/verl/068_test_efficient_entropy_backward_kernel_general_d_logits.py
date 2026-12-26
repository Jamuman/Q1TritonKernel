# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_backward_kernel_general_d_logits 的泛化性精度测试。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1384
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1384 (commit 0e2a5c6)
Semantics: 融合 linear cross entropy 反向的 d_logits 子步骤（d_logits 按 hidden.dtype 输出）：logits = hidden @ weight.T (+bias)，可选 softcap tanh(logits / softcap) * softcap，再乘 1 / temperature；p = exp(logits - maximum) / accu；d_logits = -d_entropy * p * (logits - entropy_b) + sum_q d_lp_q * (onehot(label_q) - p)，再乘 1 / temperature（softcap 时乘 (1 - tanh^2) / temperature）；reduction 0/1/2 对应 d_lp 为逐 token、topk 向量 / 标量 / 标量除以 num_tokens；COMPUTE_BIAS_GRAD 时按列求和 atomically 累加到 fp32 d_bias。label 与 vocab id + rank * vocab_size 比较（TP 分片）。
Generalization: tokens 5/1/130（两个 M 块）、hidden 128/256、vocab 160/128/256、bf16/fp16、有/无 bias 及 bias 梯度、softcap 有/无、topk 1/3、reduction mean/none/sum、rank 0/1、temperature 1.0/0.5/1.7；d_logits 与 d_bias 分别与纯 torch golden 比较。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: launcher 照搬上游 _Total_Separate 分支；固定 USE_TMA=False（非 TMA 路径，BLOCK_SIZE_K=32 与上游 _select_block_size_k 非 TMA 返回值一致；TMA 设备侧描述符需 Hopper+ 与全局 allocator，未覆盖）；autotune 仅 1 个配置保持不变（reset_to_zero=d_bias_ptr）。softcap 分支依赖 triton.language.extra.cuda.libdevice（CUDA 专用，与设备要求一致）。容差：d_logits 在 fp32 中计算后按输出 dtype 舍入，golden 做相同舍入，用 (1e-2, 1e-5) 覆盖舍入边界处 1 ulp 差异；d_bias 为 fp32 列和，用 (1e-4, 1e-5)。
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


# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1413-L1608 -----
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size", "HAS_BIAS", "COMPUTE_BIAS_GRAD", "HAS_SOFTCAP"],
    reset_to_zero=["d_bias_ptr"],
)
@triton.jit
def efficient_entropy_backward_kernel_general_d_logits(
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
    HAS_BIAS: tl.constexpr = False,
    COMPUTE_BIAS_GRAD: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
):
    """
    backward d_logits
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

    labels_ptrs = labels_ptr + offs_am * stride_labels
    labels = tl.load(labels_ptrs, mask=offs_am < num_tokens, other=0)

    logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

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
        # weight_ptrs = weight_ptr + (offs_k[:, None] * stride_weight_k + offs_bn[None, :] * stride_weight_n)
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

    # store d_logits
    valid_mn = (offs_am[:, None] < num_tokens) & (offs_bn[None, :] < vocab_size)
    d_logits_ptrs = d_logits_ptr + offs_am[:, None] * stride_d_logits_m + offs_bn[None, :] * stride_d_logits_n
    tl.store(
        d_logits_ptrs,
        d_logits,  # will be implicitly converted to d_logits_ptrs.dtype.element_ty
        mask=valid_mn,
    )

    if COMPUTE_BIAS_GRAD:
        _d_bias = tl.sum(tl.where(valid_mn, d_logits, 0.0), axis=0)
        tl.atomic_add(d_bias_ptr + offs_bn, _d_bias, mask=offs_bn < vocab_size)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（照搬上游 efficient_entropy_backward 的 _Total_Separate 分支，固定非 TMA 路径）=====
def _launch_d_logits(hidden, weight, labels, bias, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, d_logits, d_bias, rcp_t, softcap, rank, topk):
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]
    has_bias, need_bias_grad, has_softcap = bias is not None, d_bias is not None, softcap is not None
    softcap_val = float(softcap) if has_softcap else 0.0
    inv_softcap_val = (1.0 / softcap_val) if has_softcap else 0.0
    bias_arg = bias if has_bias else hidden
    d_bias_arg = d_bias if need_bias_grad else torch.empty((1,), dtype=torch.float32, device=hidden.device)

    def grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * triton.cdiv(vocab_size, meta["BLOCK_SIZE_N"]),)

    efficient_entropy_backward_kernel_general_d_logits[grid](
        num_tokens, hidden_size, vocab_size, rank,
        hidden, hidden.stride(0), hidden.stride(1),
        weight, weight.stride(0), weight.stride(1),
        labels, labels.stride(0),
        bias_arg,
        maximum, maximum.stride(0),
        accu, accu.stride(0),
        d_entropy, d_entropy.stride(0),
        d_logprobs, d_logprobs.stride(0) if reduction == 0 else 0,
        reduction,
        entropy_b, entropy_b.stride(0),
        d_logits, d_logits.stride(0), d_logits.stride(1),
        d_bias_arg,
        rcp_t, softcap_val, inv_softcap_val,
        BLOCK_SIZE_K=32,  # non-TMA value returned by upstream _select_block_size_k
        USE_TMA=False,
        TOPK=topk,
        HAS_BIAS=has_bias,
        COMPUTE_BIAS_GRAD=need_bias_grad,
        HAS_SOFTCAP=has_softcap,
    )


# ===== PyTorch golden reference =====
def _golden_d_logits(hidden, weight, labels, bias, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, rcp_t, softcap, rank):
    vocab_size = weight.shape[0]
    logits = hidden.float() @ weight.float().T
    if bias is not None:
        logits = logits + bias
    tanh_val = None
    if softcap is None:
        logits = logits * rcp_t
    else:
        tanh_val = torch.tanh(logits / softcap)
        logits = tanh_val * (softcap * rcp_t)
    probs = torch.exp(logits - maximum[:, None]) / accu[:, None]
    d = d_entropy[:, None] * (-probs) * (logits - entropy_b[:, None])
    labels_2d = labels[:, None] if labels.dim() == 1 else labels
    ids = torch.arange(vocab_size, device=hidden.device) + rank * vocab_size
    for q in range(labels_2d.shape[1]):
        if reduction == 0:
            grad = d_logprobs[:, q] if d_logprobs.dim() == 2 else d_logprobs
        else:
            grad = (d_logprobs / (labels.shape[0] if reduction == 2 else 1)).reshape(1)
        d = d + grad[:, None] * ((ids[None, :] == labels_2d[:, q, None]).float() - probs)
    if tanh_val is None:
        d = d * rcp_t
    else:
        d = d * ((1.0 - tanh_val * tanh_val) * rcp_t)
    return d, d.sum(dim=0)  # d_logits (before output rounding) and d_bias = column sums


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=35)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(tokens=5, hidden=128, vocab=160, dtype=torch.bfloat16, bias=True, bias_grad=True, softcap=None, reduction=2, rank=0, temperature=1.0, topk=1), id="bf16_bias_grad_mean"),
        pytest.param(dict(tokens=1, hidden=256, vocab=128, dtype=torch.float16, bias=False, bias_grad=False, softcap=20.0, reduction=0, rank=0, temperature=0.5, topk=3), id="fp16_softcap_none_topk3"),
        pytest.param(dict(tokens=130, hidden=128, vocab=256, dtype=torch.bfloat16, bias=False, bias_grad=False, softcap=None, reduction=1, rank=1, temperature=1.7, topk=1), id="bf16_sum_tp_rank1_two_m_blocks"),
    ],
)
def test_efficient_entropy_backward_kernel_general_d_logits(case):
    tokens, hidden_size, vocab_size, topk = case["tokens"], case["hidden"], case["vocab"], case["topk"]
    rank, reduction, rcp_t = case["rank"], case["reduction"], 1.0 / case["temperature"]
    gen = torch.Generator(device=DEVICE).manual_seed(6800 + tokens + topk)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=DEVICE, dtype=torch.float32)

    hidden = randn(tokens, hidden_size).to(case["dtype"])
    weight = (randn(vocab_size, hidden_size) / hidden_size ** 0.5).to(case["dtype"])  # logits ~ N(0, 1)
    labels = torch.randint(rank * vocab_size, (rank + 1) * vocab_size, (tokens, topk), generator=gen, device=DEVICE)
    labels = labels[:, 0].contiguous() if topk == 1 else labels
    bias = randn(vocab_size) * 0.5 if case["bias"] else None
    d_bias = torch.zeros((vocab_size,), device=DEVICE) if case["bias_grad"] else None
    # forward stats consistent with (bias, softcap, temperature): maximum / accu = sum(exp(x - max)) / entropy_b = sum(p * x)
    logits = hidden.float() @ weight.float().T
    if bias is not None:
        logits = logits + bias
    logits = torch.tanh(logits / case["softcap"]) * case["softcap"] if case["softcap"] is not None else logits
    logits = logits * rcp_t
    exp_scaled = torch.exp(logits - logits.max(dim=1, keepdim=True).values)
    maximum, accu = logits.max(dim=1).values, exp_scaled.sum(dim=1)
    entropy_b = (exp_scaled * logits).sum(dim=1) / accu
    # gradient magnitudes scaled so that d_logits entries are O(0.1) and the tolerances stay meaningful
    d_entropy = randn(tokens) * 16.0
    d_logprobs = randn(tokens, topk) * 16.0 if reduction == 0 else randn(()) * 16.0 * (tokens if reduction == 2 else 1)
    if reduction == 0 and topk == 1:
        d_logprobs = d_logprobs.reshape(tokens)
    d_logits = torch.empty((tokens, vocab_size), device=DEVICE, dtype=case["dtype"])
    _launch_d_logits(hidden, weight, labels, bias, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, d_logits, d_bias, rcp_t, case["softcap"], rank, topk)
    torch.cuda.synchronize()
    ref, ref_d_bias = _golden_d_logits(hidden, weight, labels, bias, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, rcp_t, case["softcap"], rank)
    assert d_logits.shape == (tokens, vocab_size) and d_logits.dtype == case["dtype"]
    assert torch.isfinite(d_logits).all()
    # fp32 d_logits rounded to the output dtype on store: allow 1 ulp differences at rounding boundaries
    torch.testing.assert_close(d_logits.float(), ref.to(case["dtype"]).float(), rtol=1e-2, atol=1e-5)
    if d_bias is not None:
        assert d_bias.shape == (vocab_size,) and d_bias.dtype == torch.float32
        assert torch.isfinite(d_bias).all()
        torch.testing.assert_close(d_bias, ref_d_bias, rtol=1e-4, atol=1e-5)
