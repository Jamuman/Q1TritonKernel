# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_backward_kernel_d_hidden 的泛化性精度测试。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1136
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1136 (commit 0e2a5c6)
Semantics: Backward d_hidden kernel of the fused linear cross entropy (split along M and K): each program owns a [BLOCK_SIZE_M, BLOCK_SIZE_K] tile of d_hidden and loops over the vocabulary, recomputing logits = hidden @ weight.T / temperature, p = exp(l - maximum) / acc, d_logits = (d_entropy * (-p) * (l - entropy_b) + (-d_logprobs) * (p - onehot(label))) / temperature (cast to the weight dtype), and accumulating d_hidden = d_logits @ weight. No bias / softcap support in this kernel.
Generalization: 3 variants: fp32 with M/N tails and reduction none (per-token dlogprobs); bf16 inputs with reduction sum (scalar dlogprobs); fp32 with temperature 0.7 and reduction mean (hidden 128, vocab 128..300).
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: Single upstream autotune config kept. The local source has no Python launcher for this kernel (upstream _Split_Dlogits_M path is not implemented), so a minimal launcher is written from the kernel's pid decomposition (pid_m = pid % num_pid_m, pid_k = pid // num_pid_m). Forward statistics are recomputed in torch. The golden casts d_logits to the weight dtype before the GEMM as the kernel does. fp32 tolerance rtol=1e-3 (TF32 in tl.dot), bf16 rtol=2e-2 / atol=1e-3. Not run locally: no accelerator on this machine.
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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1166-L1290 -----
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size"],
)
@triton.jit
def efficient_entropy_backward_kernel_d_hidden(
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
    rcp_temperature: tl.float32,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    backward d_hidden
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    pid_m = pid % num_pid_m
    pid_k = pid // num_pid_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    result_offs_k = pid_k * BLOCK_SIZE_K + offs_k

    maximum = tl.load(maximum_ptr + offs_m * stride_maximum, mask=offs_m < num_tokens, other=0.0)
    accu = tl.load(accu_ptr + offs_m * stride_accu, mask=offs_m < num_tokens, other=1e-6)
    accu_rcp = tl.fdiv(1.0, accu)
    d_entropy = tl.load(d_entropy_ptr + offs_m * stride_d_entropy, mask=offs_m < num_tokens, other=0.0)
    if reduction == 0:
        d_logprobs = tl.load(d_logprobs_ptr + offs_m * stride_d_logprobs, mask=offs_m < num_tokens, other=0.0)
    elif reduction == 1:
        d_logprobs = tl.load(d_logprobs_ptr)
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    else:
        d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    d_logprobs = -1 * d_logprobs

    entropy_b = tl.load(entropy_b_ptr + offs_m * stride_entropy_b, mask=offs_m < num_tokens, other=0.0)
    labels = tl.load(labels_ptr + offs_m * stride_labels, mask=offs_m < num_tokens, other=0)

    # iterate over vocab_size
    d_hidden = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_K), dtype=tl.float32)
    for n in range(0, tl.cdiv(vocab_size, BLOCK_SIZE_N)):
        offs_n = n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

        hidden_ptrs = hidden_ptr + (offs_m[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        weight_ptrs = weight_ptr + (offs_n[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

        # iterate over hidden_size to get logits
        logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_m[:, None] < num_tokens),
                other=0.0,
            )
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_n[:, None] < vocab_size),
                other=0.0,
            )

            logits = tl.dot(_hidden, _weight.trans(), logits)

            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k

        # scale logits by temperature
        logits *= rcp_temperature

        exp_logits = tl.exp(logits - maximum[:, None])

        mask = (offs_n + rank * vocab_size)[None, :] == labels[:, None]
        d_logits = d_logprobs[:, None] * (exp_logits * accu_rcp[:, None] - mask)
        d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

        # scale d_logits
        d_logits *= rcp_temperature

        # calculate d_hidden
        weight_ptrs = weight_ptr + (offs_n[:, None] * stride_weight_n + result_offs_k[None, :] * stride_weight_k)
        _weight = tl.load(
            weight_ptrs, mask=(result_offs_k[None, :] < hidden_size) & (offs_n[:, None] < vocab_size), other=0.0
        )
        d_hidden = tl.dot(d_logits.to(weight_ptr.dtype.element_ty), _weight, d_hidden)

    # write back
    tl.store(
        d_hidden_ptr + offs_m[:, None] * stride_d_hidden_m + result_offs_k[None, :] * stride_d_hidden_k,
        d_hidden,
        mask=(offs_m[:, None] < num_tokens) & (result_offs_k[None, :] < hidden_size),
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（本地源码无该 kernel 的上游 wrapper：按 kernel 的 pid 分解 pid_m = pid % num_pid_m, pid_k = pid // num_pid_m 构造最小启动逻辑）=====
def _run_d_hidden(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, reduction, temperature=1.0):
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]
    # split along M & K: 每个 program 计算 d_hidden 的一个 [BLOCK_SIZE_M, BLOCK_SIZE_K] 块
    d_hidden = torch.empty_like(hidden)

    def d_hidden_grid(meta):
        return (
            triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * triton.cdiv(hidden_size, meta["BLOCK_SIZE_K"]),
        )

    efficient_entropy_backward_kernel_d_hidden[d_hidden_grid](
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
        1.0 / temperature,
    )
    torch.cuda.synchronize()
    return d_hidden


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _forward_stats(hidden, weight, temperature):
    """torch 复现 forward（该 kernel 无 bias/softcap）：返回与 epilogue 输出契约一致的 (maximum, acc, entropy_b)，fp32."""
    scaled = (hidden.double() @ weight.double().t()) / temperature
    e = torch.exp(scaled - scaled.max(dim=1, keepdim=True).values)
    accu = e.sum(dim=1)
    return scaled.max(dim=1).values.float(), accu.float(), ((scaled * e).sum(dim=1) / accu).float()


def _golden_d_logits(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy, reduction, temperature):
    """d_logits = d_entropy * (-p) * (l - entropy_b) + (-d_logprobs) * (p - onehot(label))，再乘 1/temperature."""
    num_tokens, vocab_size = hidden.shape[0], weight.shape[0]
    scaled = (hidden.double() @ weight.double().t()) / temperature
    probs = torch.exp(scaled - maximum.double()[:, None]) / acc.double()[:, None]
    onehot = (torch.arange(vocab_size, device=hidden.device)[None, :] == labels[:, None]).double()
    if reduction == 0:
        g = -dlogprobs.double()
    else:
        g = (-dlogprobs.double() / (num_tokens if reduction == 2 else 1)).expand(num_tokens)
    d = dentropy.double()[:, None] * (-probs) * (scaled - entropy_b.double()[:, None])
    d = d + g[:, None] * (probs - onehot)
    return d / temperature


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(num_tokens=5, hidden_size=128, vocab_size=300, dtype=torch.float32,
                          reduction=0, temperature=1.0), id="fp32_tail_mn_none"),
        pytest.param(dict(num_tokens=37, hidden_size=128, vocab_size=256, dtype=torch.bfloat16,
                          reduction=1, temperature=1.0), id="bf16_sum"),
        pytest.param(dict(num_tokens=3, hidden_size=128, vocab_size=128, dtype=torch.float32,
                          reduction=2, temperature=0.7), id="fp32_mean_temperature"),
    ],
)
def test_efficient_entropy_backward_kernel_d_hidden(case):
    torch.manual_seed(0)
    dt, vc = case["dtype"], case["vocab_size"]
    nt, hd, reduction = case["num_tokens"], case["hidden_size"], case["reduction"]
    hidden = torch.randn(nt, hd, device=DEVICE, dtype=dt)
    weight = torch.randn(vc, hd, device=DEVICE, dtype=dt) * 0.05
    labels = torch.randint(0, vc, (nt,), device=DEVICE)
    dentropy = torch.randn(nt, device=DEVICE)
    dlogprobs = torch.randn(nt, device=DEVICE) if reduction == 0 else torch.randn((), device=DEVICE)
    maximum, acc, entropy_b = _forward_stats(hidden, weight, case["temperature"])
    act = _run_d_hidden(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy,
                        reduction, case["temperature"])
    d = _golden_d_logits(hidden, weight, labels, maximum, acc, entropy_b, dlogprobs, dentropy,
                         reduction, case["temperature"])
    # kernel 在 GEMM 前把 d_logits 转成 weight 的 dtype
    ref = d.to(weight.dtype).double() @ weight.double()
    assert act.shape == ref.shape and act.dtype == dt
    assert torch.isfinite(act).all()
    rtol, atol = (1e-3, 1e-4) if dt == torch.float32 else (2e-2, 1e-3)
    torch.testing.assert_close(act.double(), ref, rtol=rtol, atol=atol)
