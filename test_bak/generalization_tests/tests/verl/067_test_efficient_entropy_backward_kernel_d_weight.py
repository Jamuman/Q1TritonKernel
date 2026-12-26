# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_backward_kernel_d_weight 的泛化性精度测试。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1263
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1263 (commit 0e2a5c6)
Semantics: 融合 linear cross entropy 反向的 weight 梯度子步骤：logits = hidden @ weight.T / temperature（fp32 累加），p = exp(logits - maximum) / accu，d_logits = -d_lp * (p - onehot(label)) - d_entropy * p * (logits - entropy_b)，再乘 1 / temperature；d_weight = d_logits.T @ hidden（d_logits 先舍入到 d_weight dtype）。reduction 0/1/2 对应 d_lp 为逐 token 向量 / 标量 / 标量除以 num_tokens；label 与 vocab id + rank * vocab_size 比较（TP 分片）。
Generalization: tokens 5/1/33（含尾行与单 token）、hidden 128/256（1 或 2 个 K 块）、vocab 160/128/256（含尾列）、bf16/fp16、reduction none/mean/sum、rank 0/1、temperature 1.0/0.7/1.3；输出 d_weight 与纯 torch golden 比较。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 本 commit 的上游 launcher 未调用该 kernel（文件内保留的独立 d_weight 实现），grid 按签名构造为 cdiv(V, BLOCK_N) * cdiv(H, BLOCK_K)，其余参数照其他反向 kernel 的 launcher 约定传入；autotune 仅 1 个配置保持不变。d_weight dtype 与 hidden 相同（kernel 把 d_logits 转成 d_weight dtype 后与 hidden 做 dot）。golden 对 d_logits 做相同的 dtype 舍入，容差 bf16 (2e-2, 1e-3)、fp16 (1e-2, 5e-4) 用于覆盖舍入边界处 1 ulp 差异及多 token 求和的抵消。USE_TMA 不适用于该 kernel。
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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L1293-L1409 -----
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
def efficient_entropy_backward_kernel_d_weight(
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
    d_weight_ptr,
    stride_d_weight_n: tl.int64,
    stride_d_weight_k,
    rcp_temperature: tl.float32,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(vocab_size, BLOCK_SIZE_N)
    pid_n = pid % num_pid_n
    pid_k = pid // num_pid_n

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    result_offs_k = pid_k * BLOCK_SIZE_K + offs_k

    d_weight = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_K), dtype=tl.float32)
    for m in range(0, tl.cdiv(num_tokens, BLOCK_SIZE_M)):
        offs_m = m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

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

        hidden_ptrs = hidden_ptr + (offs_m[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        weight_ptrs = weight_ptr + (offs_n[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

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

        logits *= rcp_temperature

        exp_logits = tl.exp(logits - maximum[:, None])

        mask = (offs_n + rank * vocab_size)[None, :] == labels[:, None]
        d_logits = d_logprobs[:, None] * (exp_logits * accu_rcp[:, None] - mask)
        d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

        d_logits *= rcp_temperature

        hidden_ptrs = hidden_ptr + (offs_m[:, None] * stride_hidden_m + result_offs_k[None, :] * stride_hidden_k)
        _hidden = tl.load(
            hidden_ptrs, mask=(result_offs_k[None, :] < hidden_size) & (offs_m[:, None] < num_tokens), other=0.0
        )
        d_weight = tl.dot(d_logits.to(d_weight_ptr.dtype.element_ty).trans(), _hidden, d_weight)

    # write back
    tl.store(
        d_weight_ptr + offs_n[:, None] * stride_d_weight_n + result_offs_k[None, :] * stride_d_weight_k,
        d_weight,
        mask=(offs_n[:, None] < vocab_size) & (result_offs_k[None, :] < hidden_size),
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（本 commit 上游 launcher 未调用该 kernel，按签名构造 grid：pid_n = pid % num_pid_n，pid_k = pid // num_pid_n）=====
def _launch_d_weight(hidden, weight, labels, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, rcp_t, rank, d_weight):
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]

    def grid(meta):
        return (triton.cdiv(vocab_size, meta["BLOCK_SIZE_N"]) * triton.cdiv(hidden_size, meta["BLOCK_SIZE_K"]),)

    efficient_entropy_backward_kernel_d_weight[grid](
        num_tokens, hidden_size, vocab_size, rank,
        hidden, hidden.stride(0), hidden.stride(1),
        weight, weight.stride(0), weight.stride(1),
        labels, labels.stride(0),
        maximum, maximum.stride(0),
        accu, accu.stride(0),
        d_entropy, d_entropy.stride(0),
        d_logprobs, d_logprobs.stride(0) if reduction == 0 else 0,
        reduction,
        entropy_b, entropy_b.stride(0),
        d_weight, d_weight.stride(0), d_weight.stride(1),
        rcp_t,
    )


# ===== PyTorch golden reference =====
def _golden_d_weight(hidden, weight, labels, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, rcp_t, rank):
    """d_weight = d_logits.T @ hidden, d_logits = -d_lp * (p - onehot) - d_entropy * p * (logits - entropy_b)."""
    vocab_size = weight.shape[0]
    logits = (hidden.float() @ weight.float().T) * rcp_t
    probs = torch.exp(logits - maximum[:, None]) / accu[:, None]
    ids = torch.arange(vocab_size, device=hidden.device) + rank * vocab_size
    onehot = (ids[None, :] == labels[:, None]).float()
    if reduction == 0:
        d_lp = -d_logprobs
    elif reduction == 1:
        d_lp = torch.full_like(accu, -d_logprobs.item())
    else:
        d_lp = torch.full_like(accu, -d_logprobs.item() / hidden.shape[0])
    d_logits = d_lp[:, None] * (probs - onehot) + d_entropy[:, None] * (-probs) * (logits - entropy_b[:, None])
    d_logits = (d_logits * rcp_t).to(hidden.dtype)  # kernel casts d_logits to the d_weight dtype before the dot
    return d_logits.T.float() @ hidden.float()


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=30)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(tokens=5, hidden=128, vocab=160, dtype=torch.bfloat16, reduction=0, rank=0, temperature=1.0), id="bf16_none_tail"),
        pytest.param(dict(tokens=1, hidden=256, vocab=128, dtype=torch.float16, reduction=2, rank=0, temperature=0.7), id="fp16_mean_one_token"),
        pytest.param(dict(tokens=33, hidden=128, vocab=256, dtype=torch.bfloat16, reduction=1, rank=1, temperature=1.3), id="bf16_sum_tp_rank1"),
    ],
)
def test_efficient_entropy_backward_kernel_d_weight(case):
    tokens, hidden_size, vocab_size = case["tokens"], case["hidden"], case["vocab"]
    rank, reduction, rcp_t = case["rank"], case["reduction"], 1.0 / case["temperature"]
    gen = torch.Generator(device=DEVICE).manual_seed(6700 + tokens + vocab_size)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=DEVICE, dtype=torch.float32)

    hidden = randn(tokens, hidden_size).to(case["dtype"])
    weight = randn(vocab_size, hidden_size).to(case["dtype"])
    labels = torch.randint(rank * vocab_size, (rank + 1) * vocab_size, (tokens,), generator=gen, device=DEVICE)
    # forward stats consumed by the backward: maximum = max(x), accu = sum(exp(x - max)), entropy_b = sum(p * x)
    logits = hidden.float() @ weight.float().T * rcp_t
    exp_scaled = torch.exp(logits - logits.max(dim=1, keepdim=True).values)
    maximum, accu = logits.max(dim=1).values, exp_scaled.sum(dim=1)
    entropy_b = (exp_scaled * logits).sum(dim=1) / accu
    # gradient magnitudes scaled so that d_weight entries are O(0.1-1) and the tolerances stay meaningful
    d_entropy = randn(tokens) * 16.0
    d_logprobs = randn(tokens) * 16.0 if reduction == 0 else randn(()) * 16.0 * tokens
    d_weight = torch.empty_like(weight)
    _launch_d_weight(hidden, weight, labels, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, rcp_t, rank, d_weight)
    torch.cuda.synchronize()
    ref = _golden_d_weight(hidden, weight, labels, maximum, accu, d_entropy, d_logprobs, reduction, entropy_b, rcp_t, rank)
    assert d_weight.shape == (vocab_size, hidden_size) and d_weight.dtype == case["dtype"]
    assert torch.isfinite(d_weight).all()
    # d_logits is rounded to the output dtype before the final dot: allow 1-2 ulp differences at rounding boundaries
    rtol, atol = (1e-2, 5e-4) if case["dtype"] == torch.float16 else (2e-2, 1e-3)
    torch.testing.assert_close(d_weight.float(), ref, rtol=rtol, atol=atol)
