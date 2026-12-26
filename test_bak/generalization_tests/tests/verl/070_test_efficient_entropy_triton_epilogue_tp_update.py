# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_triton_epilogue_tp_update 的泛化性精度测试。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L572
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L572 (commit 0e2a5c6)
Semantics: 融合 linear cross entropy 前向 epilogue 的 TP 收尾步骤（在 epilogue_tp 与 all-reduce(SUM) 之后执行）：输入 _logprobs（各 rank 的被选 logit 部分和经 all-reduce(SUM)）、全局 maximum、全局 accumulate = sum(exp(x - max))、未归一化的全局 entropy_b = sum(exp(x - max) * x)；原位把 entropy_b 归一化为 sum(p * x)，输出 entropy = log(accumulate) + maximum - entropy_b；logprobs[m, q] = x[m, label_q] - maximum - log(accumulate)，reduction 0 逐 token 写回 [num_tokens, topk]，1/2 对所有 (m, q) 求和 / 再除以 num_tokens 后 atomic_add 到标量。
Generalization: 模拟 TP world_size 2/1（单进程逐 rank 循环 + torch 求和代替 dist all-reduce）、tokens 5/17/1、topk 1/3（多标签的 _store_selected_logprobs 循环）、reduction none/mean/sum（逐 token 向量输出与标量 atomic 累加）、各 rank logits 尺度不同；fp32 容差 (1e-4, 1e-4)。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: launcher 参数与顺序照搬上游 efficient_entropy_forward 的 tensor-parallel 分支；autotune 仅 1 个配置保持不变。该 kernel 非幂等：原位归一化 entropy_b；reduction none 时上游令 _logprobs = logprobs（同一张量），kernel 把 log p 原位写回该张量（标量输出指针仅用于 sum/mean）。autotune 首次调用可能多次运行 kernel 做基准测试，因此测试先用 clone 的输入做一次预热（填充 autotune 缓存），再对新鲜输入执行被测调用。topk>1 时 _logprobs 与 logprobs 均按 [num_tokens, topk] 连续布局构造（行步长 = topk）。容差为 fp32 默认值。未实跑。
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


# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L583-L627 -----
@triton.autotune(configs=[triton.Config({"BLOCK_SIZE_M": 16})], key=["num_tokens"])
@triton.jit
def efficient_entropy_triton_epilogue_tp_update(
    num_tokens,
    logprobs_ptr,
    stride_logprobs,
    maximum_ptr,
    stride_maximum,
    accumulate_ptr,
    stride_accumulate,
    entropy_b_ptr,
    stride_entropy_b,
    entropy_ptr,
    stride_entropy,
    logprobs_scalar_ptr,
    reduction: int,
    BLOCK_SIZE_M: tl.constexpr,
    TOPK: tl.constexpr = 1,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    maximum = tl.load(maximum_ptr + offs_m * stride_maximum, mask=offs_m < num_tokens)
    accumulate = tl.load(accumulate_ptr + offs_m * stride_accumulate, mask=offs_m < num_tokens)

    entropy_b = tl.load(entropy_b_ptr + offs_m * stride_entropy_b, mask=offs_m < num_tokens)
    entropy_b = tl.fdiv(entropy_b, accumulate)
    tl.store(entropy_b_ptr + offs_m * stride_entropy_b, entropy_b, mask=offs_m < num_tokens)

    log_accu = tl.log(accumulate)
    entropy = log_accu + (maximum - entropy_b)
    tl.store(entropy_ptr + offs_m * stride_entropy, entropy, mask=offs_m < num_tokens)

    _store_selected_logprobs(
        logprobs_ptr,
        stride_logprobs,
        logprobs_scalar_ptr,
        offs_m,
        num_tokens,
        maximum,
        log_accu,
        reduction,
        TOPK,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（照搬上游 efficient_entropy_forward 的 tensor-parallel 分支调用方式）=====
def _launch_tp_update(num_tokens, logprobs_partial, maximum, accumulate, entropy_b, entropy, logprobs, reduction, topk):
    """logprobs_partial: _logprobs after all-reduce(SUM); accumulate / entropy_b: after all-reduce(SUM), entropy_b unnormalized."""
    def grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]),)

    efficient_entropy_triton_epilogue_tp_update[grid](
        num_tokens,
        logprobs_partial, logprobs_partial.stride(0),
        maximum, maximum.stride(0),
        accumulate, accumulate.stride(0),
        entropy_b, entropy_b.stride(0),
        entropy, entropy.stride(0),
        logprobs,
        reduction,
        TOPK=topk,
    )


# ===== PyTorch golden reference =====
def _golden_tp_update(full_logits, labels, maximum, accumulate, entropy_b, reduction):
    """entropy = log(acc) + max - entropy_b / acc; logprobs[m, q] = x[m, label_q] - max - log(acc)."""
    entropy_b_norm = entropy_b / accumulate
    entropy = torch.log(accumulate) + maximum - entropy_b_norm
    logprobs = torch.gather(full_logits, 1, labels) - (maximum + torch.log(accumulate))[:, None]
    if reduction == 1:
        logprobs = logprobs.sum()
    elif reduction == 2:
        logprobs = logprobs.sum() / full_logits.shape[0]
    return entropy, entropy_b_norm, logprobs


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(world=2, tokens=5, vocab=64, topk=1, reduction=0), id="ws2_none_topk1"),
        pytest.param(dict(world=1, tokens=17, vocab=96, topk=3, reduction=2), id="ws1_mean_topk3"),
        pytest.param(dict(world=2, tokens=1, vocab=48, topk=1, reduction=1), id="ws2_sum_one_token"),
    ],
)
def test_efficient_entropy_triton_epilogue_tp_update(case):
    world, tokens, topk, reduction = case["world"], case["tokens"], case["topk"], case["reduction"]
    vocab = case["vocab"]
    gen = torch.Generator(device=DEVICE).manual_seed(7000 + tokens + topk)
    # rank r holds vocab shard r: global vocab id = rank * vocab + local id
    logits = [torch.randn(tokens, vocab, generator=gen, device=DEVICE) * (1.0 + 0.5 * r) for r in range(world)]
    full = torch.cat(logits, dim=1)
    labels = torch.randint(0, world * vocab, (tokens, topk), generator=gen, device=DEVICE)
    maximum = full.max(dim=1).values
    exp_scaled = torch.exp(full - maximum[:, None])
    accumulate, entropy_b = exp_scaled.sum(dim=1), (exp_scaled * full).sum(dim=1)  # entropy_b still unnormalized
    # per-rank selected logprob (0 for ranks not owning the label), summed over ranks == dist.all_reduce(_logprobs, SUM)
    rows = torch.arange(tokens, device=DEVICE)[:, None].expand(tokens, topk)
    partial = torch.zeros((tokens, topk), device=DEVICE)
    for rank in range(world):
        local = labels - rank * vocab
        owned = (local >= 0) & (local < vocab)
        partial = partial + torch.where(owned, logits[rank][rows, local.clamp(0, vocab - 1)], torch.zeros((), device=DEVICE))
    ref_entropy, ref_entropy_b, ref_logprobs = _golden_tp_update(full, labels, maximum, accumulate, entropy_b, reduction)

    def run(logprobs_partial, eb_in):
        # both inputs are updated in place: entropy_b is normalized and, for reduction none, upstream passes
        # the same tensor as _logprobs and logprobs (_logprobs = logprobs) so the logprobs land in it directly
        eb_work = eb_in.clone()
        entropy = torch.empty((tokens,), device=DEVICE)
        logprobs = logprobs_partial if reduction == 0 else torch.zeros((), device=DEVICE)
        _launch_tp_update(tokens, logprobs_partial, maximum, accumulate, eb_work, entropy, logprobs, reduction, topk)
        return eb_work, entropy, logprobs

    run(partial.clone(), entropy_b)  # warm-up on clones: populates the autotune cache before the measured launch
    torch.cuda.synchronize()
    eb_out, entropy, logprobs = run(partial.clone(), entropy_b)
    torch.cuda.synchronize()
    assert entropy.shape == (tokens,) and entropy.dtype == torch.float32 and torch.isfinite(entropy).all()
    assert eb_out.shape == (tokens,) and torch.isfinite(eb_out).all()
    torch.testing.assert_close(eb_out, ref_entropy_b, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(entropy, ref_entropy, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(logprobs, ref_logprobs, rtol=1e-4, atol=1e-4)
