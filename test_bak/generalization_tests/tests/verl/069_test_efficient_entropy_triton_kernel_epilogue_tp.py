# SPDX-License-Identifier: Apache-2.0
"""efficient_entropy_triton_kernel_epilogue_tp 的泛化性精度测试。

Source: https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L496
Local source: upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L496 (commit 0e2a5c6)
Semantics: 融合 linear cross entropy 前向 epilogue 的 TP 分片版（逐 rank 本地合并）：输入 reduced_max（各 rank 的逐 split 最大值经 all-reduce(MAX)）、本 rank 的 original_max / accu / entropy_b 逐 split 部分和（accu = sum(exp(x - local max))，entropy_b = sum(exp(x - local max) * x)）；输出 maximum = 各 split 全局最大值，accumulate = sum_n exp(original_max_n - maximum) * accu_n，entropy_b = sum_n exp(original_max_n - maximum) * entropy_b_n（未归一化，之后由 all-reduce(SUM) 跨 rank 求和）。
Generalization: 模拟 TP world_size 1/2（单进程逐 rank 循环 + torch 求和/取最大代替 dist all-reduce）、tokens 5/17/1（含尾行与两个 M 块）、每 rank vocab 160/195/96、num_splits 3/65/1（尾 split 宽度 32；65 个 split 超过 BLOCK_SIZE_N=64，触发两次循环且第二次仅 1 个有效列）、rank 间 logits 偏移 0/1/3 使各 rank 最大值不同；fp32 容差 (1e-4, 1e-4)，maximum 精确比较。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: launcher 参数与顺序照搬上游 efficient_entropy_forward 的 tensor-parallel 分支；accumulate / entropy_b 使用与上游相同的 [2, num_tokens] 共享缓冲布局；autotune 仅 1 个配置保持不变。容差说明：fp32 多级 exp/求和，按 SKILL 4.4 的 fp32 默认值；entropy_b 可能因正负抵消接近 0，故 atol 取 1e-4。未实跑。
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
# ----- upstream_repos/verl/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py#L507-L580 -----
@triton.autotune(configs=[triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64})], key=["num_tokens", "num_splits"])
@triton.jit
def efficient_entropy_triton_kernel_epilogue_tp(
    num_tokens,
    num_splits,
    reduced_max_ptr,
    stride_reduced_max_m: tl.int64,
    stride_reduced_max_n,
    original_max_ptr,
    stride_original_max_m: tl.int64,
    stride_original_max_n,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n,
    global_max_ptr,
    stride_global_max,
    global_accu_ptr,
    stride_global_accu,
    global_entropy_b_ptr,
    stride_global_entropy_b,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    global_max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    global_accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    global_entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for pid_n in range(0, tl.cdiv(num_splits, BLOCK_SIZE_N)):
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

        _reduced_max = tl.load(
            reduced_max_ptr + offs_m[:, None] * stride_reduced_max_m + offs_n[None, :] * stride_reduced_max_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=-float("inf"),
        )
        _original_max = tl.load(
            original_max_ptr + offs_m[:, None] * stride_original_max_m + offs_n[None, :] * stride_original_max_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=-float("inf"),
        )
        _accu = tl.load(
            accu_ptr + offs_m[:, None] * stride_accu_m + offs_n[None, :] * stride_accu_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=0.0,
        )

        # local reduce-max
        _max_old = global_max
        _local_max = tl.max(_reduced_max, axis=1)
        global_max = tl.maximum(global_max, _local_max)

        # update accumulate
        _coeff = tl.exp(_max_old - global_max)
        _scale = tl.exp(_original_max - global_max[:, None])
        global_accu = _coeff * global_accu + tl.sum(_scale * _accu, axis=1)

        # update entropy_b
        _entropy_b = tl.load(
            entropy_b_ptr + offs_m[:, None] * stride_entropy_b_m + offs_n[None, :] * stride_entropy_b_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=0.0,
        )
        global_entropy_b = _coeff * global_entropy_b + tl.sum(_scale * _entropy_b, axis=1)

    # store
    tl.store(global_max_ptr + offs_m * stride_global_max, global_max, mask=offs_m < num_tokens)
    tl.store(global_accu_ptr + offs_m * stride_global_accu, global_accu, mask=offs_m < num_tokens)
    tl.store(global_entropy_b_ptr + offs_m * stride_global_entropy_b, global_entropy_b, mask=offs_m < num_tokens)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（照搬上游 efficient_entropy_forward 的 tensor-parallel 分支调用方式）=====
def _launch_epilogue_tp(num_tokens, reduced_max, original_max, accu, entropy_b, maximum, accumulate, entropy_b_out):
    """reduced_max: all-reduce(MAX) of _max; original_max / accu / entropy_b: this rank's per-split partials."""
    num_splits = reduced_max.shape[1]

    def grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]),)

    efficient_entropy_triton_kernel_epilogue_tp[grid](
        num_tokens, num_splits,
        reduced_max, reduced_max.stride(0), reduced_max.stride(1),
        original_max, original_max.stride(0), original_max.stride(1),
        accu, accu.stride(0), accu.stride(1),
        entropy_b, entropy_b.stride(0), entropy_b.stride(1),
        maximum, maximum.stride(0),
        accumulate, accumulate.stride(0),
        entropy_b_out, entropy_b_out.stride(0),
    )


# ===== PyTorch golden reference =====
def _partial_stats(logits, split):
    """Per-split partials stored by the forward mainloop: local max, sum(exp(x - local max)), sum(exp(x - local max) * x)."""
    num_splits = triton.cdiv(logits.shape[1], split)
    out = [torch.empty((logits.shape[0], num_splits), device=logits.device) for _ in range(3)]
    for n in range(num_splits):
        chunk = logits[:, n * split:(n + 1) * split]
        local_max = chunk.max(dim=1).values
        exp_scaled = torch.exp(chunk - local_max[:, None])
        out[0][:, n], out[1][:, n], out[2][:, n] = local_max, exp_scaled.sum(dim=1), (exp_scaled * chunk).sum(dim=1)
    return out


def _stats_given_max(logits, maximum):
    """(sum(exp(x - maximum)), sum(exp(x - maximum) * x)) for the given per-token maximum."""
    exp_scaled = torch.exp(logits - maximum[:, None])
    return exp_scaled.sum(dim=1), (exp_scaled * logits).sum(dim=1)


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(world=1, tokens=5, vocab=160, split=64, shift=0.0), id="ws1_tail_split"),
        pytest.param(dict(world=2, tokens=17, vocab=195, split=3, shift=1.0), id="ws2_65_splits_two_m_blocks"),  # num_splits=65 > BLOCK_SIZE_N=64
        pytest.param(dict(world=2, tokens=1, vocab=96, split=96, shift=3.0), id="ws2_single_split_shifted_max"),
    ],
)
def test_efficient_entropy_triton_kernel_epilogue_tp(case):
    world, tokens = case["world"], case["tokens"]
    gen = torch.Generator(device=DEVICE).manual_seed(6900 + tokens)
    # rank r holds vocab shard r; its logits are shifted by r * shift so that per-rank maxima differ
    logits = [torch.randn(tokens, case["vocab"], generator=gen, device=DEVICE) + r * case["shift"] for r in range(world)]
    partials = [_partial_stats(x, case["split"]) for x in logits]
    reduced_max = torch.stack([p[0] for p in partials]).amax(dim=0)  # == dist.all_reduce(_max, MAX)
    full = torch.cat(logits, dim=1)
    global_maximum = full.max(dim=1).values
    accu_and_entropy_b_sum = torch.zeros((2, tokens), device=DEVICE)  # [accumulate, entropy_b] summed over ranks
    for rank in range(world):
        maximum = torch.empty((tokens,), device=DEVICE)
        accu_and_entropy_b = torch.empty((2, tokens), device=DEVICE)  # layout of upstream accumulate_and_entropy_b.view(2, num_tokens)
        accumulate, entropy_b = accu_and_entropy_b[0], accu_and_entropy_b[1]
        _launch_epilogue_tp(tokens, reduced_max, partials[rank][0], partials[rank][1], partials[rank][2], maximum, accumulate, entropy_b)
        torch.cuda.synchronize()
        # the per-rank maximum is the all-rank max of identical fp32 values -> exact
        assert maximum.shape == (tokens,) and torch.equal(maximum, global_maximum)
        assert torch.isfinite(accumulate).all() and torch.isfinite(entropy_b).all()
        ref_accu, ref_entropy_b = _stats_given_max(logits[rank], global_maximum)
        torch.testing.assert_close(accumulate, ref_accu, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(entropy_b, ref_entropy_b, rtol=1e-4, atol=1e-4)
        accu_and_entropy_b_sum = accu_and_entropy_b_sum + accu_and_entropy_b  # == dist.all_reduce(SUM)
    # after the all-reduce(SUM) over ranks the stats equal those of the full-vocab logits
    ref_accu, ref_entropy_b = _stats_given_max(full, global_maximum)
    torch.testing.assert_close(accu_and_entropy_b_sum[0], ref_accu, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(accu_and_entropy_b_sum[1], ref_entropy_b, rtol=1e-4, atol=1e-4)
