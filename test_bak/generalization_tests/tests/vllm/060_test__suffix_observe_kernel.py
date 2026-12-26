# SPDX-License-Identifier: Apache-2.0
"""_suffix_observe_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L358
Local source: upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L358 (commit 59e27f2)
Semantics: suffix 观测统计：对每个 batch 行，按 last_bucket[req] 与 num_sampled/num_rejected 折算上一次草稿的接受结果——num_accepted=num_sampled-1，位置 i 满足 i<=num_accepted、i<num_accepted+num_rejected、i<num_valid 时被观测：stats[bucket,i,0] 累加 (i<num_accepted)，stats[bucket,i,1] 累加 1（int64 原子加）；bucket<0 或 num_sampled==0 时直接返回；最后把 last_bucket[req] 置 -1。
Generalization: K=3/4/2（K_PO2 不同）；部分拒绝、全部接受、num_verified 被 num_valid 截断；num_sampled=0 与 bucket=-1 的跳过分支；非恒等 idx_mapping；stats 预置非零值验证累加。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 启动参数与上游 propose 一致（grid=(B,)，num_warps=1）。整数统计输出精确比较；last_valid 为只读输入。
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
# ----- upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L357-L393 -----
@triton.jit
def _suffix_observe_kernel(
    idx_mapping_ptr,  # *int32  [B]
    num_sampled_ptr,  # *int32  [B]
    num_rejected_ptr,  # *int32  [B]
    stats_ptr,  # *int64  [2 * _NUM_LEN_BUCKETS, K, 2]
    last_bucket_ptr,  # *int32  [max_num_reqs]
    last_valid_ptr,  # *int32  [max_num_reqs]
    K: tl.constexpr,
    K_PO2: tl.constexpr,
):
    """Fold the target's verdict on each request's last draft into the stats.

    Integer atomics are order-independent, so every TP rank keeps identical
    stats (and therefore identical confidences).
    """
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    bucket = tl.load(last_bucket_ptr + req).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b).to(tl.int64)
    if (bucket < 0) | (num_sampled == 0):
        return
    num_accepted = num_sampled - 1
    num_verified = num_accepted + tl.load(num_rejected_ptr + b).to(tl.int64)
    num_valid = tl.load(last_valid_ptr + req).to(tl.int64)
    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    # Accepted positions plus the first rejected one were observed.
    observed = (
        (k_iota < K)
        & (k_iota <= num_accepted)
        & (k_iota < num_verified)
        & (k_iota < num_valid)
    )
    stat = stats_ptr + (bucket * K + k_iota) * 2
    tl.atomic_add(stat, (k_iota < num_accepted).to(tl.int64), mask=observed)
    tl.atomic_add(stat + 1, tl.full([K_PO2], 1, tl.int64), mask=observed)
    tl.store(last_bucket_ptr + req, -1)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch_observe(idx_mapping, num_sampled, num_rejected, stats, last_bucket, last_valid, k):
    """上游 propose 的启动逻辑：grid=(B,)，num_warps=1。"""
    _suffix_observe_kernel[(idx_mapping.shape[0],)](
        idx_mapping,
        num_sampled,
        num_rejected,
        stats,
        last_bucket,
        last_valid,
        K=k,
        K_PO2=triton.next_power_of_2(k),
        num_warps=1,
    )


def _golden_observe(idx_mapping, num_sampled, num_rejected, stats, last_bucket, last_valid, k):
    stats, last_bucket = stats.clone(), last_bucket.clone()
    for b, req in enumerate(idx_mapping.tolist()):
        bucket, ns = int(last_bucket[req]), int(num_sampled[b])
        if bucket < 0 or ns == 0:
            continue
        num_accepted = ns - 1
        num_verified = num_accepted + int(num_rejected[b])
        for i in range(k):
            if i <= num_accepted and i < num_verified and i < int(last_valid[req]):
                stats[bucket, i, 0] += int(i < num_accepted)
                stats[bucket, i, 1] += 1
        last_bucket[req] = -1
    return stats, last_bucket


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((3, [3, 2, 1], [1, 0, 0], [2, 2, 1], [0, 9, 4]), id="k3_partial_reject"),
        pytest.param((4, [0, 4], [0, 1], [0, 3], [3, -1]), id="k4_skips_zero_sampled_and_neg_bucket"),
        pytest.param((2, [2, 2], [0, 1], [1, 2], [5, 17]), id="k2_clip_by_num_valid"),
    ],
)
def test_suffix_observe_kernel(case):
    k, num_sampled, num_rejected, last_valid, buckets = case
    n_reqs = len(num_sampled)
    gen = torch.Generator().manual_seed(260)
    idx_mapping = torch.arange(n_reqs - 1, -1, -1, dtype=torch.int32)
    stats = torch.randint(0, 7, (18, k, 2), dtype=torch.int64, generator=gen)
    last_bucket = torch.tensor(buckets, dtype=torch.int32)
    last_valid_in = torch.tensor(last_valid, dtype=torch.int32)
    expected_stats, expected_bucket = _golden_observe(
        idx_mapping, num_sampled, num_rejected, stats, last_bucket, last_valid_in, k
    )
    dev = torch.device(DEVICE)
    args = [t.to(dev) for t in (idx_mapping, torch.tensor(num_sampled, dtype=torch.int32),
                                torch.tensor(num_rejected, dtype=torch.int32), stats,
                                last_bucket, last_valid_in)]
    _launch_observe(*args, k)
    _sync()
    assert torch.equal(args[3].cpu(), expected_stats)
    assert torch.equal(args[4].cpu(), expected_bucket)
    assert torch.equal(args[5].cpu(), last_valid_in)  # last_valid 只读
