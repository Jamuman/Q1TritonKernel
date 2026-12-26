# SPDX-License-Identifier: Apache-2.0
"""_group_prefix 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L13
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L13 (commit 59e27f2)
Semantics: 对每个请求计算本轮可池化的完整 group 数 length//R - max(context,0)//R，其中 context = length - (end - start) 为已提交的 carry 长度；请求在本批次无 token 或 context<0 时计 0；Ends 为 count 的包含式前缀和 int32。
Generalization: batch=3/4/5(BLOCK 为 2 的幂向上取整的尾块)、R=3/4/8(含非 2 的幂)、跨 group 的部分 context、context 恰在组边界、空请求(end==start)与负 context。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 启动逻辑逐行取自上游 prepare_groups 的 _group_prefix 调用。int32 元数据输出精确比较。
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
# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L12-L21 -----
@triton.jit(do_not_specialize=["BATCH"])
def _group_prefix(Starts, Lengths, Ends, BATCH, R: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.arange(0, BLOCK)
    start = tl.load(Starts + request, request < BATCH, 0)
    end = tl.load(Starts + request + 1, request < BATCH, 0)
    length = tl.load(Lengths + request, request < BATCH, 0)
    context = length - (end - start)
    live = (request < BATCH) & (end > start) & (context >= 0)
    count = tl.where(live, length // R - tl.maximum(context, 0) // R, 0)
    tl.store(Ends + request, tl.cumsum(count), request < BATCH)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch(starts, lengths, ends, ratio):
    batch = lengths.numel()
    _group_prefix[(1,)](starts, lengths, ends, batch, ratio,
                        triton.next_power_of_2(batch))


def _golden(starts, lengths, ratio):
    context = lengths - (starts[1:] - starts[:-1])
    live = (starts[1:] > starts[:-1]) & (context >= 0)
    floor = lambda x: torch.div(x, ratio, rounding_mode="floor")
    count = torch.where(live, floor(lengths) - floor(torch.clamp_min(context, 0)),
                        torch.zeros_like(lengths))
    return torch.cumsum(count, 0)


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(([0, 5, 13, 18, 26], [5, 10, 9, 8], 4), id="batch4_ratio4"),
        pytest.param(([0, 6, 6, 20], [4, 3, 20], 8),
                     id="batch3_ratio8_negative_context_empty"),
        pytest.param(([0, 3, 9, 9, 17, 24], [3, 9, 4, 16, 7], 3),
                     id="batch5_ratio3_boundary"),
    ],
)
def test_group_prefix(case):
    starts, lengths, ratio = case
    starts = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    lengths = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
    ends = torch.empty(lengths.numel(), dtype=torch.int32, device=DEVICE)
    _launch(starts, lengths, ends, ratio)
    torch.cuda.synchronize(DEVICE)
    expected = _golden(starts.cpu(), lengths.cpu(), ratio)
    assert ends.shape == expected.shape and ends.dtype == torch.int32
    torch.testing.assert_close(ends.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
