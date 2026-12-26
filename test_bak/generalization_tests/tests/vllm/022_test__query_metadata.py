# SPDX-License-Identifier: Apache-2.0
"""_query_metadata 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L118
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L118 (commit 59e27f2)
Semantics: 每个 query token 按 Starts 二分查找所属请求，输出 owner(int32)、logical=max(context,0)+token-start(int64)、upper=logical//R(请求 live 否则 0，int32)、score_lengths=max(upper,1)([tokens,1] int32)、live(bool)，并把该请求的 pool_table 行按列分块拷贝到 token_table[tokens, cols]。
Generalization: tokens=5/64/70(单块、整块、尾块)、batch=3/4/5、R=2/3/4、pool_table 列数 3/8/100(64 列分块循环一次与两次)、空请求与负 context 的非 live 分支。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 启动逻辑逐行取自上游 prepare_groups 的 _query_metadata 调用(SEARCH_STEPS=(batch+1).bit_length())。元数据/索引输出精确比较。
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
# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L117-L165 -----
@triton.jit(do_not_specialize=["BATCH", "TOKENS"])
def _query_metadata(
    Starts,
    Lengths,
    Table,
    Owner,
    Logical,
    Upper,
    ScoreLengths,
    TokenTable,
    Live,
    BATCH,
    TOKENS,
    TABLE_ROW,
    TABLE_COLS,
    SEARCH_STEPS: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), BATCH, tl.int32)
    for _ in range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        end = tl.load(Starts + mid + 1, mid < BATCH, 2147483647)
        left = token < end
        hi = tl.where(left, mid, hi)
        lo = tl.where(left, lo, mid + 1)
    request = tl.minimum(lo, BATCH - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = length - (end - start)
    live = (lo < BATCH) & (end > start) & (context >= 0)
    logical = tl.maximum(context, 0).to(tl.int64) + token - start
    upper = tl.where(live, logical // R, 0)
    valid = token < TOKENS
    tl.store(Owner + token, request, valid)
    tl.store(Logical + token, logical, valid)
    tl.store(Upper + token, upper, valid)
    tl.store(ScoreLengths + token, tl.maximum(upper, 1), valid)
    tl.store(Live + token, live, valid)
    source = Table + request.to(tl.int64)[:, None] * TABLE_ROW
    target = TokenTable + token.to(tl.int64)[:, None] * TABLE_COLS
    for begin in range(0, TABLE_COLS, COLS):
        column = begin + tl.arange(0, COLS)[None, :]
        mask = valid[:, None] & (column < TABLE_COLS)
        tl.store(target + column, tl.load(source + column, mask, 0), mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch(starts, lengths, pool_table, ratio, tokens):
    batch = lengths.numel()
    owner = torch.empty(tokens, dtype=torch.int32, device=pool_table.device)
    logical = torch.empty(tokens, dtype=torch.int64, device=pool_table.device)
    upper = torch.empty(tokens, dtype=torch.int32, device=pool_table.device)
    score_lengths = torch.empty((tokens, 1), dtype=torch.int32,
                                device=pool_table.device)
    token_table = torch.empty((tokens, pool_table.shape[1]),
                              dtype=pool_table.dtype, device=pool_table.device)
    token_live = torch.empty(tokens, dtype=torch.bool, device=pool_table.device)
    _query_metadata[(triton.cdiv(tokens, 64),)](
        starts, lengths, pool_table, owner, logical, upper, score_lengths,
        token_table, token_live,
        batch, tokens, pool_table.stride(0), pool_table.shape[1],
        (batch + 1).bit_length(), ratio, 64, 64,
    )
    return owner, logical, upper, score_lengths, token_table, token_live


def _golden(starts, lengths, pool_table, ratio, tokens):
    batch = lengths.numel()
    token = torch.arange(tokens)
    found = (token[:, None] >= starts[None, 1:]).sum(1)
    request = torch.minimum(found, torch.tensor(batch - 1))
    start, end, length = starts[request], starts[request + 1], lengths[request]
    context = length - (end - start)
    live = (found < batch) & (end > start) & (context >= 0)
    logical = torch.clamp_min(context, 0).to(torch.int64) + token - start
    upper = torch.where(live, torch.div(logical, ratio, rounding_mode="floor"), 0)
    return (request.to(torch.int32), logical, upper.to(torch.int32),
            torch.clamp_min(upper, 1).to(torch.int32)[:, None], pool_table[request],
            live)


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(([0, 5, 20, 20, 70], [8, 17, 3, 50], 4, 8, 1), id="batch4_cols8_tail_block"),
        pytest.param(([0, 2, 4, 5], [3, 2, 0], 3, 3, 2), id="batch3_cols3_negative_context"),
        pytest.param(([0, 7, 30, 30, 48, 64], [9, 24, 5, 20, 16], 2, 100, 3), id="batch5_cols100_two_chunks"),
    ],
)
def test_query_metadata(case):
    starts, lengths, ratio, cols, seed = case
    tokens = starts[-1]
    starts = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    lengths = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
    pool_table = torch.randint(0, 64, (lengths.numel(), cols), dtype=torch.int32,
                               device=DEVICE)
    outputs = _launch(starts, lengths, pool_table, ratio, tokens)
    torch.cuda.synchronize(DEVICE)
    expected = _golden(starts.cpu(), lengths.cpu(), pool_table.cpu(), ratio,
                       tokens)
    assert outputs[0].shape == (tokens,) and outputs[0].dtype == torch.int32
    assert outputs[1].dtype == torch.int64 and outputs[2].dtype == torch.int32
    assert outputs[3].shape == (tokens, 1) and outputs[3].dtype == torch.int32
    assert outputs[4].shape == (tokens, cols) and outputs[4].dtype == torch.int32
    assert outputs[5].shape == (tokens,) and outputs[5].dtype == torch.bool
    for actual, want in zip(outputs, expected):
        torch.testing.assert_close(actual.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
