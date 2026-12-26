# SPDX-License-Identifier: Apache-2.0
"""_expand_groups_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L427
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L427 (commit 59e27f2)
Semantics: 每行取 COUNT 个候选 group 索引(-1 表示无)，升序排序后保留 0<=group<position//RATIO 的项，展开为连续 token 索引 group*RATIO+member 顺序写入，再追加当前未满组(<=position)的尾部 token，其余位置填 -1；logical 为负或 active 为假的行全填 -1。输出 [rows, budget*RATIO+RATIO] int32。
Generalization: RATIO=2/3/4/8、COUNT=2/3/4/8(含非 2 的幂与行距 32 字节的 Indices 布局)、OUT_WIDTH 尾部、含 -1/越界候选、padded 与 inactive 行、position 恰在组边界。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 select_expand_groups 依赖 vLLM 内部 SparseIndexerTopk 产生候选索引；此处按同样的 [rows, count] int32 布局(32 字节行距)直接构造候选索引，仅提取 _expand_groups_kernel 的启动逻辑。索引输出精确比较。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
import random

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
# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L426-L466 -----
@triton.jit(do_not_specialize=["COUNT"])
def _expand_groups_kernel(
    Indices,
    Logical,
    Active,
    Out,
    COUNT,
    INDEX_ROW,
    COUNT_P2: tl.constexpr,
    RATIO: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    OUT_P2: tl.constexpr,
    OUT_ROW,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, COUNT_P2)
    selected = k < COUNT
    index = tl.load(Indices + row * INDEX_ROW + k, selected, -1)
    sentinel: tl.constexpr = 2147483647
    group = tl.sort(tl.where(index >= 0, index, sentinel))

    position = tl.load(Logical + row)
    live = (position >= 0) & tl.load(Active + row).to(tl.int1)
    upper = tl.where(live, position // RATIO, 0)
    valid = live & (group != sentinel) & (group >= 0) & (group < upper)
    member = tl.arange(0, RATIO)
    out = Out + row * OUT_ROW
    destination = tl.cumsum(valid.to(tl.int32), 0) - 1
    tl.store(
        out + destination[:, None] * RATIO + member[None, :],
        group[:, None] * RATIO + member[None, :],
        valid[:, None],
    )
    history = tl.sum(valid.to(tl.int32), 0) * RATIO
    tail = upper * RATIO + member
    tail_valid = live & (tail <= position)
    tail_destination = history + tl.cumsum(tail_valid.to(tl.int32), 0) - 1
    tl.store(out + tail_destination, tail.to(tl.int32), tail_valid)
    filled = history + tl.sum(tail_valid.to(tl.int32), 0)
    column = tl.arange(0, OUT_P2)
    tl.store(out + column, -1, (column >= filled) & (column < OUT_WIDTH))



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch(indices, logical, active, ratio, budget):
    rows, count = indices.shape
    out_width = budget * ratio + ratio
    out = torch.empty((rows, out_width), dtype=torch.int32, device=indices.device)
    _expand_groups_kernel[(rows,)](
        indices,
        logical,
        active,
        out,
        COUNT=count,
        INDEX_ROW=indices.stride(0),
        COUNT_P2=triton.next_power_of_2(count),
        RATIO=ratio,
        OUT_WIDTH=out_width,
        OUT_P2=triton.next_power_of_2(out_width),
        OUT_ROW=out.stride(0),
        num_warps=4,
    )
    return out


def _inputs(rows, count, ratio, seed, dead, padded):
    rng = random.Random(seed)
    logical = torch.tensor([rng.randrange(0, 5 * ratio) for _ in range(rows)],
                           dtype=torch.int64)
    logical[padded] = -1
    active = torch.ones(rows, dtype=torch.bool)
    active[dead] = False
    # 32-byte row pitch, as in the upstream launcher; -1 marks unused slots.
    indices = torch.full((rows, (count + 7) // 8 * 8), -1, dtype=torch.int32)
    for r in range(rows):
        upper = max(int(logical[r]) // ratio, 1)
        candidates = list(range(upper + ratio))
        picked = rng.sample(candidates, min(count, len(candidates)))
        indices[r, :len(picked)] = torch.tensor(picked, dtype=torch.int32)
    return indices.to(DEVICE), logical.to(DEVICE), active.to(DEVICE)


def _golden(indices, logical, active, ratio, out_width):
    rows = indices.shape[0]
    expected = torch.full((rows, out_width), -1, dtype=torch.int32)
    for r in range(rows):
        position = int(logical[r])
        if position < 0 or not bool(active[r]):
            continue
        upper = position // ratio
        groups = sorted(int(v) for v in indices[r].tolist() if 0 <= v < upper)
        filled = [g * ratio + m for g in groups for m in range(ratio)]
        filled += [upper * ratio + m for m in range(ratio)
                   if upper * ratio + m <= position]
        assert len(filled) <= out_width
        expected[r, :len(filled)] = torch.tensor(filled, dtype=torch.int32)
    return expected


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((3, 4, 4, 4, 1, [], []), id="ratio4_count4"),
        pytest.param((5, 8, 2, 6, 2, [1, 4], [3]), id="ratio2_count8_padded_inactive"),
        pytest.param((4, 3, 3, 3, 3, [2], [0]), id="ratio3_count3_nonpow2"),
        pytest.param((2, 2, 8, 2, 4, [], []), id="ratio8_count2_boundary"),
    ],
)
def test_expand_groups_kernel(case):
    rows, count, ratio, budget, seed, dead, padded = case
    indices, logical, active = _inputs(rows, count, ratio, seed, dead, padded)
    out = _launch(indices, logical, active, ratio, budget)
    torch.cuda.synchronize(DEVICE)
    expected = _golden(indices.cpu(), logical.cpu(), active.cpu(), ratio,
                       budget * ratio + ratio)
    assert out.shape == expected.shape and out.dtype == torch.int32
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
