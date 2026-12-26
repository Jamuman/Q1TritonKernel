# SPDX-License-Identifier: Apache-2.0
"""_gather_groups 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L25
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L25 (commit 59e27f2)
Semantics: 每个 slot(程序)按 Ends 二分定位请求，取第 slot-previous 个 group(从 context//R 起)：成员 token < context 的 key 从 Tail ring 缓存读取，其余从当前批次 Keys 读取，写入 FP32 Raw[slot, R, 128]；group 首成员已提交时坐标取 Tail 中保留的位置，否则取当前 Positions；同时输出 request/group/live 元数据，非 live slot 输出 0。
Generalization: R=2/4、group 跨越 context(部分成员来自 Tail、部分来自 Keys)、1-D 与 3 轴 MRoPE positions(int32/int64、非单位 stride)、Keys fp32/bf16 及列/行 stride 布局、空请求、超出 Ends 的非 live 尾部 slot。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 启动逻辑逐行取自上游 prepare_groups 的 _gather_groups 调用；prefix(Ends) 由 torch 按同一公式计算(其 kernel 单独由 020 覆盖)。所有输出为拷贝/索引类，精确比较。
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
# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L24-L114 -----
@triton.jit(do_not_specialize=["BATCH", "TOKENS", "SLOTS", "POS_PLANE"])
def _gather_groups(
    Keys,
    Positions,
    Tail,
    Table,
    Starts,
    Lengths,
    Ends,
    Raw,
    XYZ,
    Requests,
    Groups,
    Live,
    BATCH,
    TOKENS,
    SLOTS,
    R: tl.constexpr,
    RING: tl.constexpr,
    KEY_ROW: tl.constexpr,
    KEY_COL: tl.constexpr,
    POS_PLANE,
    POS_TOKEN: tl.constexpr,
    THREE: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    TAIL_ROW: tl.constexpr,
    TABLE_ROW: tl.constexpr,
):
    slot = tl.program_id(0)
    lo, hi = 0, BATCH
    while lo < hi:
        mid = (lo + hi) // 2
        end_count = tl.load(Ends + mid, mid < BATCH, 2147483647)
        left = slot < end_count
        hi = tl.where(left, mid, hi)
        lo = tl.where(left, lo, mid + 1)
    live = lo < BATCH
    request = tl.minimum(lo, BATCH - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = tl.maximum(length - (end - start), 0)
    previous = tl.load(Ends + request - 1, request > 0, 0)
    group = context // R + slot - previous
    first = group * R
    block = tl.load(Table + request * TABLE_ROW, live, 0).to(tl.int64)
    member = first + tl.arange(0, R)
    channel = tl.arange(0, 128)
    old = member < context
    source = start + member - context
    retained = tl.load(
        Tail
        + block * TAIL_BLOCK
        + (member % RING)[:, None] * TAIL_ROW
        + channel[None, :],
        live & old[:, None],
        0,
    )
    current = tl.load(
        Keys + source[:, None] * KEY_ROW + channel[None, :] * KEY_COL,
        live & ~old[:, None] & (source[:, None] >= 0) & (source[:, None] < TOKENS),
        0,
    )
    tl.store(
        Raw + slot * R * 128 + tl.arange(0, R)[:, None] * 128 + channel[None, :],
        tl.where(old[:, None], retained, current),
    )
    axis = tl.arange(0, 4)
    retained_xyz = tl.load(
        Tail + block * TAIL_BLOCK + (first % RING) * TAIL_ROW + 128 + axis,
        live & (first < context) & (axis < 3),
        0,
    ).to(tl.int64)
    source_first = start + first - context
    if THREE:
        position = tl.load(
            Positions + axis * POS_PLANE + source_first * POS_TOKEN,
            live & (first >= context) & (axis < 3),
            0,
        ).to(tl.int64)
    else:
        position = tl.load(
            Positions + source_first * POS_TOKEN,
            live & (first >= context),
            0,
        ).to(tl.int64)
    coordinates = tl.where(first < context, retained_xyz, position)
    tl.store(XYZ + axis * SLOTS + slot, tl.where(live, coordinates, 0), axis < 3)
    tl.store(Requests + slot, request)
    tl.store(Groups + slot, group)
    tl.store(Live + slot, live)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _prefix(starts, lengths, ratio):
    context = lengths - (starts[1:] - starts[:-1])
    live = (starts[1:] > starts[:-1]) & (context >= 0)
    count = torch.where(live, lengths // ratio - torch.clamp_min(context, 0) // ratio,
                        torch.zeros_like(lengths))
    return torch.cumsum(count, 0)


def _launch(keys, positions, tail, table, starts, lengths, ends, slots, ratio):
    batch, tokens = lengths.numel(), keys.shape[0]
    raw = torch.empty((slots, ratio, 128), dtype=torch.float32, device=keys.device)
    xyz = torch.empty((3, slots), dtype=torch.int64, device=keys.device)
    requests = torch.empty(slots, dtype=torch.int32, device=keys.device)
    groups = torch.empty(slots, dtype=torch.int64, device=keys.device)
    live = torch.empty(slots, dtype=torch.bool, device=keys.device)
    _gather_groups[(slots,)](
        keys, positions, tail, table, starts, lengths, ends,
        raw, xyz, requests, groups, live,
        batch, tokens, slots, ratio, tail.shape[1], keys.stride(0), keys.stride(1),
        positions.stride(0) if positions.ndim == 2 else 0, positions.stride(-1),
        positions.ndim == 2, tail.stride(0), tail.stride(1), table.stride(0),
    )
    return raw, xyz, requests, groups, live


def _golden(keys, positions, tail, table, starts, lengths, ends, slots, ratio):
    k, pos, t, tab = keys.float().cpu(), positions.cpu(), tail.cpu(), table.cpu()
    st, ln, en = starts.cpu(), lengths.cpu(), ends.cpu()
    batch, tokens, ring = ln.numel(), k.shape[0], t.shape[1]
    three = positions.ndim == 2
    raw = torch.zeros((slots, ratio, 128), dtype=torch.float32)
    xyz = torch.zeros((3, slots), dtype=torch.int64)
    requests = torch.zeros(slots, dtype=torch.int32)
    groups = torch.zeros(slots, dtype=torch.int64)
    live = torch.zeros(slots, dtype=torch.bool)
    for s in range(slots):
        hit = (en > s).nonzero()
        found = bool(hit.numel())
        r = int(hit[0]) if found else batch - 1
        start, end, length = int(st[r]), int(st[r + 1]), int(ln[r])
        context = max(length - (end - start), 0)
        previous = int(en[r - 1]) if r > 0 else 0
        group = context // ratio + s - previous
        first = group * ratio
        requests[s], groups[s], live[s] = r, group, found
        if not found:
            continue
        block = int(tab[r, 0])
        for j in range(ratio):
            member = first + j
            if member < context:
                raw[s, j] = t[block, member % ring, :128]
            else:
                source = start + member - context
                if 0 <= source < tokens:
                    raw[s, j] = k[source]
        if first < context:
            xyz[:, s] = t[block, first % ring, 128:131].long()
        else:
            source = start + first - context
            xyz[:, s] = pos[:, source] if three else pos[source].expand(3)
    return raw, xyz, requests, groups, live


# ===== launcher / PyTorch golden / 泛化性测试 =====


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=18)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((10, [0, 6, 10], [8, 7], 4, False, "contig", 1), id="pos1d_ratio4_mixed"),
        pytest.param((8, [0, 5, 8], [7, 6], 2, True, "colstrided", 2), id="mrope_ratio2_strided"),
        pytest.param((9, [0, 4, 4, 9], [7, 1, 5], 2, False, "rowpitch", 3), id="pos1d_ratio2_tail_slots"),
    ],
)
def test_gather_groups(case):
    tokens, starts, lengths, ratio, three, layout, seed = case
    torch.manual_seed(seed)
    starts = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    lengths = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
    ends = _prefix(starts, lengths, ratio).to(torch.int32)
    batch = lengths.numel()
    slots = (tokens + batch * (ratio - 1)) // ratio
    if layout == "contig":
        keys = torch.randn(tokens, 128, device=DEVICE)
    elif layout == "colstrided":
        keys = torch.randn(tokens, 256, device=DEVICE, dtype=torch.bfloat16)[:, ::2]
    else:
        keys = torch.randn(tokens, 192, device=DEVICE)[:, :128]
    if three:
        positions = torch.randint(0, 4096, (3, 2 * tokens), device=DEVICE)[:, ::2]
    elif layout == "rowpitch":
        positions = torch.randint(0, 4096, (tokens,), device=DEVICE, dtype=torch.int32)
    else:
        positions = torch.randint(0, 4096, (tokens,), device=DEVICE)
    blocks, ring = 3, ratio
    tail = torch.randn(blocks, ring, 132, device=DEVICE)
    tail[..., 128:131] = torch.randint(0, 100, (blocks, ring, 3), device=DEVICE)
    tail[..., 131] = 0
    table = torch.randint(0, blocks, (batch, 2), dtype=torch.int32, device=DEVICE)
    raw, xyz, requests, groups, live = _launch(
        keys, positions, tail, table, starts, lengths, ends, slots, ratio)
    torch.cuda.synchronize(DEVICE)
    expected = _golden(keys, positions, tail, table, starts, lengths, ends,
                       slots, ratio)
    assert raw.shape == (slots, ratio, 128) and raw.dtype == torch.float32
    assert xyz.shape == (3, slots) and xyz.dtype == torch.int64
    assert requests.dtype == torch.int32 and groups.dtype == torch.int64
    assert live.dtype == torch.bool
    for actual, want in zip((raw, xyz, requests, groups, live), expected):
        torch.testing.assert_close(actual.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
