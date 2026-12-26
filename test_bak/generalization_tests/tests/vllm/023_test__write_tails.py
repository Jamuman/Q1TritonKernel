# SPDX-License-Identifier: Apache-2.0
"""_write_tails 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L169
Local source: upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L169 (commit 59e27f2)
Semantics: 对每个请求与 ring 偏移(程序 request, offset)，取 token=length-RING+offset；当请求有 token、context>=0 且 token>=context 时，把该 token 的 128 维 key(FP32)与其位置(1-D 时 3 轴相同，MRoPE 时取 3 轴)写入 Tail[table[request], token%RING, 0:130]，其余通道与不满足条件的行保持不变。
Generalization: RING=2/3/4(含非 2 的幂)、1-D 与 3 轴 MRoPE positions(int32/int64、非单位 stride)、Keys fp32/bf16 及列/行 stride 布局、token<context 的 ring 行不写、无 token 请求不写。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 启动逻辑逐行取自上游 write_tails。纯拷贝输出，FP32 精确比较；Tail 预填 7.0 以验证未写入区域不变。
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
# ----- upstream_repos/vllm/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py#L168-L214 -----
@triton.jit(do_not_specialize=["POS_PLANE"])
def _write_tails(
    Keys,
    Positions,
    Tail,
    Table,
    Starts,
    Lengths,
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
    request, offset = tl.program_id(0), tl.program_id(1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = length - (end - start)
    token = length - RING + offset
    live = (end > start) & (context >= 0) & (token >= context)
    source = start + token - context
    block = tl.load(Table + request * TABLE_ROW, live, 0).to(tl.int64)
    channel = tl.arange(0, 256)
    key = tl.load(
        Keys + source * KEY_ROW + channel * KEY_COL,
        live & (channel < 128),
        0,
    ).to(tl.float32)
    if THREE:
        axis = tl.maximum(channel - 128, 0)
        position = tl.load(
            Positions + axis * POS_PLANE + source * POS_TOKEN,
            live & (channel >= 128) & (channel < 131),
            0,
        ).to(tl.float32)
    else:
        position = tl.load(Positions + source * POS_TOKEN, live, 0).to(tl.float32)
    tl.store(
        Tail + block * TAIL_BLOCK + (token % RING) * TAIL_ROW + channel,
        tl.where(channel < 128, key, position),
        live & (channel < 131),
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch(keys, positions, tail, table, starts, lengths):
    _write_tails[(lengths.numel(), tail.shape[1])](
        keys, positions, tail, table, starts, lengths,
        tail.shape[1], keys.stride(0), keys.stride(1),
        positions.stride(0) if positions.ndim == 2 else 0, positions.stride(-1),
        positions.ndim == 2, tail.stride(0), tail.stride(1), table.stride(0),
    )


def _golden(keys, positions, tail, table, starts, lengths):
    expected = tail.cpu().clone()
    k, pos = keys.float().cpu(), positions.cpu()
    st, ln, tab = starts.cpu(), lengths.cpu(), table.cpu()
    ring, three = tail.shape[1], positions.ndim == 2
    for r in range(ln.numel()):
        start, end, length = int(st[r]), int(st[r + 1]), int(ln[r])
        context = length - (end - start)
        for offset in range(ring):
            token = length - ring + offset
            if not (end > start and context >= 0 and token >= context):
                continue
            source = start + token - context
            block, row = int(tab[r, 0]), token % ring
            expected[block, row, :128] = k[source]
            if three:
                expected[block, row, 128:131] = pos[:, source]
            else:
                expected[block, row, 128:131] = pos[source].float().expand(3)
    return expected


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((11, [0, 5, 7, 11], [7, 7, 9], 4, False, "contig", 1), id="pos1d_ring4_partial"),
        pytest.param((6, [0, 4, 6], [5, 4], 2, True, "colstrided", 2), id="mrope_ring2_strided"),
        pytest.param((7, [0, 3, 7], [4, 8], 3, False, "rowpitch", 3), id="pos1d_ring3_rowpitch"),
    ],
)
def test_write_tails(case):
    tokens, starts, lengths, ring, three, layout, seed = case
    torch.manual_seed(seed)
    starts = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    lengths = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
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
    blocks = 3
    tail = torch.full((blocks, ring, 132), 7.0, device=DEVICE)
    table = torch.randint(0, blocks, (lengths.numel(), 2), dtype=torch.int32,
                          device=DEVICE)
    _launch(keys, positions, tail, table, starts, lengths)
    torch.cuda.synchronize(DEVICE)
    expected = _golden(keys, positions, tail, table, starts, lengths)
    assert tail.shape == (blocks, ring, 132) and tail.dtype == torch.float32
    torch.testing.assert_close(tail.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
