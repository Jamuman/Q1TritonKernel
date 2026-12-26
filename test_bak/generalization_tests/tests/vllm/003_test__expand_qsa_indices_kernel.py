# SPDX-License-Identifier: Apache-2.0
"""_expand_qsa_indices_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L223
Local source: upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py#L381 (helpers: upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L235) (commit 59e27f2)
Semantics: 将每行选中的最多 BLOCK_TOPK 个压缩 block（block id，-1 填充，有效项在前）展开为 token 级索引：列 c < min(seq_len//COMPRESS_RATIO, BLOCK_TOPK)*COMPRESS_RATIO 对应第 c//COMPRESS_RATIO 个 block 的第 c%COMPRESS_RATIO 个 token；其后是开放组的因果尾部（token seq_len//ratio*ratio 起，共 seq_len%ratio 个）；其余列为 -1。输出宽度 BLOCK_TOPK*ratio + ratio - 1；valid_counts_out[row] 为有效 token 数。seq_len = max(position+1, 0)，position=-1 表示 padding。
Generalization: 3 个变体：int64 position、ratio=4/topk=4、尾部与 -1 填充；int32 position、position=-1 padding、topk=3（非 2 的幂）、无 valid_counts 输出、block_indices/out/valid_counts 行 stride 非连续；topk=32/ratio=16 使输出宽度 527 跨 3 个 column program（末尾 mask）。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 分配的本地源码位置 nvidia/ops/qsa_indexer.py#L223 在克隆 commit 上并不包含 _expand_qsa_indices_kernel；该 kernel 实际定义于 nvidia/ops/qsa_nvfp4.py#L381，其直接依赖的同仓 helper（qsa_selection_count / qsa_selected_tokens / qsa_selection_width，位于分配文件的 L235-L286）一并切片。launch_pdl=False、num_warps=4、COLUMN_BLOCK=256 与上游 expand_qsa_block_indices 一致；变体 1 第 3 行在展开位置放置 -1，用于覆盖 kernel 显式的 token>=0 守卫（属于防御性边界，超出“有效项在前”的常规输入）；整数输出精确比较。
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
# ----- upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L235-L286 -----
@triton.jit
def qsa_selection_count(
    position, BLOCK_TOPK: tl.constexpr, COMPRESS_RATIO: tl.constexpr
):
    """Valid tokens of a row: its selected complete blocks plus the open group's
    causal tail. `position` is the row's query position (-1 for padding)."""
    seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
    complete_blocks = tl.minimum(seq_len // COMPRESS_RATIO, BLOCK_TOPK)
    tail_count = seq_len % COMPRESS_RATIO
    return complete_blocks * COMPRESS_RATIO + tail_count


@triton.jit
def qsa_selected_tokens(
    block_ids_row_ptr,
    position,
    columns,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    """Logical token of each selection column, -1 where none.

    A row selects up to BLOCK_TOPK compressed blocks (block IDs, -1 padded,
    valid entries first) plus the open group's causal tail. Column c is token
    c % COMPRESS_RATIO of the (c // COMPRESS_RATIO)-th selected block; the tail
    follows the last selected block. Width: BLOCK_TOPK * COMPRESS_RATIO +
    COMPRESS_RATIO - 1.
    """
    seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
    visible = seq_len // COMPRESS_RATIO
    expanded_count = tl.minimum(visible, BLOCK_TOPK) * COMPRESS_RATIO
    tail_start = visible * COMPRESS_RATIO
    tail_count = seq_len - tail_start
    is_expanded = columns < expanded_count
    block = tl.load(
        block_ids_row_ptr + tl.minimum(columns // COMPRESS_RATIO, BLOCK_TOPK - 1),
        mask=is_expanded,
        other=-1,
    )
    tail_offset = columns - expanded_count
    is_tail = (columns >= expanded_count) & (tail_offset < tail_count)
    token = tl.where(
        is_expanded,
        block * COMPRESS_RATIO + columns % COMPRESS_RATIO,
        tail_start + tail_offset,
    )
    return tl.where((is_expanded | is_tail) & (token >= 0), token, -1)


def qsa_selection_width(block_topk: int, compress_ratio: int) -> int:
    """Selection columns per row: the selected blocks' tokens plus the tail."""
    return block_topk * compress_ratio + compress_ratio - 1


# ----- upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py#L381-L419 -----
@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    output_ptr,
    valid_counts_ptr,
    stride_blocks_row,
    stride_output_row,
    stride_counts_row,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query_position = tl.load(query_positions_ptr + row)
    token = qsa_selected_tokens(
        block_indices_ptr + row * stride_blocks_row,
        query_position,
        columns,
        BLOCK_TOPK,
        COMPRESS_RATIO,
    )
    tl.store(
        output_ptr + row * stride_output_row + columns,
        token,
        mask=columns < OUTPUT_WIDTH,
    )
    if valid_counts_ptr is not None and tl.program_id(1) == 0:
        tl.store(
            valid_counts_ptr + row * stride_counts_row,
            qsa_selection_count(query_position, BLOCK_TOPK, COMPRESS_RATIO),
        )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 expand_qsa_block_indices 的启动逻辑；launch_pdl=False）=====
def _launch_expand(block_indices, query_positions, out, valid_counts, compress_ratio):
    block_topk = block_indices.shape[1]
    output_width = qsa_selection_width(block_topk, compress_ratio)
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert block_indices.stride(1) == 1 and out.stride(1) == 1
    assert out.shape == (block_indices.shape[0], output_width)
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        out,
        valid_counts,
        block_indices.stride(0),
        out.stride(0),
        valid_counts.stride(0) if valid_counts is not None else 0,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        launch_pdl=False,
        num_warps=4,
    )


def _golden_expand(block_indices, query_positions, block_topk, compress_ratio):
    """每行：选中的压缩块展开为 token 索引，其后是开放组的因果尾部；其余列为 -1。"""
    ratio = compress_ratio
    seq_len = (query_positions.to(torch.int64) + 1).clamp_min(0)
    visible = seq_len // ratio
    expanded = torch.minimum(visible, torch.full_like(visible, block_topk)) * ratio
    tail_start = visible * ratio
    tail_count = seq_len - tail_start
    columns = torch.arange(block_topk * ratio + ratio - 1, dtype=torch.int64)
    is_expanded = columns[None, :] < expanded[:, None]
    block_slot = torch.minimum(columns // ratio, torch.tensor(block_topk - 1))
    blocks = block_indices.to(torch.int64)[:, block_slot]
    tail_offset = columns[None, :] - expanded[:, None]
    is_tail = (~is_expanded) & (tail_offset < tail_count[:, None])
    token = torch.where(is_expanded, blocks * ratio + columns % ratio,
                        tail_start[:, None] + tail_offset)
    token = torch.where((is_expanded | is_tail) & (token >= 0), token, -1)
    count = torch.minimum(seq_len // ratio, torch.tensor(block_topk)) * ratio
    count = count + seq_len % ratio
    return token, count


# ===== launcher / PyTorch golden / 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(seed=21, rows=3, topk=4, ratio=4, pos_dtype=torch.int64,
                 positions=[0, 9, 100],
                 blocks=[[5, -1, -1, -1], [3, 7, -1, -1], [0, -1, 2, 3]],
                 strided=False, counts=True),
            id="int64_pos_tail_and_guard",
        ),
        pytest.param(
            dict(seed=22, rows=5, topk=3, ratio=2, pos_dtype=torch.int32,
                 positions=[-1, 0, 1, 7, 6], blocks=None, strided=True, counts=False),
            id="int32_pos_negative_pad_no_counts_strided",
        ),
        pytest.param(
            dict(seed=23, rows=4, topk=32, ratio=16, pos_dtype=torch.int64,
                 positions=[1000, 300, 31, -1], blocks=None, strided=False, counts=True),
            id="width_527_three_column_programs",
        ),
    ],
)
def test_expand_qsa_indices_kernel(case):
    gen = torch.Generator().manual_seed(case["seed"])
    rows, topk, ratio = case["rows"], case["topk"], case["ratio"]
    width = qsa_selection_width(topk, ratio)
    positions = torch.tensor(case["positions"], dtype=case["pos_dtype"])
    if case["blocks"] is None:
        blocks = torch.randint(0, 64, (rows, topk + 6), dtype=torch.int32, generator=gen)
        blocks = blocks[:, :topk]
        # 契约：有效 block id 在前，其余用 -1 填充
        seq_len = (positions.to(torch.int64) + 1).clamp_min(0)
        for row in range(rows):
            blocks[row, int(min(int(seq_len[row]) // ratio, topk)):] = -1
    else:
        blocks = torch.tensor(case["blocks"], dtype=torch.int32)
    pad = 9 if case["strided"] else 0
    out = torch.full((rows, width + pad), -7, dtype=torch.int32)[:, :width]
    counts = None
    if case["counts"]:
        counts = torch.full((rows * 2 + 1,), -7, dtype=torch.int32)[::2][:rows]
        if not case["strided"]:
            counts = counts.contiguous()
    blocks, positions, out = (t.to(DEVICE) for t in (blocks, positions, out))
    counts = counts.to(DEVICE) if counts is not None else None
    _launch_expand(blocks, positions, out, counts, ratio)
    torch.cuda.synchronize()

    expected_tokens, expected_counts = _golden_expand(
        blocks.cpu(), positions.cpu(), topk, ratio)
    actual = out.cpu()
    assert actual.shape == (rows, width) and actual.dtype == torch.int32
    # 整数索引输出：精确相等
    torch.testing.assert_close(actual, expected_tokens.to(torch.int32), rtol=0, atol=0)
    if counts is not None:
        assert counts.shape == (rows,) and counts.dtype == torch.int32
        torch.testing.assert_close(counts.cpu(), expected_counts.to(torch.int32),
                                   rtol=0, atol=0)
