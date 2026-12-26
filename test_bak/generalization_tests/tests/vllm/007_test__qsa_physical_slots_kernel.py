# SPDX-License-Identifier: Apache-2.0
"""_qsa_physical_slots_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py#L29
Local source: upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py#L29
    (表内链接行号 #L29 指向同文件；本 checkout 中目标 kernel 实际位于 L43-L107，
     helper qsa_selected_tokens 位于
     upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L247-L281)
Semantics: 逻辑索引到物理 KV slot 的映射（元数据 kernel）。对每一行 query：
    用 qsa_selected_tokens 把 `block_ids`（压缩块 ID，-1 padding）展开为逻辑
    token（含 open group 的 causal tail），再把逻辑 token 拆成
    logical_page = token // PAGE_SIZE、page_offset = token % PAGE_SIZE，
    经 block_table[request, logical_page] 查物理页；仅当 request 合法、
    logical_page < PAGE_TABLE_WIDTH 且 0 <= physical_page < num_cache_blocks 时
    输出 slot = (physical_page << OFFSET_BITS) | page_offset，否则 -1。
    输出 slots 形状 [num_rows, SLOT_COLUMNS]（int32），列为
    columns = program_id(1) * BLOCK + arange(BLOCK)，仅存 columns < SLOT_COLUMNS。
Generalization: 3 个变体覆盖：极小规模（SLOT_COLUMNS=16 > selection width=11，
    含尾部 padding 列、position=-1 行、无效物理页 -1）、多 column-block grid
    （block=32, slot_columns=64，2 个 program/行；含越界 logical_page 与越界
    block id、无效物理页 -1）、非 2 的幂 PAGE_SIZE=5 + block=8（多 program/行）
    且 offset_bits 非 pow2 对齐。
Device: cuda（仅 CUDA；无 CUDA 时 skip）
Notes:
    - 上游 launcher（qsa_fp8.qsa_sparse_paged_decode）固定 _SLOTS_BLOCK=1024 与
      num_warps=4；本测试复用同一 kernel 语义，但把 BLOCK 作为 constexpr 按 case
      设为 8/32/64，以便用极小 shape 覆盖多 program 切分（仅改变 tiling，不改变
      数学/索引语义）。launch_pdl 固定 False（PDL 只影响调度重叠）。
    - 输出为 int32 索引/slot 元数据，golden 用 Python/PyTorch 按同一契约逐列
      精确计算，比较采用精确相等（rtol=0, atol=0）并检查 shape/dtype。
"""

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


# ===== 设备选择（分配要求 device=cuda）=====
def _select_device():
    return "cuda" if torch.cuda.is_available() else None


DEVICE = _select_device()

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU"),
]


# ===== 被测算子（逐行照搬本地源码）=====
# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py L247-L281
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


# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py L43-L107（逐行照搬）
# positions/token_to_req are one scalar load per row and arrive as row slices
# at any offset (e.g. prefill rows after decode): no alignment specialization.
@triton.jit(
    do_not_specialize=["num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsa_physical_slots_kernel(
    block_ids_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_req_ptr,
    slots_ptr,
    stride_block_ids_row,
    stride_table_req,
    stride_slots_row,
    num_cache_blocks,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    SLOT_COLUMNS: tl.constexpr,
    OFFSET_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Translate a row's selected tokens through the page table once, into
    page << OFFSET_BITS | page_offset slots shared by every KV head. An entry
    the split-K kernel masks, and the padding past the selection, becomes -1."""
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    logical_token = qsa_selected_tokens(
        block_ids_ptr + row * stride_block_ids_row,
        tl.load(positions_ptr + row),
        columns,
        BLOCK_TOPK,
        COMPRESS_RATIO,
    )
    safe_token = tl.maximum(logical_token, 0)
    logical_page = safe_token // PAGE_SIZE
    page_offset = safe_token % PAGE_SIZE
    valid = (
        (request >= 0)
        & (request < num_requests)
        & (logical_token >= 0)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    physical_page = tl.load(
        block_table_ptr
        + safe_request * stride_table_req
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
    slot = tl.where(valid, (physical_page << OFFSET_BITS) | page_offset, -1)
    tl.store(
        slots_ptr + row * stride_slots_row + columns,
        slot,
        mask=columns < SLOT_COLUMNS,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


# ===== host launcher（改写自 qsa_fp8.py qsa_sparse_paged_decode 的 slot pass 启动）=====
def _launch_qsa_physical_slots(
    block_ids: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    *,
    page_size: int,
    num_cache_blocks: int,
    compress_ratio: int,
    num_tiles: int,
    block_n: int,
    block: int = 64,
    num_warps: int = 4,
) -> torch.Tensor:
    num_rows = block_ids.shape[0]
    block_topk = block_ids.shape[1]
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    assert num_tiles >= triton.cdiv(selection_width, block_n)
    slot_columns = num_tiles * block_n
    offset_bits = max(1, (page_size - 1).bit_length())
    assert num_cache_blocks << offset_bits < 2**31
    # 用不会被合法值命中的哨兵初始化，确保 kernel 写满每个优化列。
    slots = torch.full(
        (num_rows, slot_columns), 12345, dtype=torch.int32, device=block_ids.device
    )
    grid = (num_rows, triton.cdiv(slot_columns, block))
    _qsa_physical_slots_kernel[grid](
        block_ids,
        positions,
        block_table,
        token_to_req,
        slots,
        block_ids.stride(0),
        block_table.stride(0),
        slots.stride(0),
        num_cache_blocks,
        block_table.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        SLOT_COLUMNS=slot_columns,
        OFFSET_BITS=offset_bits,
        BLOCK=block,
        num_warps=num_warps,
        launch_pdl=False,
    )
    return slots


# ===== PyTorch golden reference =====
def _selection_tokens_for_row(indices_row, position, compress_ratio, block_topk, width):
    """qsa_selected_tokens 的 Python 参考实现（列 -> 逻辑 token，-1 表示无效）。"""
    seq_len = max(int(position) + 1, 0)
    visible = seq_len // compress_ratio
    expanded_count = min(visible, block_topk) * compress_ratio
    tail_start = visible * compress_ratio
    tail_count = seq_len - tail_start
    tokens = []
    for col in range(width):
        if col < expanded_count:
            block = int(indices_row[min(col // compress_ratio, block_topk - 1)])
            token = block * compress_ratio + (col % compress_ratio)
        elif col < expanded_count + tail_count:
            token = tail_start + (col - expanded_count)
        else:
            token = -1
        tokens.append(token if token >= 0 else -1)
    return tokens


def _golden_qsa_physical_slots(
    block_ids,
    positions,
    block_table,
    token_to_req,
    *,
    page_size: int,
    num_cache_blocks: int,
    compress_ratio: int,
    offset_bits: int,
    slot_columns: int,
):
    num_rows = block_ids.shape[0]
    block_topk = block_ids.shape[1]
    width = qsa_selection_width(block_topk, compress_ratio)
    page_table_width = block_table.shape[1]
    num_requests = block_table.shape[0]
    ids = block_ids.cpu().tolist()
    pos = positions.cpu().tolist()
    table = block_table.cpu().tolist()
    reqs = token_to_req.cpu().tolist()
    slots = [[-1] * slot_columns for _ in range(num_rows)]
    for row in range(num_rows):
        req = int(reqs[row])
        tokens = _selection_tokens_for_row(
            ids[row], int(pos[row]), compress_ratio, block_topk, width
        )
        for col in range(slot_columns):
            token = tokens[col] if col < width else -1
            if token < 0:
                continue
            if not (0 <= req < num_requests):
                continue
            logical_page = token // page_size
            page_offset = token % page_size
            if logical_page >= page_table_width:
                continue
            physical_page = int(table[req][logical_page])
            if not (0 <= physical_page < num_cache_blocks):
                continue
            slots[row][col] = (physical_page << offset_bits) | page_offset
    return torch.tensor(slots, dtype=torch.int32, device=block_ids.device)


# ===== 泛化性测试 =====
_CASES = [
    pytest.param(
        dict(
            num_rows=3,
            block_topk=2,
            compress_ratio=4,
            page_size=4,
            num_cache_blocks=6,
            page_table_width=3,
            indices=[[0, 1], [2, -1], [1, 0]],
            positions=[9, 5, -1],
            block_table=[[0, 1, 2], [4, -1, 1]],
            token_to_req=[0, 1, 0],
            num_tiles=1,
            block_n=16,
            block=64,
            seed=71,
        ),
        id="exact_tail_padding_and_invalid_entries",
    ),
    pytest.param(
        dict(
            num_rows=2,
            block_topk=4,
            compress_ratio=2,
            page_size=4,
            num_cache_blocks=4,
            page_table_width=2,
            indices=[[1, 0, 5, 2], [0, 1, 3, -1]],
            positions=[12, 6],
            block_table=[[1, 3], [2, -1]],
            token_to_req=[0, 1],
            num_tiles=2,
            block_n=32,
            block=32,
            seed=72,
        ),
        id="multi_column_blocks_out_of_range_page",
    ),
    pytest.param(
        dict(
            num_rows=2,
            block_topk=3,
            compress_ratio=3,
            page_size=5,
            num_cache_blocks=5,
            page_table_width=3,
            indices=[[0, 2, 1], [1, 0, 2]],
            positions=[8, 5],
            block_table=[[2, 4, 0], [3, 1, 2]],
            token_to_req=[0, 1],
            num_tiles=1,
            block_n=16,
            block=8,
            seed=73,
        ),
        id="non_pow2_page_size_narrow_block",
    ),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize("case", _CASES)
def test_qsa_physical_slots_kernel(case):
    dev = DEVICE
    block_ids = torch.tensor(case["indices"], dtype=torch.int32, device=dev)
    positions = torch.tensor(case["positions"], dtype=torch.int64, device=dev)
    block_table = torch.tensor(case["block_table"], dtype=torch.int32, device=dev)
    token_to_req = torch.tensor(case["token_to_req"], dtype=torch.int32, device=dev)
    compress_ratio = case["compress_ratio"]
    page_size = case["page_size"]
    num_cache_blocks = case["num_cache_blocks"]
    num_tiles = case["num_tiles"]
    block_n = case["block_n"]
    slot_columns = num_tiles * block_n
    offset_bits = max(1, (page_size - 1).bit_length())

    slots = _launch_qsa_physical_slots(
        block_ids,
        positions,
        block_table,
        token_to_req,
        page_size=page_size,
        num_cache_blocks=num_cache_blocks,
        compress_ratio=compress_ratio,
        num_tiles=num_tiles,
        block_n=block_n,
        block=case["block"],
        num_warps=4,
    )
    ref = _golden_qsa_physical_slots(
        block_ids,
        positions,
        block_table,
        token_to_req,
        page_size=page_size,
        num_cache_blocks=num_cache_blocks,
        compress_ratio=compress_ratio,
        offset_bits=offset_bits,
        slot_columns=slot_columns,
    )
    torch.cuda.synchronize()

    assert slots.shape == ref.shape == (len(case["positions"]), slot_columns)
    assert slots.dtype == torch.int32
    torch.testing.assert_close(slots, ref, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
