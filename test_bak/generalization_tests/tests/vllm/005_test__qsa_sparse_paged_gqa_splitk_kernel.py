# SPDX-License-Identifier: Apache-2.0
"""_qsa_sparse_paged_gqa_splitk_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L75
Local source: upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L75
    (表内链接行号 #L75 指向同文件；本 checkout 中目标 kernel 实际位于 L92-L304，
     helper qsa_selected_tokens / qsa_selection_count 位于
     upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L235-L286)
Semantics: 稀疏 paged GQA 注意力（split-K）。每行 token 通过
    qsa_selected_tokens 选中 `block_ids` 中的压缩块展开 token 以及未完成组的
    causal tail；经 block_table 把逻辑页映射到物理页，从 paged KV cache
    [num_blocks, page_size, num_kv_heads, head_dim] 聚合 K/V，做在线 softmax
    （exp2 实现）后乘 `output_scale`，在 fp32 中乘 sigmoid(output_gate) 并写回
    bf16 输出。支持 bf16 cache 与 fp8-e4m3 cache（K 的 dequant scale 折入
    softmax_scale，V 的 scale 作为 output_scale）。NUM_SPLITS>1 时把各 split 的
    fp32 partial_output/partial_lse 写出，再由 _qsa_merge_splitk_kernel 合并。
Generalization: 3 个变体覆盖：bf16 单 split（含 tail、-1 padding 行、无效物理页）、
    bf16 多 split（非 2 的幂 group_size=24 + head_dim=64 + -1 padding block id）、
    fp8-e4m3 cache 路径（多 kv_head + k_scale/v_scale 非 1）。
Device: cuda（无 CUDA 时 skip；fp8 变体在 sm_89 以下 skip）
Notes:
    - 上游通过 host 端 _select_config 选择 (BLOCK_N, num_splits, num_warps)；
      本测试为控制编译/运行时间按 case 显式传入合法配置（BLOCK_N=16、
      num_splits<=num_tiles），数学语义与源码一致，仅去掉自动调参。
    - launch_pdl 固定 False：PDL（gdc_wait/gdc_launch_dependents）只影响指令
      重叠调度，不改变数值结果。
    - 容差：kernel 输出为 bf16（先 bf16 舍入再乘 gate），输入 Q/K/V 经 bf16
      或 fp8-e4m3 量化；golden 用同一份量化后输入并按 kernel 的 fp32 softmax
      + P 低精度舍入语义计算，因此采用 bf16 常规容差 rtol=atol=2e-2。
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
# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa.py L38-L71
@triton.jit
def _maybe_dequant(tile):
    if tile.dtype == tl.uint8:
        # e4m3 bytes below sm_89 (no Triton fp8e4nv pointer type): sign to bit
        # 15, exp+mantissa to bits 13..7 gives the fp16 of x * 2^-8. Exact for
        # every finite code; the two NaN codes decode to +-480 after the host
        # scale instead of NaN. Decodes four bytes per 32-bit register: the
        # rotate moves each byte's bits 6..1 to 5..0 and its bit 0 to bit 7 of
        # the byte below, lop3 restores the sign bits, prmt pairs high and low
        # bytes, and the mask clears the sign copy at bit 14 and bits 6..0.
        # pack=4 puts element k in byte k of $2 and half k of ($0, $1), the
        # same lane mapping as Triton's own sm<89 fp8 -> fp16 asm.
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 rot, high;
            shf.r.wrap.b32 rot, $2, $2, 1;
            lop3.b32 high, $2, rot, 0x80808080, 0xE4;
            prmt.b32 $0, rot, high, 0x5043;
            prmt.b32 $1, rot, high, 0x7261;
            and.b32 $0, $0, 0xBF80BF80;
            and.b32 $1, $1, 0xBF80BF80;
            }
            """,
            constraints="=r,=r,r",
            args=[tile],
            dtype=tl.float16,
            is_pure=True,
            pack=4,
        )
    elif tile.dtype == tl.float8e4nv:
        return tile.to(tl.float16)
    else:
        return tile


# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py L235-L244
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


# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa.py L92-L304（逐行照搬）
@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    position = tl.load(positions_ptr + row)
    valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE

    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )
    # Below sm_89 (raw e4m3 bytes) there is no FP8 MMA: upcast Q to fp16 once.
    if query.dtype == tl.uint8:
        query = _maybe_dequant(query)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = qsa_selected_tokens(
            indices_ptr + row * stride_indices_row,
            position,
            columns,
            BLOCK_TOPK,
            COMPRESS_RATIO,
        )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid &= selected_page < PAGE_TABLE_WIDTH
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        # FP8 Q and K go to tl.dot as is: sm_89/sm_120 run an FP8 mma.sync;
        # sm_90/sm_100 have FP8 MMAs only via wgmma/tcgen05, whose tiles are
        # larger than BLOCK_M here, so Triton upcasts both to fp16 (exact).
        # Below sm_89, dequant K to fp16 to match the upcast Q.
        if keys.dtype != query.dtype:
            keys = _maybe_dequant(keys)
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
        # softmax) so fp16 has the range, its wider mantissa is more
        # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
        values = _maybe_dequant(values)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa.py L307-L366（split-K 合并 helper）
@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    lse = tl.load(
        partial_lse_ptr + split_rows * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's BF16 attention-output rounding before
    # applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


# ===== host launcher（改写自 qsa.py _qsa_sparse_paged_splitk，固定合法配置）=====
def _launch_qsa_sparse_paged_gqa_splitk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    output_gate: torch.Tensor,
    *,
    compress_ratio: int,
    block_n: int = 16,
    num_splits: int = 1,
    num_warps: int = 4,
    num_stages: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    num_rows, num_query_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    assert num_query_heads % num_kv_heads == 0
    group_size = num_query_heads // num_kv_heads
    block_m = triton.next_power_of_2(group_size)
    block_topk = indices.shape[1]
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    num_tiles = triton.cdiv(selection_width, block_n)
    num_splits = max(1, min(int(num_splits), num_tiles))

    is_fp8 = k_cache.dtype != torch.bfloat16
    if is_fp8:
        # Host pre-multiply: fold K's dequant scale into attention scale and
        # pass V's dequant scale as the kernel's output_scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        softmax_scale = head_dim**-0.5
        output_scale = 1.0

    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    output_gate_view = output_gate.view_as(q)
    if num_splits == 1:
        # Split=1 writes output directly and compiles out all workspace accesses.
        partial_output = out
        partial_lse = out
    else:
        partial_output = torch.empty(
            (num_splits, num_rows, num_query_heads, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_query_heads),
            dtype=torch.float32,
            device=q.device,
        )
    partial_grid = (num_rows, num_kv_heads, num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        indices,
        positions,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        num_rows,
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=False,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(num_rows, num_query_heads)](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        num_rows,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
        launch_pdl=False,
    )
    return out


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


def _valid_physical_tokens(
    row,
    indices,
    positions,
    block_table,
    token_to_req,
    compress_ratio,
    page_size,
    num_cache_blocks,
    width,
):
    """按 kernel 的 valid 规则返回该行 (physical_page, page_offset) 列表。"""
    block_topk = indices.shape[1]
    page_table_width = block_table.shape[1]
    num_requests = block_table.shape[0]
    req = int(token_to_req[row])
    tokens = _selection_tokens_for_row(
        indices[row].tolist(),
        int(positions[row]),
        compress_ratio,
        block_topk,
        width,
    )
    entries = []
    for token in tokens:
        if token < 0:
            continue
        if not (0 <= req < num_requests):
            continue
        logical_page = token // page_size
        page_offset = token % page_size
        if logical_page >= page_table_width:
            continue
        physical_page = int(block_table[req, logical_page])
        if not (0 <= physical_page < num_cache_blocks):
            continue
        entries.append((physical_page, page_offset))
    return entries


def _golden_qsa_sparse_paged_gqa_splitk(
    q,
    k_cache,
    v_cache,
    indices,
    positions,
    block_table,
    token_to_req,
    output_gate,
    compress_ratio,
    k_scale=1.0,
    v_scale=1.0,
):
    num_rows, num_query_heads, head_dim = q.shape
    num_cache_blocks, page_size, num_kv_heads, _ = k_cache.shape
    group_size = num_query_heads // num_kv_heads
    block_topk = indices.shape[1]
    width = qsa_selection_width(block_topk, compress_ratio)
    is_fp8 = k_cache.dtype != torch.bfloat16
    if is_fp8:
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
        # kernel dequantizes fp8 V to fp16 before the PV dot.
        p_cast_dtype = torch.float16
    else:
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
        p_cast_dtype = torch.bfloat16
    device = q.device
    qf = q.float()
    kf = k_cache.float()
    vf = v_cache.float()
    out = torch.zeros(
        (num_rows, num_query_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    for row in range(num_rows):
        entries = _valid_physical_tokens(
            row,
            indices,
            positions,
            block_table,
            token_to_req,
            compress_ratio,
            page_size,
            num_cache_blocks,
            width,
        )
        if not entries:
            continue
        pages = torch.tensor(
            [p for p, _ in entries], dtype=torch.long, device=device
        )
        offsets = torch.tensor(
            [o for _, o in entries], dtype=torch.long, device=device
        )
        k_sel = kf[pages, offsets]  # [T, num_kv_heads, head_dim]
        v_sel = vf[pages, offsets]
        for kv_head in range(num_kv_heads):
            heads = slice(kv_head * group_size, (kv_head + 1) * group_size)
            qh = qf[row, heads]
            kh = k_sel[:, kv_head, :]
            vh = v_sel[:, kv_head, :]
            scores = torch.matmul(qh, kh.transpose(0, 1)) * softmax_scale
            scores = scores - scores.max(dim=-1, keepdim=True).values
            p = torch.exp(scores)
            p_sum = p.sum(dim=-1, keepdim=True)
            p_cast = p.to(p_cast_dtype).float()
            acc = torch.matmul(p_cast, vh)
            attn = acc * (output_scale / p_sum)
            attn_bf16 = attn.to(torch.bfloat16)
            gate = output_gate[row, heads].float()
            out[row, heads] = (attn_bf16.float() * torch.sigmoid(gate)).to(
                torch.bfloat16
            )
    return out


# ===== 泛化性测试 =====
_CASES = [
    pytest.param(
        dict(
            num_rows=3,
            num_query_heads=16,
            num_kv_heads=1,
            head_dim=32,
            page_size=4,
            num_cache_blocks=5,
            num_requests=2,
            page_table_width=4,
            compress_ratio=4,
            block_topk=2,
            indices=[[0, 1], [2, -1], [1, 0]],
            positions=[9, 5, -1],
            block_table=[[0, 1, 2, 3], [4, -1, 1, 0]],
            token_to_req=[0, 1, 0],
            dtype="bf16",
            block_n=16,
            num_splits=1,
            num_stages=2,
            seed=5,
        ),
        id="bf16_single_split_tail_and_padding",
    ),
    pytest.param(
        dict(
            num_rows=2,
            num_query_heads=24,
            num_kv_heads=1,
            head_dim=64,
            page_size=8,
            num_cache_blocks=6,
            num_requests=2,
            page_table_width=3,
            compress_ratio=4,
            block_topk=4,
            indices=[[2, 0, 1, 3], [1, -1, 0, -1]],
            positions=[17, 10],
            block_table=[[5, 2, 0], [1, 4, -1]],
            token_to_req=[0, 1],
            dtype="bf16",
            block_n=16,
            num_splits=2,
            num_stages=2,
            seed=6,
        ),
        id="bf16_splitk_non_pow2_gqa",
    ),
    pytest.param(
        dict(
            num_rows=2,
            num_query_heads=32,
            num_kv_heads=2,
            head_dim=32,
            page_size=4,
            num_cache_blocks=5,
            num_requests=2,
            page_table_width=3,
            compress_ratio=2,
            block_topk=4,
            indices=[[1, 0, 2, -1], [2, 1, 0, 3]],
            positions=[5, 7],
            block_table=[[0, 4, 1], [3, 2, 0]],
            token_to_req=[0, 1],
            dtype="fp8",
            k_scale=0.5,
            v_scale=0.25,
            block_n=16,
            num_splits=1,
            num_stages=2,
            seed=7,
        ),
        id="fp8_e4m3_scaled_multi_kv_head",
    ),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=22)
@pytest.mark.parametrize("case", _CASES)
def test_qsa_sparse_paged_gqa_splitk_kernel(case):
    dev = DEVICE
    dtype = case["dtype"]
    if dtype == "fp8":
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 9):
            pytest.skip("fp8 e4m3 cache path requires sm_89+")
        cache_dtype = torch.float8_e4m3fn
    else:
        cache_dtype = torch.bfloat16

    torch.manual_seed(case["seed"])
    num_rows = case["num_rows"]
    num_query_heads = case["num_query_heads"]
    num_kv_heads = case["num_kv_heads"]
    head_dim = case["head_dim"]
    page_size = case["page_size"]
    num_cache_blocks = case["num_cache_blocks"]

    q = torch.randn(
        (num_rows, num_query_heads, head_dim), device=dev, dtype=torch.float32
    ).to(cache_dtype)
    k_cache = torch.randn(
        (num_cache_blocks, page_size, num_kv_heads, head_dim),
        device=dev,
        dtype=torch.float32,
    ).to(cache_dtype)
    v_cache = torch.randn(
        (num_cache_blocks, page_size, num_kv_heads, head_dim),
        device=dev,
        dtype=torch.float32,
    ).to(cache_dtype)
    output_gate = torch.randn(
        (num_rows, num_query_heads, head_dim), device=dev, dtype=torch.float32
    ).to(torch.bfloat16)
    indices = torch.tensor(case["indices"], dtype=torch.int32, device=dev)
    positions = torch.tensor(case["positions"], dtype=torch.int64, device=dev)
    block_table = torch.tensor(case["block_table"], dtype=torch.int32, device=dev)
    token_to_req = torch.tensor(case["token_to_req"], dtype=torch.int32, device=dev)
    compress_ratio = case["compress_ratio"]
    k_scale = float(case.get("k_scale", 1.0))
    v_scale = float(case.get("v_scale", 1.0))

    out = _launch_qsa_sparse_paged_gqa_splitk(
        q,
        k_cache,
        v_cache,
        indices,
        positions,
        block_table,
        token_to_req,
        output_gate,
        compress_ratio=compress_ratio,
        block_n=case["block_n"],
        num_splits=case["num_splits"],
        num_warps=4,
        num_stages=case["num_stages"],
        k_scale=k_scale,
        v_scale=v_scale,
    )
    ref = _golden_qsa_sparse_paged_gqa_splitk(
        q,
        k_cache,
        v_cache,
        indices,
        positions,
        block_table,
        token_to_req,
        output_gate,
        compress_ratio,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    torch.cuda.synchronize()

    assert out.shape == ref.shape
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
