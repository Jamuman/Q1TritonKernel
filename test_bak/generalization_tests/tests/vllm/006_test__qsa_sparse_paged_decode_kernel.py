# SPDX-License-Identifier: Apache-2.0
"""_qsa_sparse_paged_decode_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py#L124
Local source: upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py#L124
    (表内链接行号 #L124 指向同文件；本 checkout 中目标 kernel 实际位于 L150-L380，
     helper _e4m3_pairs_to_fp16 位于 L110-L147，
     helper qsa_selected_tokens / qsa_selection_count 位于
     upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L235-L286，
     split-K merge helper _qsa_merge_splitk_kernel 位于
     upstream_repos/vllm/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L307-L366)
Semantics: Blackwell fp8-e4m3 路径下的稀疏 paged decode 注意力（单 pass 与 split-K）。
    Q/K/V 以 int16 pair 形式承载 e4m3 code（byte0 = dim 2i，byte1 = dim 2i+1），
    kernel 用 PTX cvt.rn.f16x2.e4m3x2 精确拆成 even/odd 两半 fp16：
    scores = Q_even K_even^T + Q_odd K_odd^T，O = [P V_even, P V_odd]，
    exp2 在线 softmax，乘 output_scale，bf16 舍入后乘 sigmoid(output_gate) 写回 bf16。
    支持两种页表查找模式：
      * slots_ptr is None（fused）：循环内直接调用 qsa_selected_tokens + block_table；
      * slots_ptr 非 None：使用预计算 slot（page << OFFSET_BITS | page_offset，无效 -1）。
    NUM_SPLITS>1 时写出 fp32 partial_output/partial_lse，由 _qsa_merge_splitk_kernel 合并。
Generalization: 3 个变体覆盖：fused slot 单 pass（head_dim=32，k_scale/v_scale 非 1）、
    外部 slots + split-K（非 2 的幂 group_size=24，num_tiles=2，含 -1 物理页）、
    fused slot + head_dim=64 + 多 kv_head + padding 行（position=-1）。
Device: cuda（仅 CUDA；fp8 PTX 转换要求 sm_89+，低算力设备 skip）
Notes:
    - 上游通过 host 端 _select_decode_config 选择
      (BLOCK_N, num_tiles, num_splits, num_warps, num_stages, fused_slots, use_pdl)；
      本测试按 case 显式传入合法配置以控制编译/运行时间，数学语义与源码一致。
    - launch_pdl 固定 False：PDL（gdc_wait/gdc_launch_dependents）仅影响调度重叠，
      不改变数值结果。
    - 非 fused 模式的 slots 由 PyTorch 按 _qsa_physical_slots_kernel 的语义在 host
      构造（slot pass 本身由 007 测试覆盖），使本文件只测 decode kernel。
    - 容差：Q/K/V 为 e4m3 量化值（kernel 与 golden 使用同一份量化输入），
      output 为 bf16，且 P 在 PV dot 前被舍入到 fp16（golden 复现该舍入），
      因此采用 bf16 常规容差 rtol=atol=2e-2。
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
# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py L110-L147
@triton.jit
def _e4m3_pairs_to_fp16(pairs, HIGH: tl.constexpr):
    """fp16 of one byte of each int16 pair of e4m3 codes (byte 0 = dim 2i,
    byte 1 = dim 2i + 1); exact."""
    if HIGH:
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 t;
            .reg .b16 lo, hi;
            prmt.b32 t, $1, 0, 0x3120;
            mov.b32 {lo, hi}, t;
            cvt.rn.f16x2.e4m3x2 $0, hi;
            }
            """,
            constraints="=r,r",
            args=[pairs],
            dtype=tl.float16,
            is_pure=True,
            pack=2,
        )
    else:
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 t;
            .reg .b16 lo, hi;
            prmt.b32 t, $1, 0, 0x3120;
            mov.b32 {lo, hi}, t;
            cvt.rn.f16x2.e4m3x2 $0, lo;
            }
            """,
            constraints="=r,r",
            args=[pairs],
            dtype=tl.float16,
            is_pure=True,
            pack=2,
        )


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


# 来源: vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py L150-L380（逐行照搬）
@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_decode_kernel(
    q_pairs_ptr,
    k_pairs_ptr,
    v_pairs_ptr,
    slots_ptr,
    block_ids_ptr,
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
    stride_kv_block,
    stride_kv_token,
    stride_k_head,
    stride_v_head,
    stride_block_ids_row,
    stride_table_req,
    stride_slots_row,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    OFFSET_BITS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Single-pass and split-K Blackwell fp8 attention kernel.

    Q, K and V are gathered as int16 pairs of e4m3 codes and split exactly
    into even/odd-dim fp16 halves: scores = Q_even K_even + Q_odd K_odd and
    O = [P V_even, P V_odd]. An fp8 tl.dot gains nothing here: BLOCK_M is too
    small for tcgen05, so Triton would upcast to fp16 mma.sync anyway, and
    staging fp8 K measured slower (more shared memory per CTA).

    When slots_ptr is None (tiny batches), page-table lookups are fused into
    the loop to avoid the slot-pass launch overhead. Otherwise slots_ptr holds
    precomputed page << OFFSET_BITS | page_offset entries.
    """
    HALF: tl.constexpr = HEAD_DIM // 2
    TOPK: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    pair_offsets = tl.arange(0, HALF)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_pair_ptrs = (
        q_pairs_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + pair_offsets[None, :]
    )
    if slots_ptr is None:
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        q_pairs = tl.load(q_pair_ptrs, mask=head_mask, other=0)
        position = tl.load(positions_ptr + row)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)
        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    else:
        # Load Q and valid_count before gdc_wait so they overlap the slot pass
        # tail (the slot pass already waited on earlier producers).
        q_pairs = tl.load(q_pair_ptrs, mask=head_mask, other=0)
        valid_count = qsa_selection_count(
            tl.load(positions_ptr + row), BLOCK_TOPK, COMPRESS_RATIO
        )
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
    query_even = _e4m3_pairs_to_fp16(q_pairs, False)
    query_odd = _e4m3_pairs_to_fp16(q_pairs, True)
    score_scale = softmax_scale * 1.4426950408889634

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))
    k_head_ptr = k_pairs_ptr + kv_head * stride_k_head
    v_head_ptr = v_pairs_ptr + kv_head * stride_v_head
    for tile in tl.range(split_id, tile_end, NUM_SPLITS, num_stages=NUM_STAGES):
        if slots_ptr is None:
            cols = tile * BLOCK_N + column_offsets
            logical_token = qsa_selected_tokens(
                block_ids_ptr + row * stride_block_ids_row,
                position,
                cols,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
            safe_token = tl.maximum(logical_token, 0)
            logical_page = safe_token // PAGE_SIZE
            page_off = safe_token % PAGE_SIZE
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
            page = tl.maximum(physical_page, 0).to(tl.int64)
            page_offset = page_off.to(tl.int64)
        else:
            slot = tl.load(
                slots_ptr + row * stride_slots_row + tile * BLOCK_N + column_offsets
            )
            valid = slot >= 0
            safe_slot = tl.maximum(slot, 0)
            # int64: the block stride spans every layer of the KV pool.
            page = (safe_slot >> OFFSET_BITS).to(tl.int64)
            page_offset = (safe_slot & ((1 << OFFSET_BITS) - 1)).to(tl.int64)
        token_offset = page * stride_kv_block + page_offset * stride_kv_token
        # Cache rows start on 16 bytes (the launcher asserts the strides).
        token_offset = tl.multiple_of(token_offset, 8)
        pair_pointers = token_offset[:, None] + pair_offsets[None, :]
        key_pairs = tl.trans(
            tl.load(k_head_ptr + pair_pointers, mask=valid[:, None], other=0)
        )
        value_pairs = tl.load(v_head_ptr + pair_pointers, mask=valid[:, None], other=0)
        scores = tl.dot(query_even, _e4m3_pairs_to_fp16(key_pairs, False)) + tl.dot(
            query_odd, _e4m3_pairs_to_fp16(key_pairs, True)
        )
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        probabilities_fp16 = probabilities.to(tl.float16)
        acc_even = tl.dot(
            probabilities_fp16,
            _e4m3_pairs_to_fp16(value_pairs, False),
            acc=acc_even * alpha[:, None],
        )
        acc_odd = tl.dot(
            probabilities_fp16,
            _e4m3_pairs_to_fp16(value_pairs, True),
            acc=acc_odd * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    output_even = tl.where(has_values[:, None], acc_even * inv_normalizer[:, None], 0.0)
    output_odd = tl.where(has_values[:, None], acc_odd * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        normalized_output = tl.reshape(
            tl.join(
                output_even.to(output_ptr.dtype.element_ty),
                output_odd.to(output_ptr.dtype.element_ty),
            ),
            (BLOCK_M, HEAD_DIM),
        )
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=head_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=head_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = split_id.to(tl.int64) * num_rows + row
        out_fp32 = tl.reshape(tl.join(output_even, output_odd), (BLOCK_M, HEAD_DIM))
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            out_fp32,
            mask=head_mask,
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


# ===== 选择列 / 物理 slot 的公共参考实现 =====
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


def _physical_entries_for_row(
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


def _build_slots_torch(
    indices,
    positions,
    block_table,
    token_to_req,
    *,
    page_size,
    num_cache_blocks,
    compress_ratio,
    offset_bits,
    slot_columns,
):
    """按 _qsa_physical_slots_kernel 的语义在 host 构造 slots（int32）。"""
    num_rows = indices.shape[0]
    block_topk = indices.shape[1]
    width = qsa_selection_width(block_topk, compress_ratio)
    page_table_width = block_table.shape[1]
    num_requests = block_table.shape[0]
    ids = indices.cpu().tolist()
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
    return torch.tensor(slots, dtype=torch.int32, device=indices.device)


# ===== host launcher（改写自 qsa_fp8.py qsa_sparse_paged_decode，固定合法配置）=====
def _launch_qsa_sparse_paged_decode(
    q_fp8: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    v_cache_fp8: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    output_gate: torch.Tensor,
    *,
    compress_ratio: int,
    block_n: int,
    num_splits: int,
    num_warps: int,
    num_stages: int,
    fused_slots: bool,
    softmax_scale: float,
    output_scale: float,
) -> torch.Tensor:
    # e4m3 code pairs; strides and V's offset are even.
    q_pairs = q_fp8.view(torch.int16)
    k_pairs = k_cache_fp8.view(torch.int16)
    v_pairs = v_cache_fp8.view(torch.int16)
    # Cache rows start on 16 bytes, which the gathers' vector width relies on.
    assert k_pairs.stride(0) % 8 == 0 and k_pairs.stride(1) % 8 == 0
    assert v_pairs.stride()[:2] == k_pairs.stride()[:2]
    num_rows, num_query_heads, head_dim = q_fp8.shape
    assert head_dim >= 32, f"Expected head_dim >= 32, got {head_dim}"
    num_cache_blocks, page_size, num_kv_heads = k_cache_fp8.shape[:3]
    block_topk = indices.shape[1]
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    num_tiles = triton.cdiv(selection_width, block_n)
    num_splits = max(1, min(int(num_splits), num_tiles))
    offset_bits = max(1, (page_size - 1).bit_length())
    assert num_cache_blocks << offset_bits < 2**31
    slot_columns = num_tiles * block_n

    if fused_slots:
        slots = None
        block_ids_arg = indices
        table_arg = block_table
        req_arg = token_to_req
        stride_slots_row = 0
    else:
        slots = _build_slots_torch(
            indices,
            positions,
            block_table,
            token_to_req,
            page_size=page_size,
            num_cache_blocks=num_cache_blocks,
            compress_ratio=compress_ratio,
            offset_bits=offset_bits,
            slot_columns=slot_columns,
        )
        block_ids_arg = None
        table_arg = None
        req_arg = None
        stride_slots_row = slots.stride(0)

    out = torch.empty(q_fp8.shape, dtype=torch.bfloat16, device=q_fp8.device)
    if num_splits == 1:
        partial_output = None
        partial_lse = None
    else:
        partial_output = torch.empty(
            (num_splits, num_rows, num_query_heads, head_dim),
            dtype=torch.float32,
            device=q_fp8.device,
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_query_heads),
            dtype=torch.float32,
            device=q_fp8.device,
        )
    group_size = num_query_heads // num_kv_heads
    _qsa_sparse_paged_decode_kernel[(num_rows, num_kv_heads, num_splits)](
        q_pairs,
        k_pairs,
        v_pairs,
        slots,
        block_ids_arg,
        positions,
        table_arg,
        req_arg,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate,
        q_pairs.stride(0),
        q_pairs.stride(1),
        k_pairs.stride(0),
        k_pairs.stride(1),
        k_pairs.stride(2),
        v_pairs.stride(2),
        indices.stride(0),
        block_table.stride(0),
        stride_slots_row,
        out.stride(0),
        out.stride(1),
        output_gate.stride(0),
        output_gate.stride(1),
        num_rows,
        num_cache_blocks,
        block_table.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        OFFSET_BITS=offset_bits,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=triton.next_power_of_2(group_size),
        BLOCK_N=block_n,
        NUM_STAGES=num_stages,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=False,
    )
    if num_splits > 1:
        _qsa_merge_splitk_kernel[(num_rows, num_query_heads)](
            partial_output,
            partial_lse,
            out,
            output_gate,
            out.stride(0),
            out.stride(1),
            output_gate.stride(0),
            output_gate.stride(1),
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
def _golden_qsa_sparse_paged_decode(
    q_fp8,
    k_cache_fp8,
    v_cache_fp8,
    indices,
    positions,
    block_table,
    token_to_req,
    output_gate,
    compress_ratio,
    softmax_scale,
    output_scale,
):
    num_rows, num_query_heads, head_dim = q_fp8.shape
    num_cache_blocks, page_size, num_kv_heads, _ = k_cache_fp8.shape
    group_size = num_query_heads // num_kv_heads
    block_topk = indices.shape[1]
    width = qsa_selection_width(block_topk, compress_ratio)
    device = q_fp8.device
    qf = q_fp8.float()
    kf = k_cache_fp8.float()
    vf = v_cache_fp8.float()
    out = torch.zeros(
        (num_rows, num_query_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    for row in range(num_rows):
        entries = _physical_entries_for_row(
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
        pages = torch.tensor([p for p, _ in entries], dtype=torch.long, device=device)
        offsets = torch.tensor([o for _, o in entries], dtype=torch.long, device=device)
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
            # kernel casts probabilities to fp16 before the PV dot.
            p_cast = p.to(torch.float16).float()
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
            num_rows=2,
            num_query_heads=16,
            num_kv_heads=1,
            head_dim=32,
            page_size=4,
            num_cache_blocks=5,
            num_requests=2,
            page_table_width=3,
            compress_ratio=4,
            block_topk=2,
            indices=[[0, -1], [1, 0]],
            positions=[6, 10],
            block_table=[[0, 4, 1], [3, 2, -1]],
            token_to_req=[0, 1],
            k_scale=0.5,
            v_scale=0.25,
            block_n=16,
            num_splits=1,
            num_warps=4,
            num_stages=2,
            fused_slots=True,
            seed=61,
        ),
        id="fp8_fused_slots_single_pass",
    ),
    pytest.param(
        dict(
            num_rows=2,
            num_query_heads=24,
            num_kv_heads=1,
            head_dim=32,
            page_size=4,
            num_cache_blocks=6,
            num_requests=2,
            page_table_width=3,
            compress_ratio=4,
            block_topk=4,
            indices=[[1, 0, -1, -1], [0, -1, -1, -1]],
            positions=[10, 5],
            block_table=[[5, 2, 0], [1, 4, -1]],
            token_to_req=[0, 1],
            k_scale=0.8,
            v_scale=1.25,
            block_n=16,
            num_splits=2,
            num_warps=4,
            num_stages=2,
            fused_slots=False,
            seed=62,
        ),
        id="fp8_slots_splitk_non_pow2_group",
    ),
    pytest.param(
        dict(
            num_rows=3,
            num_query_heads=32,
            num_kv_heads=2,
            head_dim=64,
            page_size=8,
            num_cache_blocks=4,
            num_requests=2,
            page_table_width=2,
            compress_ratio=2,
            block_topk=2,
            indices=[[1, 0], [1, 0], [0, -1]],
            positions=[7, 3, -1],
            block_table=[[3, 0], [1, 2]],
            token_to_req=[0, 1, 0],
            k_scale=1.0,
            v_scale=1.0,
            block_n=32,
            num_splits=1,
            num_warps=4,
            num_stages=3,
            fused_slots=True,
            seed=63,
        ),
        id="fp8_fused_slots_head_dim64_multi_kv_head",
    ),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=26)
@pytest.mark.parametrize("case", _CASES)
def test_qsa_sparse_paged_decode_kernel(case):
    dev = DEVICE
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 9):
        pytest.skip("e4m3 PTX conversion (cvt.rn.f16x2.e4m3x2) requires sm_89+")

    torch.manual_seed(case["seed"])
    num_rows = case["num_rows"]
    num_query_heads = case["num_query_heads"]
    num_kv_heads = case["num_kv_heads"]
    head_dim = case["head_dim"]
    page_size = case["page_size"]
    num_cache_blocks = case["num_cache_blocks"]

    q_fp8 = torch.randn(
        (num_rows, num_query_heads, head_dim), device=dev, dtype=torch.float32
    ).to(torch.float8_e4m3fn)
    k_cache_fp8 = torch.randn(
        (num_cache_blocks, page_size, num_kv_heads, head_dim),
        device=dev,
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    v_cache_fp8 = torch.randn(
        (num_cache_blocks, page_size, num_kv_heads, head_dim),
        device=dev,
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    output_gate = torch.randn(
        (num_rows, num_query_heads, head_dim), device=dev, dtype=torch.float32
    ).to(torch.bfloat16)
    indices = torch.tensor(case["indices"], dtype=torch.int32, device=dev)
    positions = torch.tensor(case["positions"], dtype=torch.int64, device=dev)
    block_table = torch.tensor(case["block_table"], dtype=torch.int32, device=dev)
    token_to_req = torch.tensor(case["token_to_req"], dtype=torch.int32, device=dev)
    compress_ratio = case["compress_ratio"]
    softmax_scale = (head_dim**-0.5) * float(case["k_scale"])
    output_scale = float(case["v_scale"])

    out = _launch_qsa_sparse_paged_decode(
        q_fp8,
        k_cache_fp8,
        v_cache_fp8,
        indices,
        positions,
        block_table,
        token_to_req,
        output_gate,
        compress_ratio=compress_ratio,
        block_n=case["block_n"],
        num_splits=case["num_splits"],
        num_warps=case["num_warps"],
        num_stages=case["num_stages"],
        fused_slots=case["fused_slots"],
        softmax_scale=softmax_scale,
        output_scale=output_scale,
    )
    ref = _golden_qsa_sparse_paged_decode(
        q_fp8,
        k_cache_fp8,
        v_cache_fp8,
        indices,
        positions,
        block_table,
        token_to_req,
        output_gate,
        compress_ratio,
        softmax_scale,
        output_scale,
    )
    torch.cuda.synchronize()

    assert out.shape == ref.shape
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
