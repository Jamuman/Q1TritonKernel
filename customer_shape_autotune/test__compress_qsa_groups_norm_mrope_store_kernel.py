# SPDX-License-Identifier: Apache-2.0
"""_compress_qsa_groups_norm_mrope_store_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/qsa.py#L981
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/qsa.py#L981 (commit ce2c39a)
上游参考: test_npu/upstream/vllm_ascend__test_qsa_compress_groups_with_ratio.py
  （vllm-ascend 上游测试移植；该文件中的用例只通过整条 qsa_compress_groups_with_ratio /
  try_qsa_compress_groups_norm_rope_store wrapper（含压缩池化、rmsnorm+mrope、store 多个 kernel）
  端到端验证，无法拆成针对 _compress_qsa_groups_norm_mrope_store_kernel 的单 kernel 用例，故按
  Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_npu/089_test__compress_qsa_groups_norm_mrope_store_kernel.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: 对每个 token 行按 COMPRESS_RATIO=4 取逻辑位置 end-3..end 的 4 个 key（位置 >= chunk_start 的取 raw_keys，可经 source_row_map 间接；否则取 compressor_state_cache[block, pos % STATE_SIZE]），依次做均值池化、Gemma RMSNorm（权重 1+w）、交错 3 轴 MRoPE（rotary_dim=64，sections=(11,11,10)；位置三元组取 raw_positions 或 rope_cache，无 rope_cache 时统一取 first_position），结果按 slot 写入 [pages, page_size, 1, 128] 的 compressed_cache；写掩码只取决于 slot 是否合法，非法 owner 行写 0。
Generalization: 3 个变体：两请求 + 尾块（BLOCK_M=16 行掩码）+ int32 位置三元组；单请求 20 行 + state ring 溢出 + 不传 rope_cache（位置 = first_position）；source_row_map + int64 位置 + strided raw_keys + 双页 cache + padding 行 + 非法 owner 写 0 + 越界 slot 不写；state_size / page_size / norm_eps 随变体变化。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 launcher 只接受 BF16、head_dim=128、ratio=4，因此 dtype 不做切换；kernel 无 autotune，BLOCK_M 固定为 16（上游注释：BLOCK_M=1 的 IR 不被 Ascend lowering 支持）；未使用 Ascend 专有 Triton 特性（仅标准 tl.range / tl.where / tl.rsqrt）。golden 与 kernel 的归约顺序差异只会带来 BF16 末位舍入差，容差取 rtol=atol=1e-2（严于规范的 BF16 默认 3e-2）；未写入的槽位保持哨兵值需精确相等。未实跑（本机无 NPU）。
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_compress_qsa_groups_norm_mrope_store_performance，参数化用例与精度用例完全一致（同一
  _CASES 列表：同参数、同数量、同顺序）；输入按精度用例 _build 的构造方式（同 seed/dtype/数值范围）
  直接建在目标设备上，fn_triton 只调用 _launch launcher（不含 golden/断言），热身一次后统一交给
  test_common.profiling_test(fn_triton, "npu", torch.device("npu")) 采集，
  _profiling_test 不可用或无 NPU 时 skip。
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
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/qsa.py#L980-L1273 -----
@triton.jit
def _compress_qsa_groups_norm_mrope_store_kernel(
    raw_keys_ptr,
    raw_positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    source_row_map_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    num_rows,
    num_source_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
    norm_weight_ptr,
    rotary_cache_ptr,
    compressed_cache_ptr,
    rotary_cache_rows: tl.constexpr,
    rotary_cache_stride: tl.constexpr,
    compressed_stride_block: tl.constexpr,
    compressed_stride_token: tl.constexpr,
    compressed_stride_dim: tl.constexpr,
    compressed_page_size: tl.constexpr,
    compressed_num_slots: tl.constexpr,
    norm_eps: tl.constexpr,
    rotary_dim: tl.constexpr,
    mrope_section_h: tl.constexpr,
    mrope_section_w: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    row_mask = rows < num_rows
    request = tl.load(token_to_req_ptr + rows, mask=row_mask, other=-1)
    end_position = tl.load(logical_positions_ptr + rows, mask=row_mask, other=-1)
    compressed_slot = tl.load(compressed_slots_ptr + rows, mask=row_mask, other=-1)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request,
        mask=row_mask & valid_request,
        other=0,
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1,
        mask=row_mask & valid_request,
        other=0,
    )
    chunk_start_position = end_position - (rows - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=row_mask & valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    safe_compressor_state_block = tl.minimum(
        tl.maximum(compressor_state_block, 0),
        num_compressor_state_blocks - 1,
    )
    valid_row = (
        row_mask
        & valid_request
        & (rows >= query_row_start)
        & (rows < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
        & (compressed_slot < compressed_num_slots)
    )
    half_rope: tl.constexpr = rotary_dim // 2
    partner_dims = tl.where(
        dims < half_rope,
        dims + half_rope,
        tl.where(dims < rotary_dim, dims - half_rope, dims),
    )
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    partner_accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        safe_position = tl.maximum(position, 0)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_row_valid = (raw_row >= query_row_start) & (raw_row < query_row_end) & (raw_row < num_rows)
        source_row = raw_row
        if USE_SOURCE_ROW_MAP:
            safe_map_row = tl.minimum(
                tl.maximum(raw_row, 0),
                num_rows - 1,
            ).to(tl.int64)
            source_row = tl.load(
                source_row_map_ptr + safe_map_row,
                mask=valid_row & use_raw & raw_row_valid,
                other=0,
            )
        source_valid = (source_row >= 0) & (source_row < num_source_rows)
        safe_source_row = tl.minimum(
            tl.maximum(source_row, 0),
            num_source_rows - 1,
        ).to(tl.int64)
        raw_values = tl.load(
            raw_keys_ptr + safe_source_row[:, None] * stride_raw_row + dims[None, :] * stride_raw_dim,
            mask=(valid_row & use_raw & raw_row_valid & source_valid)[:, None] & (dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + safe_compressor_state_block.to(tl.int64)[:, None] * stride_compressor_state_block
            + (safe_position % COMPRESSOR_STATE_SIZE)[:, None] * stride_compressor_state_token
            + dims[None, :] * stride_compressor_state_dim,
            mask=(valid_row & ~use_raw & valid_compressor_state_block)[:, None] & (dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw[:, None], raw_values, compressor_state_values)
        partner_raw_values = tl.load(
            raw_keys_ptr + safe_source_row[:, None] * stride_raw_row + partner_dims[None, :] * stride_raw_dim,
            mask=(valid_row & use_raw & raw_row_valid & source_valid)[:, None] & (partner_dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        partner_state_values = tl.load(
            compressor_state_cache_ptr
            + safe_compressor_state_block.to(tl.int64)[:, None] * stride_compressor_state_block
            + (safe_position % COMPRESSOR_STATE_SIZE)[:, None] * stride_compressor_state_token
            + partner_dims[None, :] * stride_compressor_state_dim,
            mask=(valid_row & ~use_raw & valid_compressor_state_block)[:, None] & (partner_dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        partner_accumulator += tl.where(
            use_raw[:, None],
            partner_raw_values,
            partner_state_values,
        )

    first_position = end_position - COMPRESS_RATIO + 1
    safe_first_position = tl.maximum(first_position, 0)
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_first_row_valid = (
            (raw_first_row >= query_row_start) & (raw_first_row < query_row_end) & (raw_first_row < num_rows)
        )
        first_source_row = raw_first_row
        if USE_SOURCE_ROW_MAP:
            safe_first_map_row = tl.minimum(
                tl.maximum(raw_first_row, 0),
                num_rows - 1,
            ).to(tl.int64)
            first_source_row = tl.load(
                source_row_map_ptr + safe_first_map_row,
                mask=valid_row & first_from_raw & raw_first_row_valid,
                other=0,
            )
        first_source_valid = (first_source_row >= 0) & (first_source_row < num_source_rows)
        safe_first_source_row = tl.minimum(
            tl.maximum(first_source_row, 0),
            num_source_rows - 1,
        ).to(tl.int64)

    # Keep the original materialization boundaries: pooling, normalization,
    # both rotary products and the final add/sub all round to BF16.
    pooled = (accumulator / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
    weight = (
        tl.load(
            norm_weight_ptr + dims,
            mask=dims < HEAD_DIM,
            other=0,
        ).to(tl.float32)
        + 1.0
    )
    variance = tl.sum(pooled * pooled, axis=1) / HEAD_DIM
    normalized = (pooled * tl.rsqrt(variance[:, None] + norm_eps) * weight[None, :]).to(tl.bfloat16)
    partner_pooled = (partner_accumulator / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
    partner_weight = (
        tl.load(
            norm_weight_ptr + partner_dims,
            mask=partner_dims < HEAD_DIM,
            other=0,
        ).to(tl.float32)
        + 1.0
    )
    partner = (partner_pooled * tl.rsqrt(variance[:, None] + norm_eps) * partner_weight[None, :]).to(tl.bfloat16)
    offsets = dims % half_rope
    axis = tl.where(
        (offsets % 3 == 1) & (offsets < 3 * mrope_section_h),
        1,
        tl.where((offsets % 3 == 2) & (offsets < 3 * mrope_section_w), 2, 0),
    )
    if LOAD_ROPE_POSITIONS:
        valid_raw_position = valid_row & first_from_raw & raw_first_row_valid & first_source_valid
        raw_position_base = raw_positions_ptr + safe_first_source_row * stride_raw_positions_row
        valid_state_position = valid_row & ~first_from_raw & valid_compressor_state_block
        state_position_base = (
            rope_cache_ptr
            + safe_compressor_state_block.to(tl.int64) * stride_rope_block
            + (safe_first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
        )
        position_0 = tl.where(
            first_from_raw,
            tl.load(raw_position_base, mask=valid_raw_position, other=0),
            tl.load(state_position_base, mask=valid_state_position, other=0),
        )
        position_1 = tl.where(
            first_from_raw,
            tl.load(
                raw_position_base + stride_raw_positions_dim,
                mask=valid_raw_position,
                other=0,
            ),
            tl.load(
                state_position_base + stride_rope_dim,
                mask=valid_state_position,
                other=0,
            ),
        )
        position_2 = tl.where(
            first_from_raw,
            tl.load(
                raw_position_base + 2 * stride_raw_positions_dim,
                mask=valid_raw_position,
                other=0,
            ),
            tl.load(
                state_position_base + 2 * stride_rope_dim,
                mask=valid_state_position,
                other=0,
            ),
        )
        rotary_position = tl.where(
            axis[None, :] == 1,
            position_1[:, None],
            tl.where(axis[None, :] == 2, position_2[:, None], position_0[:, None]),
        )
    else:
        rotary_position = tl.where(valid_row, first_position, 0)[:, None]
    rotary_position = tl.minimum(tl.maximum(rotary_position, 0), rotary_cache_rows - 1)
    cache_row = rotary_cache_ptr + rotary_position.to(tl.int64) * rotary_cache_stride
    cos = tl.load(
        cache_row + offsets[None, :],
        mask=valid_row[:, None] & (dims < rotary_dim)[None, :],
        other=1,
    ).to(tl.float32)
    sin = tl.load(
        cache_row + offsets[None, :] + half_rope,
        mask=valid_row[:, None] & (dims < rotary_dim)[None, :],
        other=0,
    ).to(tl.float32)
    product_cos = (normalized * cos).to(tl.bfloat16)
    product_sin = (partner * sin).to(tl.bfloat16)
    rotated = (
        product_cos
        + tl.where(
            (dims < half_rope)[None, :],
            -product_sin,
            product_sin,
        )
    ).to(tl.bfloat16)
    values = tl.where((dims < rotary_dim)[None, :], rotated, normalized)
    # Match the old store mask, including zero results for invalid owners.
    valid_slot = (compressed_slot >= 0) & (compressed_slot < compressed_num_slots)
    slot = tl.minimum(
        tl.maximum(compressed_slot, 0),
        compressed_num_slots - 1,
    ).to(tl.int64)
    destination = (
        compressed_cache_ptr
        + slot[:, None] // compressed_page_size * compressed_stride_block
        + slot[:, None] % compressed_page_size * compressed_stride_token
        + dims[None, :] * compressed_stride_dim
    )
    tl.store(
        destination,
        values,
        mask=valid_slot[:, None] & (dims < HEAD_DIM)[None, :],
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 qsa_compress_norm_mrope_store 的启动逻辑，省略入参校验）=====
_HEAD_DIM = 128
_ROPE_DIM = 64
_RATIO = 4
_BLOCK_M = 16  # 上游注明 BLOCK_M=1 的 IR 不被 Ascend lowering 支持，固定 16
_SECTIONS = (11, 11, 10)
_ROT_ROWS = 64
_SENTINEL = -7.5


def _launch(raw_keys, raw_positions, state_cache, rope_cache, block_table, token_to_req,
            query_start_loc, logical_positions, compressed_slots, source_row_map,
            norm_weight, rotary_cache, compressed_cache, norm_eps):
    rows = token_to_req.numel()
    if rope_cache is None:
        rope_cache = state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    map_arg = token_to_req if source_row_map is None else source_row_map
    _compress_qsa_groups_norm_mrope_store_kernel[(triton.cdiv(rows, _BLOCK_M),)](
        raw_keys, raw_positions, state_cache, rope_cache, block_table, token_to_req,
        query_start_loc, logical_positions, compressed_slots, map_arg,
        raw_keys.stride(0), raw_keys.stride(2),
        raw_positions.stride(0), raw_positions.stride(2),
        state_cache.stride(0), state_cache.stride(1), state_cache.stride(3),
        rope_cache.stride(0), rope_cache.stride(1), rope_cache.stride(3),
        block_table.stride(0),
        rows, raw_keys.shape[0], state_cache.shape[0], query_start_loc.numel() - 1,
        COMPRESSOR_STATE_SIZE=state_cache.shape[1],
        COMPRESS_RATIO=_RATIO,
        HEAD_DIM=raw_keys.shape[2],
        BLOCK_M=_BLOCK_M,
        LOAD_ROPE_POSITIONS=load_rope_positions,
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        norm_weight_ptr=norm_weight,
        rotary_cache_ptr=rotary_cache,
        compressed_cache_ptr=compressed_cache,
        rotary_cache_rows=rotary_cache.shape[0],
        rotary_cache_stride=rotary_cache.stride(0),
        compressed_stride_block=compressed_cache.stride(0),
        compressed_stride_token=compressed_cache.stride(1),
        compressed_stride_dim=compressed_cache.stride(3),
        compressed_page_size=compressed_cache.shape[1],
        compressed_num_slots=compressed_cache.shape[0] * compressed_cache.shape[1],
        norm_eps=norm_eps,
        rotary_dim=_ROPE_DIM,
        mrope_section_h=_SECTIONS[1],
        mrope_section_w=_SECTIONS[2],
        num_warps=4,
    )


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== 最小合法输入构造（CPU，随后搬到 DEVICE）=====
def _build(req_lens, starts, table, *, state_size, page, pages, rule_slots, rope_cache=True,
           use_map=False, slot_overrides=None, pad_rows=(), pos_dtype=torch.int32,
           strided=False, seed=0):
    """req_lens/starts: 每个请求的行数与起始逻辑位置；table: 每请求的 compressor state 块号(-1 表示无历史)。
    槽位按 (逻辑位置+1)%4==0 的行依次取 rule_slots，可用 slot_overrides 覆盖以构造边界行。"""
    g = torch.Generator().manual_seed(seed)
    bf16 = torch.bfloat16
    rows = sum(req_lens)
    src = rows + (3 if use_map else 0)
    token_to_req = torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(req_lens)])
    query_start_loc = torch.zeros(len(req_lens) + 1, dtype=torch.int32)
    for i, n in enumerate(req_lens):
        query_start_loc[i + 1] = query_start_loc[i] + n
    logical = torch.cat([torch.arange(s, s + n, dtype=torch.int32) for s, n in zip(starts, req_lens)])
    slot = torch.full((rows,), -1, dtype=torch.int32)
    rule = iter(rule_slots)
    for r in range(rows):
        if (int(logical[r]) + 1) % _RATIO == 0:
            slot[r] = next(rule)
    for r, s in (slot_overrides or {}).items():
        slot[r] = s
    for r in pad_rows:
        token_to_req[r] = -1
    # strided 时保留 [src, 2, 128] 的稠密底座，搬到设备后再切 [:, :1, :] 得到 stride(0)=256
    raw_keys = torch.randn((src, 2 if strided else 1, _HEAD_DIM), generator=g).to(bf16)
    pos_rows = src if (use_map and rope_cache) else rows
    raw_positions = torch.randint(0, _ROT_ROWS, (pos_rows, 1, 3), generator=g).to(pos_dtype)
    num_blocks = max(max(table) + 1, 1)
    state_cache = torch.randn((num_blocks, state_size, 1, _HEAD_DIM), generator=g).to(bf16)
    rope = torch.randint(0, _ROT_ROWS, (num_blocks, state_size, 1, 3), generator=g) if rope_cache else None
    row_map = torch.randperm(src, generator=g) if use_map else None
    block_table = torch.tensor(table, dtype=torch.int32).reshape(len(table), 1)
    compressed_cache = torch.full((pages, page, 1, _HEAD_DIM), _SENTINEL).to(bf16)
    freq = torch.pow(0.5, torch.arange(_ROPE_DIM // 2, dtype=torch.float32) / 16.0)
    angle = torch.arange(_ROT_ROWS, dtype=torch.float32)[:, None] * freq[None, :] * 0.1
    rotary_cache = torch.cat([torch.cos(angle), torch.sin(angle)], dim=1).to(bf16)
    norm_weight = (torch.randn(_HEAD_DIM, generator=g) * 0.1).to(bf16)
    return {
        "raw_keys": raw_keys, "raw_positions": raw_positions, "state_cache": state_cache,
        "rope_cache": rope, "block_table": block_table, "token_to_req": token_to_req,
        "query_start_loc": query_start_loc, "logical_positions": logical,
        "compressed_slots": slot, "source_row_map": row_map, "compressed_cache": compressed_cache,
        "rotary_cache": rotary_cache, "norm_weight": norm_weight, "use_map": use_map,
    }


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== PyTorch golden reference（纯 torch，按源码契约逐行复算）=====
def _golden(c, norm_eps):
    head, half, ratio = _HEAD_DIM, _ROPE_DIM // 2, _RATIO
    bf16 = torch.bfloat16
    dims = torch.arange(head)
    partner_dims = torch.where(dims < half, dims + half, torch.where(dims < _ROPE_DIM, dims - half, dims))
    offsets = dims % half
    axis = torch.where((offsets % 3 == 1) & (offsets < 3 * _SECTIONS[1]), 1,
                       torch.where((offsets % 3 == 2) & (offsets < 3 * _SECTIONS[2]), 2, 0))
    raw = c["raw_keys"][:, 0, :].float()
    state = c["state_cache"][:, :, 0, :].float()
    rotary = c["rotary_cache"].float()
    weight = c["norm_weight"].float() + 1.0
    table = c["block_table"].flatten()
    num_req = c["query_start_loc"].numel() - 1
    num_rows = c["token_to_req"].numel()
    state_size = c["state_cache"].shape[1]
    num_slots = c["compressed_cache"].shape[0] * c["compressed_cache"].shape[1]
    page = c["compressed_cache"].shape[1]
    out = c["compressed_cache"].clone()
    zeros = torch.zeros(head)
    for r in range(num_rows):
        req = int(c["token_to_req"][r])
        ok_req = 0 <= req < num_req
        req = min(max(req, 0), num_req - 1)
        q0 = int(c["query_start_loc"][req]) if ok_req else 0
        q1 = int(c["query_start_loc"][req + 1]) if ok_req else 0
        end, slot = int(c["logical_positions"][r]), int(c["compressed_slots"][r])
        block = int(table[req * c["block_table"].stride(0)]) if ok_req else -1
        ok_block = 0 <= block < c["state_cache"].shape[0]
        chunk_start = end - (r - q0)
        valid = ok_req and q0 <= r < q1 and end >= ratio - 1 and 0 <= slot < num_slots
        acc, partner_acc = torch.zeros(head), torch.zeros(head)
        for pos in range(end - ratio + 1, end + 1):
            use_raw = pos >= chunk_start
            row = q0 + pos - chunk_start
            row_ok = q0 <= row < q1 and row < num_rows
            source = row
            if c["use_map"] and valid and use_raw and row_ok:
                source = int(c["source_row_map"][min(max(row, 0), num_rows - 1)])
            if use_raw:
                value = raw[source] if valid and row_ok and 0 <= source < raw.shape[0] else zeros
            else:
                value = state[block, max(pos, 0) % state_size] if valid and ok_block else zeros
            acc, partner_acc = acc + value, partner_acc + value[partner_dims]
        pooled = (acc / ratio).to(bf16).float()
        rsqrt = torch.rsqrt((pooled * pooled).sum() / head + norm_eps)
        normalized = (pooled * rsqrt * weight).to(bf16)
        partner_pooled = (partner_acc / ratio).to(bf16).float()
        partner = (partner_pooled * rsqrt * weight[partner_dims]).to(bf16)
        first = end - ratio + 1
        comps = [0, 0, 0]
        if c["rope_cache"] is not None:
            first_raw = first >= chunk_start
            frow = q0 + first - chunk_start
            frow_ok = q0 <= frow < q1 and frow < num_rows
            source = frow
            if c["use_map"] and valid and first_raw and frow_ok:
                source = int(c["source_row_map"][min(max(frow, 0), num_rows - 1)])
            for i in range(3):
                if first_raw:
                    comps[i] = int(c["raw_positions"][source, 0, i]) if valid and frow_ok and 0 <= source < raw.shape[0] else 0
                else:
                    comps[i] = int(c["rope_cache"][block, max(first, 0) % state_size, 0, i]) if valid and ok_block else 0
            position = torch.tensor(comps, dtype=torch.float32)[axis]
        else:
            position = torch.full((head,), float(first if valid else 0))
        position = position.clamp(0, _ROT_ROWS - 1).long()
        if valid:
            cos, sin = rotary[position, offsets], rotary[position, offsets + half]
        else:
            cos, sin = torch.ones(head), torch.zeros(head)
        product_cos = (normalized.float() * cos).to(bf16)
        product_sin = (partner.float() * sin).to(bf16)
        rotated = (product_cos.float() + torch.where(dims < half, -product_sin.float(), product_sin.float())).to(bf16)
        values = torch.where(dims < _ROPE_DIM, rotated, normalized)
        if 0 <= slot < num_slots:
            out[slot // page, slot % page, 0, :] = values
    return out


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(req_lens=[6, 5], starts=[10, 3], table=[-1, -1], state_size=4, page=3,
                          pages=2, rule_slots=[5, 0, 3], norm_eps=1e-6, seed=1),
                     id="rope_positions_two_requests_tail"),
        pytest.param(dict(req_lens=[20], starts=[3], table=[1], state_size=6, page=4, pages=2,
                          rule_slots=[6, 1, 4, 0, 7], rope_cache=False, norm_eps=1e-6, seed=2),
                     id="state_ring_without_rope_cache"),
        pytest.param(dict(req_lens=[9, 9], starts=[1, 5], table=[0, 1], state_size=5, page=4, pages=2,
                          rule_slots=[0, 5, 2, 4], slot_overrides={0: 7, 17: 8}, pad_rows=(8,),
                          use_map=True, pos_dtype=torch.int64, strided=True, norm_eps=1e-5, seed=3),
                     id="source_row_map_multi_page_zero_owner"),
    ],
)
def test_compress_qsa_groups_norm_mrope_store_kernel(case):
    spec = {k: v for k, v in case.items() if k not in ("norm_eps", "seed")}
    cpu = _build(**spec, seed=case["seed"])
    expected = _golden(cpu, case["norm_eps"])
    dev = {k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else v) for k, v in cpu.items()}
    dev["raw_keys"] = dev["raw_keys"][:, :1, :]
    _launch(dev["raw_keys"], dev["raw_positions"], dev["state_cache"], dev["rope_cache"],
            dev["block_table"], dev["token_to_req"], dev["query_start_loc"],
            dev["logical_positions"], dev["compressed_slots"], dev["source_row_map"],
            dev["norm_weight"], dev["rotary_cache"], dev["compressed_cache"], case["norm_eps"])
    torch.npu.synchronize()
    actual = dev["compressed_cache"].cpu()
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# 性能用例：复用 Q1TritonKernel/test_common.py 的 profiling_test（Q4 格式）
#   NPU  -> torch_npu.profiler，产出 ./result_dir/.../kernel_details.csv
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# 必须与精度用例的 parametrize 完全一致：同参数、同数量、同顺序
_CASES = [
    pytest.param(dict(req_lens=[6, 5], starts=[10, 3], table=[-1, -1], state_size=4, page=3,
                      pages=2, rule_slots=[5, 0, 3], norm_eps=1e-6, seed=1),
                 id="rope_positions_two_requests_tail"),
    pytest.param(dict(req_lens=[20], starts=[3], table=[1], state_size=6, page=4, pages=2,
                      rule_slots=[6, 1, 4, 0, 7], rope_cache=False, norm_eps=1e-6, seed=2),
                 id="state_ring_without_rope_cache"),
    pytest.param(dict(req_lens=[9, 9], starts=[1, 5], table=[0, 1], state_size=5, page=4, pages=2,
                      rule_slots=[0, 5, 2, 4], slot_overrides={0: 7, 17: 8}, pad_rows=(8,),
                      use_map=True, pos_dtype=torch.int64, strided=True, norm_eps=1e-5, seed=3),
                 id="source_row_map_multi_page_zero_owner"),
]


def _make_perf_inputs(case, device):
    """按精度用例 _build 的构造方式（同 seed/dtype/数值范围）直接建在目标设备上。"""
    req_lens, starts, table = case["req_lens"], case["starts"], case["table"]
    state_size, page, pages = case["state_size"], case["page"], case["pages"]
    rule_slots = case["rule_slots"]
    rope_cache = case.get("rope_cache", True)
    use_map = case.get("use_map", False)
    slot_overrides = case.get("slot_overrides")
    pad_rows = case.get("pad_rows", ())
    pos_dtype = case.get("pos_dtype", torch.int32)
    strided = case.get("strided", False)
    torch.manual_seed(case["seed"])
    bf16 = torch.bfloat16
    rows = sum(req_lens)
    src = rows + (3 if use_map else 0)
    token_to_req = torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(req_lens)])
    query_start_loc = torch.zeros(len(req_lens) + 1, dtype=torch.int32)
    for i, n in enumerate(req_lens):
        query_start_loc[i + 1] = query_start_loc[i] + n
    logical = torch.cat([torch.arange(s, s + n, dtype=torch.int32) for s, n in zip(starts, req_lens)])
    slot = torch.full((rows,), -1, dtype=torch.int32)
    rule = iter(rule_slots)
    for r in range(rows):
        if (int(logical[r]) + 1) % _RATIO == 0:
            slot[r] = next(rule)
    for r, s in (slot_overrides or {}).items():
        slot[r] = s
    for r in pad_rows:
        token_to_req[r] = -1
    # strided 时保留 [src, 2, 128] 的稠密底座，切 [:, :1, :] 得到 stride(0)=256
    raw_keys = torch.randn((src, 2 if strided else 1, _HEAD_DIM), device=device).to(bf16)
    pos_rows = src if (use_map and rope_cache) else rows
    raw_positions = torch.randint(0, _ROT_ROWS, (pos_rows, 1, 3), device=device).to(pos_dtype)
    num_blocks = max(max(table) + 1, 1)
    state_cache = torch.randn((num_blocks, state_size, 1, _HEAD_DIM), device=device).to(bf16)
    rope = (torch.randint(0, _ROT_ROWS, (num_blocks, state_size, 1, 3), device=device)
            if rope_cache else None)
    row_map = torch.randperm(src, device=device) if use_map else None
    block_table = torch.tensor(table, dtype=torch.int32, device=device).reshape(len(table), 1)
    compressed_cache = torch.full((pages, page, 1, _HEAD_DIM), _SENTINEL, dtype=bf16, device=device)
    freq = torch.pow(0.5, torch.arange(_ROPE_DIM // 2, dtype=torch.float32, device=device) / 16.0)
    angle = torch.arange(_ROT_ROWS, dtype=torch.float32, device=device)[:, None] * freq[None, :] * 0.1
    rotary_cache = torch.cat([torch.cos(angle), torch.sin(angle)], dim=1).to(bf16)
    norm_weight = (torch.randn(_HEAD_DIM, device=device) * 0.1).to(bf16)
    raw_keys = raw_keys[:, :1, :]
    return (raw_keys, raw_positions, state_cache, rope, block_table, token_to_req,
            query_start_loc, logical, slot, row_map, norm_weight, rotary_cache,
            compressed_cache)


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_compress_qsa_groups_norm_mrope_store_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch。"""
    device = torch.device(DEVICE)
    device_type = device.type
    inputs = _make_perf_inputs(case, device)

    def fn_triton():
        _launch(*inputs, case["norm_eps"])

    fn_triton()  # 预热一次（触发编译缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
