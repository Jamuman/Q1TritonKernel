# SPDX-License-Identifier: Apache-2.0
"""_build_qsa_metadata_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/common/qsa_indexer.py#L210
Local source: upstream_repos/vllm/vllm/models/qwen4_exp/common/qsa_indexer.py#L208 (commit 59e27f2)
Semantics: 由 query_start_loc[num_reqs+1]、seq_lens[num_reqs]、block_table、common slot mapping 构造 QSA 元数据：token_to_req（最后一个 qsl[r] <= token 的 request，padding 为 0）、logical_positions = seq_len - query_len + within - 偏移（padding 为 -1）、visible_blocks = clamp(min((pos+1)//ratio, seq_len//ratio), 0)；slot_mapping 按 circular_buffer_size>0（环形缓冲，仅最近 ring 大小窗口内有效）或 compress_ratio!=1（仅压缩组边界 token，经 block_table 映射，common slot<0 / 空块 为 -1）写入，其余 -1；可选 k_work_metadata[work, 2] = (request, request 内工作序号)，非活跃项 -1。
Generalization: 3 个变体：环形缓冲（ratio=1, circular_buffer_size=4）含空 request、超出 ring 窗口的历史 token、块 0 的 dummy request、无 k_work；压缩缓存 ratio=4/storage_block_size=2，覆盖空块 -1、common slot 为 -1、k_work_metadata；压缩缓存 ratio=2/storage_block_size=4，含 padding token（num_tokens > num_mapped）、转置 block_table（stride(1)!=1）、request_capacity>num_reqs 的 scan padding。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: launch_pdl=False、TOKEN_BLOCK_SIZE=128、WORK_BLOCK_SIZE=256、num_warps=4 与上游 _launch_qsa_metadata_kernel 一致；launcher 依赖的 vllm 内部类型（CommonAttentionMetadata、cdiv）以纯 tensor 参数和 triton.cdiv 替代；golden 为纯 torch 逐 token 复刻，整数输出精确比较；仅组合上游实际使用的 (ring, ratio=1, 无 k_work) 与 (非 ring, ratio!=1, 带 k_work) 两种分支；分配锚点 L210 位于装饰器内，装饰器实际起始于 L208。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
import math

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
# ----- upstream_repos/vllm/vllm/models/qwen4_exp/common/qsa_indexer.py#L208-L398 -----
@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "max_num_work",
        "num_search_steps",
        "work_search_steps",
    ]
)
def _build_qsa_metadata_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    common_slot_mapping_ptr,
    block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    visible_blocks_ptr,
    slot_mapping_ptr,
    k_work_metadata_ptr,
    block_table_stride_0: tl.constexpr,
    block_table_stride_1: tl.constexpr,
    num_reqs,
    num_tokens,
    max_num_work,
    num_search_steps,
    work_search_steps,
    storage_block_size: tl.constexpr,
    compress_ratio: tl.constexpr,
    circular_buffer_size: tl.constexpr,
    num_block_table_columns: tl.constexpr,
    launch_pdl: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
    REQUEST_SCAN_SIZE: tl.constexpr,
    WORK_BLOCK_SIZE: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    pid = tl.program_id(0)
    # Read the mapped-token count on device so that a replayed CUDA graph sees
    # the padding of the replayed batch, not of the captured one.
    num_mapped_tokens = tl.load(query_start_loc_ptr + num_reqs)
    token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    store_mask = token_idx < num_tokens
    mapped = token_idx < num_mapped_tokens
    search_token_idx = tl.minimum(token_idx, num_mapped_tokens - 1)
    request_idx = tl.zeros((TOKEN_BLOCK_SIZE,), tl.int32)
    # Find the last query start at or before each token. The dynamic loop avoids
    # compiling a kernel variant for every ceil(log2(num_reqs)).
    for step in tl.range(0, num_search_steps):
        candidate = request_idx + (1 << (num_search_steps - step - 1))
        valid_candidate = candidate < num_reqs
        candidate_start = tl.load(
            query_start_loc_ptr + candidate,
            mask=valid_candidate,
            other=num_mapped_tokens + 1,
        )
        advance = valid_candidate & (candidate_start <= search_token_idx)
        request_idx = tl.where(advance, candidate, request_idx)
    query_start = tl.load(query_start_loc_ptr + request_idx, mask=mapped, other=0)
    query_end = tl.load(query_start_loc_ptr + request_idx + 1, mask=mapped, other=0)
    seq_len = tl.load(seq_lens_ptr + request_idx, mask=mapped, other=0)
    logical_position = seq_len - (query_end - query_start) + token_idx - query_start
    logical_position = tl.where(mapped, logical_position, -1)
    tl.store(
        token_to_req_ptr + token_idx,
        tl.where(mapped, request_idx, 0),
        mask=store_mask,
    )
    tl.store(
        logical_positions_ptr + token_idx,
        logical_position,
        mask=store_mask,
    )
    visible_blocks = tl.maximum(
        0,
        tl.minimum(
            (logical_position + 1) // compress_ratio,
            seq_len // compress_ratio,
        ),
    ).to(tl.int32)
    tl.store(visible_blocks_ptr + token_idx, visible_blocks, mask=store_mask)

    # circular_buffer_size is constexpr, so each builder instance compiles out
    # the other QSA cache owner's slot-mapping rule.
    if circular_buffer_size > 0:
        valid = (
            mapped
            & (logical_position >= 0)
            & (token_idx + circular_buffer_size >= query_end)
            & (num_block_table_columns > 0)
        )
        physical_block = tl.load(
            block_table_ptr + request_idx * block_table_stride_0,
            mask=valid,
            other=-1,
        )
        # Dummy and padding requests own no ring and sit on the null block.
        valid &= physical_block > 0
        slot = physical_block * circular_buffer_size + (
            logical_position % circular_buffer_size
        )
    elif compress_ratio != 1:
        compressed_position = tl.maximum(logical_position, 0) // compress_ratio
        logical_block = compressed_position // storage_block_size
        valid = (
            mapped
            & (logical_position >= 0)
            & ((logical_position + 1) % compress_ratio == 0)
            & (logical_block < num_block_table_columns)
        )
        physical_block = tl.load(
            block_table_ptr
            + request_idx * block_table_stride_0
            + logical_block * block_table_stride_1,
            mask=valid,
            other=-1,
        )
        valid &= physical_block >= 0
        valid &= (
            tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1) >= 0
        )
        slot = physical_block * storage_block_size + (
            compressed_position % storage_block_size
        )
    if (circular_buffer_size > 0) or (compress_ratio != 1):
        tl.store(
            slot_mapping_ptr + token_idx,
            tl.where(valid, slot, -1),
            mask=store_mask,
        )
    work_tile_start = pid * WORK_BLOCK_SIZE
    has_work_tile = work_tile_start < max_num_work
    if k_work_metadata_ptr is not None and has_work_tile:
        # Every work CTA builds the request prefix in registers. Recomputing this
        # small vector lets CTAs write disjoint work tiles without a grid barrier.
        requests = tl.arange(0, REQUEST_SCAN_SIZE)
        valid_request = requests < num_reqs
        request_query_start = tl.load(
            query_start_loc_ptr + requests, mask=valid_request, other=0
        )
        request_query_end = tl.load(
            query_start_loc_ptr + requests + 1, mask=valid_request, other=0
        )
        request_seq_len = tl.load(seq_lens_ptr + requests, mask=valid_request, other=0)
        request_query_len = request_query_end - request_query_start
        chunk_start = request_seq_len - request_query_len
        num_groups = request_seq_len // compress_ratio - chunk_start // compress_ratio
        # Nonempty requests need one item even without a completed compression
        # group because work item zero also commits the current raw-K suffix.
        work_counts = tl.where(request_query_len > 0, tl.maximum(num_groups, 1), 0)
        work_ends = tl.cumsum(tl.where(valid_request, work_counts, 0), axis=0)
        total_work = tl.sum(tl.where(valid_request, work_counts, 0), axis=0)
        work_offsets = tl.arange(0, WORK_BLOCK_SIZE)
        work = work_tile_start + work_offsets
        in_bounds = work < max_num_work
        active = in_bounds & (work < total_work)
        request = tl.zeros((WORK_BLOCK_SIZE,), dtype=tl.int32)
        # Request zero starts at zero for every active work item. Descending
        # steps find the last request starting at or before this item.
        for step_idx in tl.range(0, work_search_steps):
            step = 1 << (work_search_steps - step_idx - 1)
            candidate = request + step
            valid_candidate = candidate < num_reqs
            candidate_start = tl.gather(work_ends, candidate - 1, 0)
            advance = active & valid_candidate & (candidate_start <= work)
            request = tl.where(advance, candidate, request)

        if launch_pdl:
            # Let the dependent grid start launch setup while these CTAs finish
            # stores; its gdc_wait still orders access to the completed metadata.
            tl.extra.cuda.gdc_launch_dependents()

        owner_work_start = tl.gather(work_ends, tl.maximum(request - 1, 0), 0)
        owner_work_start = tl.where(request == 0, 0, owner_work_start)
        work_in_request = work - owner_work_start
        tl.store(
            k_work_metadata_ptr + work * 2,
            tl.where(active, request, -1),
            mask=in_bounds,
        )
        tl.store(
            k_work_metadata_ptr + work * 2 + 1,
            tl.where(active, work_in_request, -1),
            mask=in_bounds,
        )

    else:
        if launch_pdl:
            # A dependent grid launches only after every CTA has signaled.
            tl.extra.cuda.gdc_launch_dependents()



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 _launch_qsa_metadata_kernel 的启动逻辑；launch_pdl=False）=====
def _launch_metadata(query_start_loc, seq_lens, common_slot_mapping, block_table,
                     token_to_req, logical_positions, visible_blocks, slot_mapping,
                     k_work_metadata, storage_block_size, compress_ratio,
                     circular_buffer_size, request_capacity=None):
    num_tokens = token_to_req.shape[0]
    num_reqs = query_start_loc.shape[0] - 1
    assert num_reqs > 0
    if k_work_metadata is not None:
        if request_capacity is None:
            request_capacity = num_reqs
        assert request_capacity >= num_reqs
        # Pad for tl.arange while keeping the scan width stable across live batches.
        request_scan_size = 1 << int(math.ceil(math.log2(request_capacity)))
        max_num_work = k_work_metadata.shape[0]
    else:
        request_scan_size = 1
        max_num_work = 0
    num_search_steps = int(math.ceil(math.log2(num_reqs)))
    work_search_steps = int(math.ceil(math.log2(num_reqs)))
    num_token_blocks = triton.cdiv(num_tokens, 128)
    num_work_blocks = (
        triton.cdiv(max_num_work, 256) if k_work_metadata is not None else 0
    )
    _build_qsa_metadata_kernel[(max(num_token_blocks, num_work_blocks, 1),)](
        query_start_loc,
        seq_lens,
        common_slot_mapping,
        block_table,
        token_to_req,
        logical_positions,
        visible_blocks,
        slot_mapping,
        k_work_metadata,
        block_table.stride(0),
        block_table.stride(1),
        num_reqs,
        num_tokens,
        max_num_work,
        num_search_steps,
        work_search_steps,
        storage_block_size,
        compress_ratio,
        circular_buffer_size,
        block_table.shape[1],
        launch_pdl=False,
        TOKEN_BLOCK_SIZE=128,
        REQUEST_SCAN_SIZE=request_scan_size,
        WORK_BLOCK_SIZE=256,
        num_warps=4,
    )


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_metadata(qsl, seq_lens, common_slot_mapping, block_table, num_tokens,
                     storage_block_size, compress_ratio, circular_buffer_size,
                     max_num_work):
    """纯 torch 复刻 kernel 契约：token_to_req / logical_positions / visible_blocks /
    slot_mapping / k_work_metadata（整数输出，供精确比较）。"""
    num_reqs = qsl.numel() - 1
    num_mapped = int(qsl[num_reqs])
    token = torch.arange(num_tokens, dtype=torch.int64)
    mapped = token < num_mapped
    search = torch.minimum(token, torch.tensor(max(num_mapped - 1, 0)))
    request = torch.zeros(num_tokens, dtype=torch.int64)
    for cand in range(num_reqs):
        request = torch.where(int(qsl[cand]) <= search, cand, request)
    q_start, q_end, seq_len = qsl[request], qsl[request + 1], seq_lens[request]
    position = seq_len - (q_end - q_start) + token - q_start
    position = torch.where(mapped, position, torch.full_like(position, -1))
    token_to_req = torch.where(mapped, request, torch.zeros_like(request)).to(torch.int32)
    visible = torch.clamp(torch.minimum((position + 1) // compress_ratio,
                                        seq_len // compress_ratio), min=0).to(torch.int32)
    slots = torch.full((num_tokens,), -1, dtype=torch.int64)
    if circular_buffer_size > 0:
        valid = mapped & (position >= 0) & (token + circular_buffer_size >= q_end)
        valid = valid & (block_table.shape[1] > 0)
        block = torch.where(valid, block_table[request, 0].long(), -1)
        valid = valid & (block > 0)
        slot = block * circular_buffer_size + position.clamp_min(0) % circular_buffer_size
        slots = torch.where(valid, slot, torch.full_like(slot, -1))
    elif compress_ratio != 1:
        compressed = position.clamp_min(0) // compress_ratio
        logical_block = compressed // storage_block_size
        valid = mapped & (position >= 0) & ((position + 1) % compress_ratio == 0)
        valid = valid & (logical_block < block_table.shape[1])
        column = logical_block.clamp(max=block_table.shape[1] - 1)
        block = torch.where(valid, block_table[request, column].long(), -1)
        common = torch.where(mapped, common_slot_mapping[token], torch.tensor(-1))
        valid = valid & (block >= 0) & (common >= 0)
        slot = block * storage_block_size + compressed % storage_block_size
        slots = torch.where(valid, slot, torch.full_like(slot, -1))
    work = None
    if max_num_work > 0:
        query_len = qsl[1:] - qsl[:-1]
        chunk_start = seq_lens - query_len
        groups = seq_lens // compress_ratio - chunk_start // compress_ratio
        counts = torch.where(query_len > 0, groups.clamp_min(1), torch.zeros_like(groups))
        ends = torch.cumsum(counts, 0)
        item = torch.arange(max_num_work, dtype=torch.int64)
        active = item < int(ends[-1])
        owner = torch.zeros(max_num_work, dtype=torch.int64)
        for cand in range(1, num_reqs):
            owner = torch.where(active & (int(ends[cand - 1]) <= item), cand, owner)
        previous = ends[(owner - 1).clamp_min(0)]
        owner_start = torch.where(owner == 0, torch.zeros_like(owner), previous)
        minus_one = torch.full_like(owner, -1)
        work = torch.stack((torch.where(active, owner, minus_one),
                            torch.where(active, item - owner_start, minus_one)), dim=1)
        work = work.to(torch.int32)
    return token_to_req, position, visible, slots, work


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _k_work_capacity(num_tokens, num_reqs, compress_ratio):
    return (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=22)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(qsl=[0, 3, 3, 11], seq_lens=[10, 5, 20], num_tokens=11, ratio=1,
                 storage=1, ring=4, table=[[2, 0, 0], [0, 0, 0], [5, 0, 0]],
                 common=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], capacity=None,
                 strided=False, k_work=False),
            id="ring_cache_cr1_empty_request_ring_window",
        ),
        pytest.param(
            dict(qsl=[0, 2, 2, 6, 9], seq_lens=[13, 3, 12, 12], num_tokens=9, ratio=4,
                 storage=2, ring=0, table=[[1, 2], [0, 3], [0, 4], [5, -1]],
                 common=[0, 1, 2, 3, -1, 5, 6, 7, 8], capacity=None,
                 strided=False, k_work=True),
            id="compressed_cr4_null_block_common_guard_kwork",
        ),
        pytest.param(
            dict(qsl=[0, 3, 6, 8], seq_lens=[5, 7, 40], num_tokens=10, ratio=2,
                 storage=4, ring=0, table=None, common=None, capacity=4,
                 strided=True, k_work=True),
            id="compressed_cr2_padded_tokens_strided_table_scan_pad",
        ),
    ],
)
def test_build_qsa_metadata_kernel(case):
    gen = torch.Generator().manual_seed(1234)
    qsl = torch.tensor(case["qsl"], dtype=torch.int32)
    seq_lens = torch.tensor(case["seq_lens"], dtype=torch.int32)
    num_reqs, num_tokens = qsl.numel() - 1, case["num_tokens"]
    ratio, ring = case["ratio"], case["ring"]
    if case["table"] is None:
        # 转置视图：block_table.stride(1) != 1
        table = torch.randint(0, 8, (4, num_reqs), dtype=torch.int32, generator=gen).t()
        table[1, 0] = -1
    else:
        table = torch.tensor(case["table"], dtype=torch.int32)
    if case["common"] is None:
        common = torch.arange(num_tokens, dtype=torch.int64)
    else:
        common = torch.tensor(case["common"], dtype=torch.int64)
    max_work = _k_work_capacity(num_tokens, num_reqs, ratio) if case["k_work"] else 0
    k_work = torch.full((max_work, 2), -7, dtype=torch.int32) if case["k_work"] else None
    outputs = (
        torch.full((num_tokens,), -7, dtype=torch.int32),
        torch.full((num_tokens,), -7, dtype=torch.int64),
        torch.full((num_tokens,), -7, dtype=torch.int32),
        torch.full((num_tokens,), -7, dtype=torch.int64),
    )
    qsl, seq_lens, table, common = (t.to(DEVICE) for t in (qsl, seq_lens, table, common))
    token_to_req, positions, visible, slots = (t.to(DEVICE) for t in outputs)
    k_work = k_work.to(DEVICE) if k_work is not None else None
    _launch_metadata(qsl, seq_lens, common, table, token_to_req, positions, visible,
                     slots, k_work, case["storage"], ratio, ring, case["capacity"])
    torch.cuda.synchronize()

    expected = _golden_metadata(qsl.cpu(), seq_lens.cpu(), common.cpu(), table.cpu(),
                                num_tokens, case["storage"], ratio, ring, max_work)
    actual = (token_to_req.cpu(), positions.cpu(), visible.cpu(), slots.cpu())
    assert token_to_req.dtype == torch.int32 and positions.dtype == torch.int64
    assert visible.dtype == torch.int32 and slots.dtype == torch.int64
    for act, exp in zip(actual, expected):
        assert act.shape == (num_tokens,)
        # 元数据/索引输出：精确相等
        torch.testing.assert_close(act, exp, rtol=0, atol=0)
    if k_work is None:
        assert expected[4] is None
    else:
        assert k_work.shape == (max_work, 2) and k_work.dtype == torch.int32
        torch.testing.assert_close(k_work.cpu(), expected[4], rtol=0, atol=0)
