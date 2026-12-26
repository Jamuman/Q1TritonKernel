# SPDX-License-Identifier: Apache-2.0
"""_pack_qsa_group_indices_and_store_kv_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/qsa.py#L860
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/qsa.py#L860 (commit ce2c39a)
上游参考: test_npu/upstream/vllm_ascend__test_qsa_packed_cache_store.py
  （vllm-ascend 的 qsa packed cache store 上游测试移植；该文件只通过 qsa 的整条 wrapper
  pack_qsa_group_indices_npu / qsa_store_cache_rows / qsa_store_key_position_rows /
  qsa_store_packed_key_position_rows / qsa_store_kv_rows 端到端验证多 kernel 链路与输入布局校验，
  无法拆成只测本 kernel 的用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_npu/088_test__pack_qsa_group_indices_and_store_kv_kernel.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: 每个 query 行并行一个 program，融合两段工作。(1) 选择打包：把 indexer 选中的 LI-v2 压缩组 id（前 BLOCK_TOPK 列，仅列号 < min((query_position+1)//COMPRESS_RATIO, seq_len//COMPRESS_RATIO, BLOCK_TOPK) 有效）与当前未压缩组的 tail token 位置（后 COMPRESS_RATIO-1 列，值为 tail_start + offset）打包成 OUTPUT_WIDTH = BLOCK_TOPK + COMPRESS_RATIO-1 宽的 int32 缓冲，无效项写 -1。(2) KV 写入：对 row < num_store_rows 的行，按 slot_mapping 把 K/V 行（2D [rows, KV_WIDTH] 或 3D 单头）写入 [num_blocks, PAGE_SIZE, 1, KV_WIDTH] 布局的 paged KV cache（block = slot // PAGE_SIZE, token = slot % PAGE_SIZE）；slot < 0、slot 越界或 source row 无效时跳过写入；USE_SOURCE_ROW_MAP 时 source row 取自 int64 行映射，否则等于 row。
Generalization: 3 个变体：COMPRESS_RATIO 4/8、BLOCK_TOPK 4/3/8、KV_WIDTH 64/96/32、PAGE_SIZE 4/8、num_blocks 2/3；KV dtype bf16/fp16/fp32；slot dtype int64/int32；2D 与 3D 单头 K/V；strided sequence_lengths / block_indices / K/V 列视图；无行映射（source row = row，store 行数多于或少于 selection 行数）与 int64 source_row_map（含 -1 和越界项）；slot 为 -1 与越界的跳过分支；token_to_req = -1 的 padding 行；tail 为空/部分/满，以及组数受 query 位置或序列长度截断。所有输出均为索引拷贝或位拷贝，精确比较（rtol = atol = 0）。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: kernel 仅使用标准 Triton API（program_id/arange/带 mask 的 load-store/minimum/maximum/where），未使用 Ascend 专有 Triton 特性。launcher 照搬上游 pack_qsa_group_indices_npu 的 fused K/V 分支（grid = (max(rows, num_updates),)，num_warps=4，无 autotune）。K/V cache 预填哨兵值 7.0 以校验未写入位置保持不变。未实跑（本机无 NPU）。
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_pack_qsa_group_indices_and_store_kv_performance，参数化用例与精度用例完全一致
  （同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例 _build 的构造方式
  （seed=20261225、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用 _launch launcher
  （不含 golden/断言），热身一次后统一交给
  test_common.profiling_test(fn_triton, device_type, torch.device(DEVICE)) 采集，
  device_type 为目标设备类型字符串；_profiling_test 不可用或无设备时 skip。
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
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/qsa.py#L859-L977 -----
@triton.jit
def _pack_qsa_group_indices_and_store_kv_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    source_row_map_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    stride_key_row,
    stride_key_dim,
    stride_value_row,
    stride_value_dim,
    stride_key_cache_block,
    stride_key_cache_token,
    stride_key_cache_dim,
    stride_value_cache_block,
    stride_value_cache_token,
    stride_value_cache_dim,
    rows,
    num_store_rows,
    num_requests,
    num_blocks,
    source_rows,
    PAGE_SIZE: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    # A fused launch spans both worklists. Mask selection rows independently of cache writes.
    selection_row = row < rows
    query_position = tl.load(query_positions_ptr + row, mask=selection_row, other=0)
    request = tl.load(token_to_req_ptr + row, mask=selection_row, other=-1)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request * stride_sequence_lengths,
        mask=selection_row & (request >= 0) & (request < num_requests),
        other=0,
    )
    complete_groups = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    complete_groups = tl.maximum(complete_groups, 0).to(tl.int32)
    is_group = columns < BLOCK_TOPK
    safe_group_column = tl.minimum(columns, BLOCK_TOPK - 1)
    group = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_group_column * stride_blocks_column,
        mask=selection_row & (columns < OUTPUT_WIDTH) & is_group & (columns < complete_groups),
        other=-1,
    )
    tail_offset = columns - BLOCK_TOPK
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = tl.minimum((query_position + 1) - tail_start, COMPRESS_RATIO - 1)
    valid_tail_count = tl.maximum(tl.minimum(tail_count, sequence_length - tail_start), 0).to(tl.int32)
    tail = tail_start.to(tl.int32) + tail_offset
    valid_tail = (~is_group) & (tail_offset >= 0) & (tail_offset < valid_tail_count)
    packed = tl.where(is_group, group, tl.where(valid_tail, tail, -1))
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        packed,
        mask=selection_row & (columns < OUTPUT_WIDTH),
    )

    store_row = row < num_store_rows
    slot = tl.load(slots_ptr + row, mask=store_row, other=-1)
    source_row = row
    if USE_SOURCE_ROW_MAP:
        source_row = tl.load(source_row_map_ptr + row, mask=store_row, other=-1)
    source_valid = store_row & (source_row >= 0) & (source_row < source_rows)
    safe_source_row = tl.minimum(tl.maximum(source_row, 0), source_rows - 1).to(tl.int64)
    cache_capacity = num_blocks * PAGE_SIZE
    valid_slot = store_row & (slot >= 0) & (slot < cache_capacity)
    safe_slot = tl.minimum(tl.maximum(slot, 0), cache_capacity - 1).to(tl.int64)
    block = safe_slot // PAGE_SIZE
    token = safe_slot % PAGE_SIZE
    key_values = tl.load(
        key_ptr + safe_source_row * stride_key_row + columns * stride_key_dim,
        mask=source_valid & (columns < KV_WIDTH),
        other=0,
    )
    value_values = tl.load(
        value_ptr + safe_source_row * stride_value_row + columns * stride_value_dim,
        mask=source_valid & (columns < KV_WIDTH),
        other=0,
    )
    tl.store(
        key_cache_ptr
        + block * stride_key_cache_block
        + token * stride_key_cache_token
        + columns * stride_key_cache_dim,
        key_values,
        mask=valid_slot & source_valid & (columns < KV_WIDTH),
    )
    tl.store(
        value_cache_ptr
        + block * stride_value_cache_block
        + token * stride_value_cache_token
        + columns * stride_value_cache_dim,
        value_values,
        mask=valid_slot & source_valid & (columns < KV_WIDTH),
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
SENTINEL = 7.0


def _launch(case, t):
    """Fused K/V-store launch path of upstream pack_qsa_group_indices_npu (grid/strides/constexprs copied)."""
    ratio, topk = case["ratio"], case["topk"]
    block_topk, width = topk // ratio, topk // ratio + ratio - 1
    key, value = t["key"], t["value"]
    if key.ndim == 3:
        key, value = key[:, 0], value[:, 0]
    slots, row_map = t["slots"], t["row_map"]
    rows = t["block_indices"].shape[0]
    out = torch.empty((rows, width), dtype=torch.int32, device=t["block_indices"].device)
    source_rows = min(key.shape[0], value.shape[0])
    if row_map is None:
        num_updates, map_arg = min(slots.shape[0], source_rows), slots
    else:
        num_updates, map_arg = slots.shape[0], row_map
    block_size = triton.next_power_of_2(max(width, key.shape[1]))
    _pack_qsa_group_indices_and_store_kv_kernel[(max(rows, num_updates),)](
        t["block_indices"], t["query_positions"], t["sequence_lengths"], t["token_to_req"], out,
        key, value, t["key_cache"], t["value_cache"], slots, map_arg,
        t["block_indices"].stride(0), t["block_indices"].stride(1), t["sequence_lengths"].stride(0),
        out.stride(0), out.stride(1), key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        t["key_cache"].stride(0), t["key_cache"].stride(1), t["key_cache"].stride(3),
        t["value_cache"].stride(0), t["value_cache"].stride(1), t["value_cache"].stride(3),
        rows, num_updates, t["sequence_lengths"].shape[0], t["key_cache"].shape[0], source_rows,
        PAGE_SIZE=t["key_cache"].shape[1], BLOCK_TOPK=block_topk, COMPRESS_RATIO=ratio,
        OUTPUT_WIDTH=width, KV_WIDTH=key.shape[1], BLOCK_SIZE=block_size,
        USE_SOURCE_ROW_MAP=row_map is not None, num_warps=4,
    )
    return out


def _golden_packed(case, t):
    """Pure-torch replay of the selection half: group ids then the open-group tail, -1 for invalid slots."""
    ratio, topk = case["ratio"], case["topk"]
    block_topk = topk // ratio
    qp, req = t["query_positions"].long(), t["token_to_req"].long()
    seq_all, nreq = t["sequence_lengths"].long(), t["sequence_lengths"].shape[0]
    valid_req = (req >= 0) & (req < nreq)
    seq = torch.where(valid_req, seq_all[req.clamp(min=0)], torch.zeros_like(qp))
    complete = torch.minimum(torch.minimum((qp + 1) // ratio, seq // ratio), torch.tensor(block_topk))
    complete = complete.clamp(min=0)
    group = t["block_indices"].long().clone()
    group[torch.arange(block_topk)[None, :] >= complete[:, None]] = -1
    tail_start = (qp + 1) // ratio * ratio
    tail_count = torch.minimum(qp + 1 - tail_start, torch.tensor(ratio - 1))
    tail_valid = torch.minimum(tail_count, seq - tail_start).clamp(min=0)
    tail_off = torch.arange(ratio - 1)
    tail = tail_start[:, None] + tail_off[None, :]
    tail[tail_off[None, :] >= tail_valid[:, None]] = -1
    return torch.cat([group, tail], dim=1).to(torch.int32)


def _golden_kv(t, source_rows):
    """Pure-torch replay of the cache half: key/source rows are scattered into sentinel-filled caches."""
    key, value = t["key"], t["value"]
    if key.ndim == 3:
        key, value = key[:, 0], value[:, 0]
    exp_k = torch.full_like(t["key_cache"], SENTINEL)
    exp_v = torch.full_like(t["value_cache"], SENTINEL)
    page = t["key_cache"].shape[1]
    capacity = t["key_cache"].shape[0] * page
    slots = t["slots"]
    src = torch.arange(slots.shape[0], device=slots.device) if t["row_map"] is None else t["row_map"].long()
    keep = (slots >= 0) & (slots < capacity) & (src >= 0) & (src < source_rows)
    s, r = slots.long()[keep], src[keep]
    exp_k[s // page, s % page, 0, :] = key[r]
    exp_v[s // page, s % page, 0, :] = value[r]
    return exp_k, exp_v


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _build(case):
    """Build the minimal legal inputs on DEVICE (query positions stay inside their sequence)."""
    g = torch.Generator().manual_seed(20261225)
    cr, bt = case["ratio"], case["topk"] // case["ratio"]
    d, page, dtype = case["dim"], case["page"], case["dtype"]
    rows, kv_rows = case["rows"], case["kv_rows"]
    seq = torch.tensor(case["seq"], dtype=torch.int32)
    req = torch.tensor(case["req"], dtype=torch.int32)
    groups = (seq // cr)[req.long().clamp(min=0)].clamp(min=1)
    bi = torch.randint(0, 64, (rows, bt + 3), dtype=torch.int32, generator=g)
    bi = torch.remainder(bi, groups[:, None]).to(DEVICE)
    block_indices = bi[:, 1:bt + 1] if case.get("strided_bi") else bi[:, :bt].contiguous()
    if case.get("strided_seq"):
        wide = torch.zeros((seq.shape[0], 2), dtype=torch.int32, device=DEVICE)
        wide[:, 1] = seq.to(DEVICE)
        sequence_lengths = wide[:, 1]
    else:
        sequence_lengths = seq.to(DEVICE)
    pad = 5 if case.get("strided_kv") else 0
    key = torch.randn(kv_rows, d + pad, generator=g)[:, pad:].to(dtype).to(DEVICE)
    value = torch.randn(kv_rows, d + pad, generator=g)[:, pad:].to(dtype).to(DEVICE)
    if case.get("kv3d"):
        key, value = key.unsqueeze(1), value.unsqueeze(1)
    cache_shape = (case["blocks"], page, 1, d)
    return dict(
        block_indices=block_indices, query_positions=torch.tensor(case["qp"], dtype=torch.int32, device=DEVICE),
        sequence_lengths=sequence_lengths, token_to_req=req.to(DEVICE), key=key, value=value,
        key_cache=torch.full(cache_shape, SENTINEL, dtype=dtype, device=DEVICE),
        value_cache=torch.full(cache_shape, SENTINEL, dtype=dtype, device=DEVICE),
        slots=torch.tensor(case["slots"], dtype=case["slot_dtype"], device=DEVICE),
        row_map=None if "map" not in case else torch.tensor(case["map"], dtype=torch.int64, device=DEVICE),
    )


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(ratio=4, topk=16, dim=64, page=4, blocks=3, dtype=torch.bfloat16, slot_dtype=torch.int64,
                 rows=5, kv_rows=6, seq=[20, 6], req=[0, 1, 0, 1, 0], qp=[3, 5, 7, 2, 15],
                 slots=[0, 5, -1, 11, 99, 3]),
            id="ratio4_topk16_bf16_int64_slots",
        ),
        pytest.param(
            dict(ratio=8, topk=24, dim=96, page=8, blocks=2, dtype=torch.float16, slot_dtype=torch.int32,
                 rows=5, kv_rows=5, seq=[24, 9, 5], req=[0, 1, 2, 1, -1], qp=[17, 8, 4, 7, 2],
                 slots=[4, 9], kv3d=True, strided_seq=True, strided_bi=True),
            id="ratio8_topk24_fp16_strided_pad_row",
        ),
        pytest.param(
            dict(ratio=4, topk=32, dim=32, page=4, blocks=2, dtype=torch.float32, slot_dtype=torch.int64,
                 rows=6, kv_rows=5, seq=[12, 30], req=[0, 1, 0, 1, 1, 0], qp=[11, 29, 6, 13, 2, 0],
                 slots=[1, 0, 6, 2, 7, 4], map=[4, -1, 2, 99, 0, 3], strided_kv=True),
            id="ratio4_topk32_map_fp32_strided_kv",
        ),
    ],
)
def test_pack_qsa_group_indices_and_store_kv_kernel(case):
    t = _build(case)
    out = _launch(case, t)
    torch.npu.synchronize()
    width = case["topk"] // case["ratio"] + case["ratio"] - 1
    assert out.shape == (case["rows"], width) and out.dtype == torch.int32
    torch.testing.assert_close(out.cpu(), _golden_packed(case, t).cpu(), rtol=0, atol=0)
    for actual, expected in zip((t["key_cache"], t["value_cache"]), _golden_kv(t, case["kv_rows"])):
        assert actual.dtype == case["dtype"] and torch.isfinite(actual.cpu()).all()
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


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

# 必须与精度用例的 parametrize 完全一致：同 shape、同数量、同顺序
_CASES = [
    pytest.param(
        dict(ratio=4, topk=16, dim=64, page=4, blocks=3, dtype=torch.bfloat16, slot_dtype=torch.int64,
             rows=5, kv_rows=6, seq=[20, 6], req=[0, 1, 0, 1, 0], qp=[3, 5, 7, 2, 15],
             slots=[0, 5, -1, 11, 99, 3]),
        id="ratio4_topk16_bf16_int64_slots",
    ),
    pytest.param(
        dict(ratio=8, topk=24, dim=96, page=8, blocks=2, dtype=torch.float16, slot_dtype=torch.int32,
             rows=5, kv_rows=5, seq=[24, 9, 5], req=[0, 1, 2, 1, -1], qp=[17, 8, 4, 7, 2],
             slots=[4, 9], kv3d=True, strided_seq=True, strided_bi=True),
        id="ratio8_topk24_fp16_strided_pad_row",
    ),
    pytest.param(
        dict(ratio=4, topk=32, dim=32, page=4, blocks=2, dtype=torch.float32, slot_dtype=torch.int64,
             rows=6, kv_rows=5, seq=[12, 30], req=[0, 1, 0, 1, 1, 0], qp=[11, 29, 6, 13, 2, 0],
             slots=[1, 0, 6, 2, 7, 4], map=[4, -1, 2, 99, 0, 3], strided_kv=True),
        id="ratio4_topk32_map_fp32_strided_kv",
    ),
]


def _make_perf_inputs(case, device):
    """按精度用例 _build 的构造方式（seed=20261225、同 dtype/数值范围）直接建在目标设备上。"""
    torch.manual_seed(20261225)
    cr, bt = case["ratio"], case["topk"] // case["ratio"]
    d, page, dtype = case["dim"], case["page"], case["dtype"]
    rows, kv_rows = case["rows"], case["kv_rows"]
    seq = torch.tensor(case["seq"], dtype=torch.int32)
    req = torch.tensor(case["req"], dtype=torch.int32)
    groups = (seq // cr)[req.long().clamp(min=0)].clamp(min=1)
    bi = torch.randint(0, 64, (rows, bt + 3), dtype=torch.int32)
    bi = torch.remainder(bi, groups[:, None]).to(device)
    block_indices = bi[:, 1:bt + 1] if case.get("strided_bi") else bi[:, :bt].contiguous()
    if case.get("strided_seq"):
        wide = torch.zeros((seq.shape[0], 2), dtype=torch.int32, device=device)
        wide[:, 1] = seq.to(device)
        sequence_lengths = wide[:, 1]
    else:
        sequence_lengths = seq.to(device)
    pad = 5 if case.get("strided_kv") else 0
    key = torch.randn(kv_rows, d + pad, device=device)[:, pad:].to(dtype)
    value = torch.randn(kv_rows, d + pad, device=device)[:, pad:].to(dtype)
    if case.get("kv3d"):
        key, value = key.unsqueeze(1), value.unsqueeze(1)
    cache_shape = (case["blocks"], page, 1, d)
    return dict(
        block_indices=block_indices, query_positions=torch.tensor(case["qp"], dtype=torch.int32, device=device),
        sequence_lengths=sequence_lengths, token_to_req=req.to(device), key=key, value=value,
        key_cache=torch.full(cache_shape, SENTINEL, dtype=dtype, device=device),
        value_cache=torch.full(cache_shape, SENTINEL, dtype=dtype, device=device),
        slots=torch.tensor(case["slots"], dtype=case["slot_dtype"], device=device),
        row_map=None if "map" not in case else torch.tensor(case["map"], dtype=torch.int64, device=device),
    )


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_pack_qsa_group_indices_and_store_kv_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch。"""
    device = torch.device(DEVICE)
    device_type = device.type
    inputs = _make_perf_inputs(case, device)

    def fn_triton():
        _launch(case, inputs)

    fn_triton()  # 预热一次（触发编译缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
