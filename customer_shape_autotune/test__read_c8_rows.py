# SPDX-License-Identifier: Apache-2.0
"""_read_c8_rows 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/hy_v4_flash/c8_sparse_attention.py#L144
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/c8_sparse_attention.py#L144 (commit ce2c39a)
上游参考: test_npu/upstream/vllm_ascend__test_hy4_c8_sparse_attention.py
  （HY4 C8 sparse attention 上游测试移植；该文件测的是多条 kernel 链的封装
  gather_c8_rows / read_c8_banded 等整链 wrapper（含 sparse attention 融合路径），
  无法拆成针对 _read_c8_rows 的单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的
  单 kernel 泛化测试 test_npu/093_test__read_c8_rows.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: 按位置读取分页 C8 压缩 KV 行：slot = block_table[pos // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE；行布局为 [fp8 e4m3 latent x512 | bf16 rope x64 | fp32 scale x4 (每 128 个 latent 一组)]，输出每行 576 个值 = concat(latent * scale, rope)。positions 为 None 时按行号连续读取；position < 0 的行输出全 0。支持按请求的二维页表（TABLE_ROW_STRIDE / TABLE_COLUMN_STRIDE / POSITIONS_PER_REQUEST）以及可选的 value_output（BF16 value 输出，latent 先转输出 dtype）。
Generalization: 3 个变体：(1) positions=None 的连续行读取，13 行（8 行/program 的尾部），BF16 key + value 输出；(2) 1D int32 positions 含负数 padding 与尾块，int64 页表，行宽 660 字节（> C8_ROW_BYTES 的填充行），FP32 输出；(3) 6x3 的 2D int64 positions、每请求一张页表（转置页表，stride 为 1 和 3），BF16 输出。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: helper _decode_e4m3fn 与常量来自同目录 c8_layout.py，C8_ROW_BYTES 来自 hisparse/c8.py，SFA_QSFA_TILE_SIZE 来自 attention/utils.py，均按行号切片。输出 BF16 的变体容差 1e-2（单次 FP32->BF16 舍入，预期精确），FP32 变体容差 1e-4。未覆盖 output_slots 散写路径与 copy_c8_rows_to_bf16 专用的启动选项。本机无 NPU，未实跑，JIT 编译耗时未测量。
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_read_c8_rows_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（seed=11/23/37、同 dtype/数值范围）建在目标设备上，fn_triton 只调用
  基础文件 launcher（_read_c8_banded / _gather_c8_rows / _read_c8_batched，不含 golden/断言），
  统一交给 test_common.profiling_test(fn_triton, device_type, torch.device(device_type)) 采集，
  _profiling_test 不可用或无设备时 skip。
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
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/c8_layout.py#L23-L44 -----
_LATENT = 512

_ROPE = 64

_ROPE_BYTES = 128

_SCALE_BYTES = 16

_ROWS_PER_PROGRAM = 8


@triton.jit
def _decode_e4m3fn(bits):
    bits = bits.to(tl.int32)
    exponent = (bits >> 3) & 15
    fraction = bits & 7
    # E4M3FN normal numbers embed exactly in FP32. The smallest
    # E4M3FN subnormal is 2**-9.
    normal = (((exponent + 120) << 23) | (fraction << 20)).to(tl.float32, bitcast=True)
    magnitude = tl.where(exponent == 0, fraction.to(tl.float32) * (2.0**-9), normal)
    value = tl.where(bits & 128 != 0, -magnitude, magnitude)
    return tl.where(bits & 127 == 127, float("nan"), value)


# ----- upstream_repos/vllm-ascend/vllm_ascend/hisparse/c8.py#L16-L18 -----
_ROPE_BYTES = 128
_SCALE_BYTES = 16
C8_ROW_BYTES = _LATENT + _ROPE_BYTES + _SCALE_BYTES


# ----- upstream_repos/vllm-ascend/vllm_ascend/attention/utils.py#L77-L77 -----
SFA_QSFA_TILE_SIZE = 128


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/c8_sparse_attention.py#L143-L208 -----
@triton.jit(do_not_specialize=["count"])
def _read_c8_rows(
    cache,
    rope_cache,
    scale_cache,
    block_table,
    positions,
    output,
    count,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    ROWS: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr = 0,
    TABLE_COLUMN_STRIDE: tl.constexpr = 1,
    POSITIONS_PER_REQUEST: tl.constexpr = 1,
    value_output=None,
    output_slots=None,
):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    in_bounds = i < count
    if positions is None:
        position = i
        live = in_bounds
    else:
        position = tl.load(positions + i, in_bounds, -1)
        live = in_bounds & (position >= 0)
    # Hot FlashMLA slots have no history to import. Mixed tiles keep the row masks.
    needs_copy = True
    if output_slots is not None:
        needs_copy = tl.sum(live.to(tl.int32), 0) > 0
    if needs_copy:
        table_offset = (position // PAGE_SIZE) * TABLE_COLUMN_STRIDE
        if TABLE_ROW_STRIDE:
            table_offset += (i // POSITIONS_PER_REQUEST) * TABLE_ROW_STRIDE
        page = tl.load(block_table + table_offset, live, 0).to(tl.int64)
        slot = page * PAGE_SIZE + position % PAGE_SIZE
        lane = tl.arange(0, LATENT)
        bits = tl.load(cache + slot[:, None] * ROW_BYTES + lane[None, :], live[:, None], 0)
        groups = tl.arange(0, LATENT // SCALE_TILE)
        scale = tl.load(
            scale_cache + slot[:, None] * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + groups[None, :],
            live[:, None],
            0.0,
        )
        # Read each scale once and broadcast it in the vector buffer to its 128 values.
        value = _decode_e4m3fn(bits).reshape((ROWS, LATENT // SCALE_TILE, SCALE_TILE))
        latent = (value * scale[:, :, None]).reshape((ROWS, LATENT))
        if value_output is not None:
            latent = latent.to(output.dtype.element_ty)
        output_live = in_bounds
        dst_row = i
        if output_slots is not None:
            dst_row = tl.load(output_slots + i, live, -1)
            output_live = live & (dst_row >= 0)
        dst = dst_row[:, None] * (LATENT + ROPE)
        tl.store(output + dst + lane[None, :], latent, output_live[:, None])
        if value_output is not None:
            tl.store(value_output + i[:, None] * LATENT + lane[None, :], latent, in_bounds[:, None])
        r = tl.arange(0, ROPE)
        rope = tl.load(rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + r[None, :], live[:, None], 0.0)
        if value_output is None:
            rope = rope.to(tl.float32)
        tl.store(output + dst + LATENT + r[None, :], rope, output_live[:, None])



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（照搬 gather_c8_rows / read_c8_banded / gather_compact_c8_packed_rows 的最小启动逻辑）=====


def _sync():
    getattr(torch, DEVICE).synchronize()


def _assert_close(actual, expected, tol):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert bool(torch.isfinite(actual).all())
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def _gather_c8_rows(cache, block_table, block_size, positions):
    """Dense FP32 gather (upstream gather_c8_rows); positions < 0 leave zero rows."""
    output = torch.empty((*positions.shape, _LATENT + _ROPE), dtype=torch.float32, device=cache.device)
    count = positions.numel()
    if count:
        _read_c8_rows[(triton.cdiv(count, _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            positions.contiguous(),
            output,
            count,
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            num_warps=1,
        )
    return output


# ===== launcher / PyTorch golden / 泛化性测试 =====

def _read_c8_banded(cache, block_table, block_size, rows):
    """Consecutive rows with positions=None (upstream read_c8_banded): BF16 key and value outputs."""
    key = torch.empty((rows, _LATENT + _ROPE), device=cache.device, dtype=torch.bfloat16)
    value = torch.empty((rows, _LATENT), device=cache.device, dtype=torch.bfloat16)
    if rows:
        _read_c8_rows[(triton.cdiv(rows, _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            None,
            key,
            rows,
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            value_output=value,
            num_warps=1,
        )
    return key, value


def _read_c8_batched(cache, block_table, block_size, positions, queries_per_request):
    """Rank-wide page table (upstream gather_compact_c8_packed_rows, batched direct layout)."""
    queries, candidates = positions.shape
    values = torch.empty((queries, candidates, _LATENT + _ROPE), dtype=torch.bfloat16, device=cache.device)
    packed = positions.contiguous()
    _read_c8_rows[(triton.cdiv(packed.numel(), _ROWS_PER_PROGRAM),)](
        cache,
        cache.view(torch.bfloat16),
        cache.view(torch.float32),
        block_table,
        packed,
        values,
        packed.numel(),
        cache.shape[-1],
        block_size,
        _LATENT,
        _ROPE,
        SFA_QSFA_TILE_SIZE,
        _ROWS_PER_PROGRAM,
        block_table.stride(0),
        block_table.stride(1),
        queries_per_request * candidates,
        num_warps=1,
        enable_fp_fusion=False,
        enable_graph_optimize=False,
    )
    return values


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== PyTorch golden reference =====
def _make_cache(slots, row_bytes, seed):
    """CPU bytes of packed C8 rows: fp8 e4m3 latent x512 | bf16 rope x64 | fp32 scale x4 | garbage pad."""
    gen = torch.Generator().manual_seed(seed)
    latent = (torch.randn(slots, _LATENT, generator=gen) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    rope = torch.randn(slots, _ROPE, generator=gen).to(torch.bfloat16).view(torch.uint8)
    scales = (torch.rand(slots, _LATENT // SFA_QSFA_TILE_SIZE, generator=gen) + 0.5).view(torch.uint8)
    pad = torch.randint(0, 256, (slots, row_bytes - C8_ROW_BYTES), dtype=torch.uint8, generator=gen)
    return torch.cat((latent, rope, scales, pad), dim=1).contiguous()


def _golden(cache, block_table, block_size, positions, *, count=None):
    """slot = table[pos // page] * page + pos % page; negative positions give an all-zero row."""
    if positions is None:
        pos = torch.arange(count, device=cache.device)
    else:
        pos = positions.reshape(-1).long()
    live_pos = pos.clamp_min(0)
    slot = block_table.reshape(-1)[live_pos // block_size].long() * block_size + live_pos % block_size
    packed = cache[slot]
    latent = packed[:, :_LATENT].contiguous().view(torch.float8_e4m3fn).float()
    scales = packed[:, _LATENT + 2 * _ROPE:C8_ROW_BYTES].contiguous().view(torch.float32)
    groups = _LATENT // SFA_QSFA_TILE_SIZE
    latent = (latent.view(-1, groups, SFA_QSFA_TILE_SIZE) * scales[:, :, None]).reshape(-1, _LATENT)
    rope = packed[:, _LATENT:_LATENT + 2 * _ROPE].contiguous().view(torch.bfloat16).float()
    rows = torch.cat((latent, rope), dim=1)
    return rows.masked_fill((pos < 0)[:, None], 0.0)


# ===== 泛化性测试 =====
_CASES = [
    dict(mode="banded", rows=13, table=[1], table_dtype=torch.int32, page_size=64, slots=80,
         row_bytes=C8_ROW_BYTES, seed=11),
    dict(mode="gather", positions=[5, 70, -1, 3, 130, 64, -1, 9, 200, 77, 12], table=[2, 0, 3, 1],
         table_dtype=torch.int64, page_size=64, slots=256, row_bytes=660, seed=23),
    dict(mode="batched", queries_per_request=2,
         positions=[[5, 70, -1], [3, 100, 64], [-1, 9, 127], [77, 12, 100], [0, 63, 90], [31, 50, -1]],
         table=[[1, 2, 3], [0, 1, 2]], table_dtype=torch.int32, page_size=64, slots=256,
         row_bytes=C8_ROW_BYTES, seed=37),
]


# ===== launcher / PyTorch golden / 泛化性测试 =====


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_CASES[0], id="banded_rows13_bf16"),
        pytest.param(_CASES[1], id="gather_fp32_tail_padding_padded_row"),
        pytest.param(_CASES[2], id="batched_rank_table_nonunit_strides"),
    ],
)
def test_read_c8_rows(case):
    cache = _make_cache(case["slots"], case["row_bytes"], case["seed"]).to(DEVICE)
    block_table = torch.tensor(case["table"], dtype=case["table_dtype"], device=DEVICE)
    page_size = case["page_size"]
    if case["mode"] == "banded":
        rows = case["rows"]
        key, value = _read_c8_banded(cache, block_table, page_size, rows)
        _sync()
        rows_f = _golden(cache, block_table, page_size, None, count=rows)
        expected_key = torch.cat((rows_f[:, :_LATENT].to(torch.bfloat16), rows_f[:, _LATENT:].to(torch.bfloat16)), dim=1)
        _assert_close(key, expected_key, 1e-2)
        _assert_close(value, rows_f[:, :_LATENT].to(torch.bfloat16), 1e-2)
    elif case["mode"] == "gather":
        positions = torch.tensor(case["positions"], dtype=torch.int32, device=DEVICE)
        output = _gather_c8_rows(cache, block_table, page_size, positions)
        _sync()
        _assert_close(output, _golden(cache, block_table, page_size, positions), 1e-4)
    else:
        # Transposed [requests, pages] table: row stride 1 and column stride 3 are both passed to the kernel.
        table = torch.tensor(case["table"], dtype=torch.int32, device=DEVICE).t()
        positions = torch.tensor(case["positions"], dtype=torch.int64, device=DEVICE)
        output = _read_c8_batched(cache, table, page_size, positions, case["queries_per_request"])
        _sync()
        step = case["queries_per_request"] * positions.shape[1]
        per_request = [
            _golden(cache, table[r], page_size, positions[r * step:(r + 1) * step].reshape(-1))
            for r in range(table.shape[0])
        ]
        expected = torch.cat(per_request).reshape(*positions.shape, _LATENT + _ROPE).to(torch.bfloat16)
        _assert_close(output, expected, 1e-2)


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
_PERF_CASES = [
    pytest.param(_CASES[0], id="banded_rows13_bf16"),
    pytest.param(_CASES[1], id="gather_fp32_tail_padding_padded_row"),
    pytest.param(_CASES[2], id="batched_rank_table_nonunit_strides"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（同 seed/dtype/数值范围）构造输入，张量放在目标设备上。"""
    cache = _make_cache(case["slots"], case["row_bytes"], case["seed"]).to(device)
    page_size = case["page_size"]
    if case["mode"] == "banded":
        block_table = torch.tensor(case["table"], dtype=case["table_dtype"], device=device)
        return cache, block_table, page_size, case["rows"], None
    elif case["mode"] == "gather":
        block_table = torch.tensor(case["table"], dtype=case["table_dtype"], device=device)
        positions = torch.tensor(case["positions"], dtype=torch.int32, device=device)
        return cache, block_table, page_size, None, positions
    else:
        table = torch.tensor(case["table"], dtype=torch.int32, device=device).t()
        positions = torch.tensor(case["positions"], dtype=torch.int64, device=device)
        return cache, table, page_size, None, positions


def _run_perf_case(case, device):
    device_type = device.type
    cache, block_table, page_size, rows, positions = _make_perf_inputs(case, device)
    if case["mode"] == "banded":
        def fn_triton():
            _read_c8_banded(cache, block_table, page_size, rows)
    elif case["mode"] == "gather":
        def fn_triton():
            _gather_c8_rows(cache, block_table, page_size, positions)
    else:
        def fn_triton():
            _read_c8_batched(cache, block_table, page_size, positions, case["queries_per_request"])

    _profiling_test(fn_triton, device_type, torch.device(DEVICE))


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _PERF_CASES)
def test_read_c8_rows_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调基础文件 launcher。"""
    device = torch.device(DEVICE)
    _run_perf_case(case, device)
