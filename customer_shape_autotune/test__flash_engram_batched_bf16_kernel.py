# SPDX-License-Identifier: Apache-2.0
"""_flash_engram_batched_bf16_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/hy_v4_flash/engram_lookup.py#L138
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/engram_lookup.py#L138 (commit ce2c39a)
上游参考: test_npu/upstream/vllm_ascend__test_hy4_engram_lookup.py
  （vllm-ascend HY4 Engram lookup 上游测试移植；该文件中与查表相关的用例只通过
  gather_flash_engram_rows / try_gather_decode_engram_rows / FlashEmbedding.prefetch_rows
  等整条 kernel 链的 wrapper 端到端验证，无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用
  已有的单 kernel 泛化测试 test_npu/094_test__flash_engram_batched_bf16_kernel.py：精度用例、
  参数化、断言、内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: 多头 n-gram hash 批量查表：把 hashes[token, HEAD_START + head]（int32）作为行号，从一张 BF16 表读取整行并转成 FP32 写入 output[token, head, :WIDTH]。行号 r = token * HEADS + head 对应 hash 位置 r // HEADS * HASH_STRIDE + HEAD_START + r % HEADS。行号 < 0 时输出全 0；行号被夹到 [vocab_start, vocab_end) 对应的本地行 [0, vocab_end - vocab_start)。每 4 行一个 tile，CORES 个 program 按 tile 区间分段处理。
Generalization: 3 个变体：(1) 2 个 head、列宽 64（2 的幂），行号含负数和超出分片上界的值；(2) HEAD_START=2、HASH_STRIDE=8（带填充列），15 行产生尾块，列宽 40（非 2 的幂，COLS=64 掩码），分片 [16, 46)；(3) HEAD_START=3、HASH_STRIDE=6、列宽 192（COLS=256），同一 token 的 head 使用重复行号。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: kernel 实际位于源码 L281-L312，分配中的 #L138 只是锚点；它直接调用的同文件 helper _read_batched_bf16_rows（L22-L53）一并切片。kernel 通过 int64 张量 weight_ptrs 传入表地址并在 kernel 内转成 BF16 指针（上游为 UVA 映射的主机表，这里改为设备上 BF16 表的 data_ptr），属于 Ascend/Triton-Ascend 依赖的指针转换特性。启动参数照搬 gather_flash_engram_rows 的 contiguous BF16 分支（rows_per_tile=4，grid=min(32, 向量核数, tile 数)），向量核数查询失败时按 32 处理，不影响结果。输出是 BF16 到 FP32 的精确 widen，容差 1e-6。本机无 NPU，未实跑。
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_flash_engram_batched_bf16_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（同 seed/dtype/数值范围）直接建在目标设备上，fn_triton 只调用
  _gather_flash_engram_rows launcher（不含 golden/断言），统一交给
  test_common.profiling_test(fn_triton, device_type, torch.device(DEVICE)) 采集，
  _profiling_test 不可用（或无法导入 test_common）时 skip。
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
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/engram_lookup.py#L22-L53 -----
@triton.jit
def _read_batched_bf16_rows(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    # The mapped UVA buffer is one allocation. Its first chunk is the base
    # of the whole table. Keep large table offsets in 64-bit arithmetic.
    weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.bfloat16))
    cols = tl.arange(0, COLS)
    tiles = tl.cdiv(count, ROWS)
    span = tl.cdiv(tiles, CORES)
    first_tile = tl.program_id(0) * span
    for tile in range(first_tile, tl.minimum(first_tile + span, tiles)):
        for lane in tl.static_range(ROWS):
            row = tile * ROWS + lane
            hash_at = (row // HEADS) * HASH_STRIDE + HEAD_START + row % HEADS
            index = tl.load(hashes + hash_at, row < count, other=-1).to(tl.int64)
            local = tl.minimum(tl.maximum(index - vocab_start, 0), vocab_end - vocab_start - 1)
            valid_col = cols < WIDTH
            value = tl.load(weight + local * WIDTH + cols, (index >= 0) & valid_col, other=0)
            tl.store(output + row * WIDTH + cols, value.to(tl.float32), (row < count) & valid_col)


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/hy_v4_flash/engram_lookup.py#L281-L312 -----
@triton.jit
def _flash_engram_batched_bf16_kernel(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    _read_batched_bf16_rows(
        hashes,
        weight_ptrs,
        output,
        vocab_start,
        vocab_end,
        count,
        HASH_STRIDE,
        HEAD_START,
        HEADS,
        WIDTH,
        COLS,
        CORES,
        ROWS,
    )




# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher（照搬 gather_flash_engram_rows 的 contiguous BF16 分支最小启动逻辑）=====


def _sync():
    getattr(torch, DEVICE).synchronize()


def _vector_cores():
    """Upstream caps the grid with get_vectorcore_num(); the fallback keeps its 32-program cap."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
        cores = int(props.get("num_vectorcore", 0))
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        cores = 0
    return cores if cores > 0 else 32


def _gather_flash_engram_rows(hashes, table, head_start, head_end, vocab_start, vocab_end, *, width):
    """Contiguous BF16 mapping branch: rows_per_tile = 4, FP32 output [tokens, heads, width]."""
    tokens = hashes.size(0)
    local_heads = head_end - head_start
    output = torch.empty((tokens, local_heads, width), dtype=torch.float32, device=hashes.device)
    if output.numel():
        if hashes.stride(-1) != 1:
            hashes = hashes.contiguous()
        count = tokens * local_heads
        rows_per_tile = 4
        cores = min(32, _vector_cores(), triton.cdiv(count, rows_per_tile))
        # Upstream passes the address of a UVA-mapped host table; here it is the device table address.
        weight_ptrs = torch.tensor([table.data_ptr()], dtype=torch.int64, device=table.device)
        _flash_engram_batched_bf16_kernel[(cores,)](
            hashes,
            weight_ptrs,
            output,
            vocab_start,
            vocab_end,
            count,
            hashes.stride(0),
            head_start,
            local_heads,
            width,
            triton.next_power_of_2(width),
            cores,
            rows_per_tile,
        )
    return output


# ===== launcher / PyTorch golden / 泛化性测试 =====


# ===== PyTorch golden reference =====
def _golden(hashes, table, head_start, heads, vocab_start, vocab_end, width):
    """Row r = token * heads + head; id < 0 -> zero row, otherwise the clamped shard row as FP32."""
    ids = hashes[:, head_start:head_start + heads].reshape(-1).long()
    local = (ids - vocab_start).clamp_min(0).clamp_max(vocab_end - vocab_start - 1)
    rows = table[local, :width].float()
    return rows.masked_fill((ids < 0)[:, None], 0.0).reshape(hashes.size(0), heads, width)


_CASES = [
    dict(tokens=3, heads=2, head_start=0, hash_stride=2, width=64, vocab=(0, 40),
         ids=[[3, 17], [-1, 55], [39, 0]], seed=101),
    dict(tokens=5, heads=3, head_start=2, hash_stride=8, width=40, vocab=(16, 46),
         ids=[[16, 45, 3], [20, 100, 17], [-1, 30, 44], [46, 16, 45], [25, 33, 39]], seed=202),
    dict(tokens=4, heads=2, head_start=3, hash_stride=6, width=192, vocab=(0, 5),
         ids=[[0, 0], [1, 1], [2, 2], [3, 3]], seed=303),
]


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_CASES[0], id="in_shard_with_invalid_ids"),
        pytest.param(_CASES[1], id="padded_hash_stride_tail_nonpow2_width"),
        pytest.param(_CASES[2], id="head_offset_duplicate_ids_wide"),
    ],
)
def test_flash_engram_batched_bf16_kernel(case):
    heads, start, stride = case["heads"], case["head_start"], case["hash_stride"]
    hashes = torch.full((case["tokens"], stride), -7, dtype=torch.int32)
    hashes[:, start:start + heads] = torch.tensor(case["ids"], dtype=torch.int32)
    hashes = hashes.to(DEVICE)
    vocab_start, vocab_end = case["vocab"]
    gen = torch.Generator().manual_seed(case["seed"])
    table = torch.randn(vocab_end - vocab_start, case["width"], generator=gen).to(torch.bfloat16).to(DEVICE)
    output = _gather_flash_engram_rows(
        hashes, table, start, start + heads, vocab_start, vocab_end, width=case["width"])
    _sync()
    expected = _golden(hashes, table, start, heads, vocab_start, vocab_end, case["width"])
    assert output.shape == expected.shape and output.dtype == torch.float32
    assert bool(torch.isfinite(output).all())
    torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-6)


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


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（同 seed/dtype/数值范围）直接建在目标设备上。"""
    heads, start, stride = case["heads"], case["head_start"], case["hash_stride"]
    hashes = torch.full((case["tokens"], stride), -7, dtype=torch.int32, device=device)
    hashes[:, start:start + heads] = torch.tensor(case["ids"], dtype=torch.int32, device=device)
    vocab_start, vocab_end = case["vocab"]
    torch.manual_seed(case["seed"])
    table = torch.randn(vocab_end - vocab_start, case["width"], device=device).to(torch.bfloat16)
    return hashes, table, start, start + heads, vocab_start, vocab_end


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_CASES[0], id="in_shard_with_invalid_ids"),
        pytest.param(_CASES[1], id="padded_hash_stride_tail_nonpow2_width"),
        pytest.param(_CASES[2], id="head_offset_duplicate_ids_wide"),
    ],
)
def test_flash_engram_batched_bf16_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _gather_flash_engram_rows。"""
    device_type = DEVICE
    device = torch.device(device_type)
    hashes, table, start, head_end, vocab_start, vocab_end = _make_perf_inputs(case, device)
    width = case["width"]

    def fn_triton():
        _gather_flash_engram_rows(hashes, table, start, head_end, vocab_start, vocab_end, width=width)

    fn_triton()  # 预热一次（触发编译）后再进入 profiler
    _profiling_test(fn_triton, device_type, torch.device(DEVICE))
