# SPDX-License-Identifier: Apache-2.0
"""Step5 CSA summary-update 单 kernel 测试：`_update_verify`（verify 步 region 摘要在线 softmax 更新）。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/summary_update.py#L163
上游测试来源（本仓）: test_npu/upstream/vllm_ascend__test_step5_summary_update.py
被测 kernel: `_update_verify`（NPU 实现 q1kernels/vllm_ascend/ops/triton/step5/summary_update.py，
公开入口 `update_verify`）。
语义: verify 步每个 request 一个 program；对该 request 的接受 token 行 [start, end)（slot >= 0 且
ring base >= 0）按 position = seq_len - (end - row) 计算，把 [key | z]（bf16，256 + 256）写入环形
缓存 row base + position % capacity，position % 8 == 7 的行回放 ring 中 [position - 7, position]
（含本行写入）并把在线 softmax 摘要 num / max(den, 1e-20) 以 fp32 -> bf16 -> fp8 e4m3 双舍入写入
mean cache；slot < 0 的行跳过，空 request 不做任何事。

拆分说明: 上游测试文件同时覆盖 update_decode / update_verify / build_prefill_groups / update_prefill，
本文件只保留只走 verify 路径的 `test_update_verify`（及其依赖的 helper、fixture），断言/容差/参数化与
上游一致；`test_summary_update_empty_batches` 同时调用 decode/prefill，不属于单 verify 路径，未纳入。

设备要求: Ascend A5 NPU（`get_ascend_device_type() != AscendDeviceType.A5` 时 skip；无 CPU 回退）。

性能用例: `test_update_verify_performance`，参数化与精度用例完全一致（draft_tokens = 1 / 2 / 3，
对应 query_len = draft_tokens + 1），输入构造复用精度用例的 `_build_verify_inputs`
（同 seed / dtype / 数值范围），`fn_triton` 只调用 `update_verify(...)`，
经 `test_common.profiling_test` 在 npu 上采集；`_profiling_test` 缺失或 NPU 不可用时 skip。
"""

import gc
import os
import sys

import pytest
import torch

from q1kernels.vllm_ascend.device.device_config import get_ascend_device_type
from q1kernels.vllm_ascend.device.hardware import AscendDeviceType
from q1kernels.vllm_ascend.ops.triton.step5.summary_update import update_verify

PROXY = 256
ROW_ELEMS = 512  # [index_k(256) | index_z(256)] bf16


def quantize_summary(numerator, denominator):
    """fp32 -> bf16 -> e4m3 double rounding, as _store_summary does."""
    summary = numerator / torch.maximum(denominator, torch.full_like(denominator, 1e-20))
    return summary.to(torch.bfloat16).to(torch.float8_e4m3fn).view(torch.uint8)


def fp8_ulp(values):
    """One e4m3 quantization step around each reference value."""
    absf = values.abs()
    normal = absf >= 2.0**-6
    step = torch.exp2(torch.floor(torch.log2(absf.clamp(min=2.0**-9))) - 3)
    return torch.where(normal, step, torch.full_like(step, 2.0**-9))


class SummaryState:
    """Reference ring + summary cache with the kernels' addressing rules."""

    def __init__(self, num_ring_rows, blocks, regions_per_block, *, pad_regions=0, device="npu"):
        self.capacity = 16  # ring rows per request block (16 KiB / 1 KiB row)
        self.ring = (torch.randn(num_ring_rows, ROW_ELEMS, device=device) * 3).to(torch.bfloat16)
        # Optionally strided blocks (stride(0) > regions*256) to exercise the
        # MEAN_BLOCK addressing path.
        self._mean_full = torch.zeros(blocks, regions_per_block + pad_regions, PROXY, dtype=torch.uint8, device=device)
        self.mean = self._mean_full[:, :regions_per_block]
        self.regions_per_block = regions_per_block

    def clone(self):
        """Reference copy taken AFTER the scenario's history pre-fill."""
        other = SummaryState.__new__(SummaryState)
        other.__dict__.update(
            {
                "capacity": self.capacity,
                "ring": self.ring.clone(),
                "_mean_full": self._mean_full.clone(),
                "mean": None,
                "regions_per_block": self.regions_per_block,
            }
        )
        other.mean = other._mean_full[:, : self.mean.shape[1]]
        return other

    def summary_address(self, slot):
        """Flat element address of the summary of the region holding slot."""
        stride0 = self._mean_full.stride(0)
        tokens_per_block = self.mean.shape[1] * 8
        return slot // tokens_per_block * stride0 + slot % tokens_per_block // 8 * PROXY

    def write_summary(self, slot, numerator, denominator):
        address = self.summary_address(slot)
        self._mean_full.view(-1)[address : address + PROXY] = quantize_summary(numerator, denominator)

    def store_ring_row(self, slot, key, z):
        self.ring[slot, :PROXY] = key
        self.ring[slot, PROXY:] = z

    def ring_row(self, slot):
        return self.ring[slot, :PROXY].float(), self.ring[slot, PROXY:].float()


def check_summaries(state, ref_state, touched_slots):
    """FP8 tolerance over the touched summaries; untouched must be equal."""
    actual = state._mean_full.view(-1)
    reference = ref_state._mean_full.view(-1)
    if not touched_slots:
        torch.testing.assert_close(actual, reference, rtol=0, atol=0, msg="summaries changed without any close")
        return
    addresses = torch.tensor([ref_state.summary_address(s) for s in touched_slots], device=actual.device)
    lanes = torch.arange(PROXY, device=actual.device)
    flat_idx = (addresses[:, None] + lanes[None, :]).view(-1)
    a = actual[flat_idx].view(torch.float8_e4m3fn).float()
    r = reference[flat_idx].view(torch.float8_e4m3fn).float()
    bit_equal = (actual[flat_idx] == reference[flat_idx]).float().mean().item()
    assert bit_equal >= 0.99, f"only {bit_equal:.4%} summary bytes are bit-equal"
    assert ((a - r).abs() <= fp8_ulp(r) + 1e-12).all(), "summary differs by > 1 e4m3 step"
    # Untouched bytes identical.
    mask = torch.ones_like(actual, dtype=torch.bool)
    mask[flat_idx] = False
    torch.testing.assert_close(actual[mask], reference[mask], rtol=0, atol=0, msg="untouched summary bytes changed")


def random_rows(rows, device, groups=1):
    key = (torch.randn(rows, groups, PROXY, device=device) * 2).to(torch.bfloat16)
    z = (torch.randn(rows, groups, PROXY, device=device) * 2).to(torch.bfloat16)
    return key, z


def prefill_open_region_history(state, ring_block, start_position, first_position):
    """Store the open region's earlier rows, as an earlier step would have."""
    for pos in range(first_position, start_position):
        state.store_ring_row(
            ring_block * state.capacity + pos % state.capacity,
            (torch.randn(PROXY, device=state.ring.device) * 2).to(torch.bfloat16),
            (torch.randn(PROXY, device=state.ring.device) * 2).to(torch.bfloat16),
        )


def ref_update_verify(key, z, slots, query_start_loc, seq_lens, ring_base, state):
    """Sequential online-softmax replay, in the kernel's row order."""
    touched = []
    for request in range(seq_lens.shape[0]):
        start = int(query_start_loc[request])
        end = int(query_start_loc[request + 1])
        if start >= end:
            continue
        base = int(ring_base[start])
        seq = int(seq_lens[request])
        for row in range(start, end):
            slot = int(slots[row])
            if slot < 0 or base < 0:
                continue
            pos = seq - (end - row)
            state.store_ring_row(base + pos % state.capacity, key[row, 0], z[row, 0])
            if pos % 8 == 7:
                numerator = torch.zeros(PROXY, device=key.device)
                denominator = torch.zeros(PROXY, device=key.device)
                maximum = torch.tensor(-float("inf"), device=key.device)
                for p in range(pos - 7, pos + 1):
                    ring_key, ring_z = state.ring_row(base + p % state.capacity)
                    updated_max = torch.maximum(maximum, ring_z.max())
                    scale = torch.where(
                        denominator > 0,
                        torch.exp(maximum - updated_max),
                        torch.zeros((), device=key.device),
                    )
                    weight = torch.exp(ring_z - updated_max)
                    numerator = numerator * scale + weight * ring_key
                    denominator = denominator * scale + weight
                    maximum = updated_max
                state.write_summary(slot, numerator, denominator)
                touched.append(slot)
    return touched


def _build_verify_inputs(draft_tokens, device):
    """构造 update_verify 的真实输入（精度用例与性能用例共用，同 seed / dtype / 数值范围）。"""
    torch.manual_seed(0)
    query_len = draft_tokens + 1
    num_reqs = 5
    state = SummaryState(
        num_ring_rows=16 * (num_reqs + 2),
        blocks=num_reqs + 2,
        regions_per_block=16,
        device=device,
    )

    rows = []
    spans = [0]
    for req in range(num_reqs):
        seq = 8 * (req + 3) + 5 + query_len  # each span closes 0-1 regions
        ring_block = req + 1
        first_pos = seq - query_len
        # History rows before the span's first position.
        prefill_open_region_history(state, ring_block, first_pos, first_pos - first_pos % 8)
        for j in range(query_len):
            pos = first_pos + j
            slot = (req + 1) * 16 * 8 + pos if j != query_len // 2 else -1
            rows.append(dict(slot=slot, pos=pos, base=ring_block * state.capacity))
        spans.append(len(rows))

    slots = torch.tensor([r["slot"] for r in rows], dtype=torch.int64, device=device)
    query_start_loc = torch.tensor(spans, dtype=torch.int64, device=device)
    seq_lens = torch.tensor(
        [8 * (req + 3) + 5 + query_len for req in range(num_reqs)],
        dtype=torch.int64,
        device=device,
    )
    ring_base = torch.tensor([r["base"] for r in rows], dtype=torch.int64, device=device)
    key, z = random_rows(len(rows), device)
    return state, key, z, slots, query_start_loc, seq_lens, ring_base


@pytest.mark.functiontest
@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend A5",
)
@pytest.mark.parametrize("draft_tokens", [1, 2, 3])
def test_update_verify(draft_tokens):
    device = "npu"
    state, key, z, slots, query_start_loc, seq_lens, ring_base = _build_verify_inputs(draft_tokens, device)

    ref_state = state.clone()
    update_verify(key, z, slots, query_start_loc, seq_lens, ring_base, state.mean, state.ring, state.capacity)

    touched = ref_update_verify(key, z, slots, query_start_loc, seq_lens, ring_base, ref_state)
    torch.testing.assert_close(state.ring, ref_state.ring, rtol=0, atol=0, msg="ring stores are not bit-exact")
    check_summaries(state, ref_state, touched)

    gc.collect()
    torch.npu.empty_cache()


# ---------------------------------------------------------------------------
# 性能测试：复用 Q1TritonKernel/test_common.py 的 profiling_test
#   NPU -> torch_npu.profiler，产出 ./result_dir/.../kernel_details.csv
#   用例与精度用例完全一致（draft_tokens = 1 / 2 / 3），输入构造复用 _build_verify_inputs。
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None


def _npu_available():
    npu = getattr(torch, "npu", None)
    if npu is None:
        try:
            import torch_npu  # noqa: F401  # registers torch.npu on Ascend
        except Exception:
            return False
        npu = getattr(torch, "npu", None)
    try:
        return npu is not None and bool(npu.is_available())
    except Exception:
        return False


def run_perf_case(draft_tokens):
    device = torch.device("npu")
    state, key, z, slots, query_start_loc, seq_lens, ring_base = _build_verify_inputs(draft_tokens, "npu")
    mean, ring, capacity = state.mean, state.ring, state.capacity

    def fn_triton():
        update_verify(key, z, slots, query_start_loc, seq_lens, ring_base, mean, ring, capacity)

    fn_triton()  # JIT 编译热身，避免编译开销落入采集窗口
    _profiling_test(fn_triton, "npu", device)


@pytest.mark.perftest
@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend A5",
)
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test 不可用")
@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
@pytest.mark.parametrize("draft_tokens", [1, 2, 3])
def test_update_verify_performance(draft_tokens):
    """update_verify 性能用例：draft_tokens=1/2/3（query_len=2/4/6）三组，与精度用例同参。"""
    run_perf_case(draft_tokens)
