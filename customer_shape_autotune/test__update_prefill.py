# SPDX-License-Identifier: Apache-2.0
"""Step5 CSA summary-update 单 kernel 测试：`_update_prefill`（prefill 步 CSA region 摘要更新）。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/step5/common/ops/summary_update.py#L286
上游测试来源（本仓）: test_npu/upstream/vllm_ascend__test_step5_summary_update.py
被测 kernel: `_update_prefill`（NPU 实现 q1kernels/vllm_ascend/ops/triton/step5/summary_update.py，
公开入口 `update_prefill`）。
语义: prefill 步一个 program 处理一行 metadata（[region, first, rows[8]]，由 `build_prefill_groups`
wrapper 生成）。只有包含 region 第 8 行的组（rows[7] >= 0）才关闭 region：先把 head 行 position 之前
落在 ring 的历史行回放（[position - first, position)），再按顺序并入组内 8 个有效 key/z 行，以
fp32 -> bf16 -> fp8 e4m3 双舍入把在线 softmax 摘要 num / max(den, 1e-20) 写入 mean cache 的
region * 8 槽位；metadata 行处理完后 `update_prefill` 内的 `_write_ring` 把 ring_slots >= 0 的行以
bf16 [key | z] 写入 ring 槽位。

拆分说明: 上游测试文件同时覆盖 update_decode / update_verify / build_prefill_groups / update_prefill，
本文件只保留走过 prefill 更新路径的 `test_build_prefill_groups_and_update_prefill` 及其依赖的
helper / fixture（SummaryState、check_summaries、ref_update_prefill、ref_build_prefill_groups 等），
断言/容差/参数化与上游一致（metadata 由被测 wrapper 依赖的 `build_prefill_groups` 生成并按上游做
精确比对，随后校验 ring 位精确与 FP8 摘要容差）。不带入 decode / verify 用例；
`test_summary_update_empty_batches` 同时调用 decode/verify/build_prefill_groups，不属于单 prefill
路径，未纳入。

设备要求: Ascend A5 NPU（`get_ascend_device_type() != AscendDeviceType.A5` 时 skip；无 CPU 回退）。

性能用例: `test_update_prefill_performance`，参数化与精度用例完全一致（blocks_pad = 0 / 3，
分别对应 contiguous / strided-blocks 两种 mean cache 布局），输入构造复用精度用例的
`_build_prefill_inputs`（同 seed / dtype / 数值范围，metadata 通过 `build_prefill_groups` 在 npu 上生成），
`fn_triton` 只调用 `update_prefill(...)`，经 `test_common.profiling_test` 在 npu 上采集；
`_profiling_test` 缺失、架构不匹配或 NPU 不可用时 skip。
"""

import gc
import os
import sys

import pytest
import torch

from q1kernels.vllm_ascend.device.device_config import get_ascend_device_type
from q1kernels.vllm_ascend.device.hardware import AscendDeviceType
from q1kernels.vllm_ascend.ops.triton.step5.summary_update import build_prefill_groups, update_prefill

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


def ref_build_prefill_groups(slots, positions, owners, query_start_loc):
    rows = slots.shape[0]
    metadata = torch.full((rows, 10), -1, dtype=torch.int64)
    offset = torch.arange(8)
    for row in range(rows):
        owner = int(owners[row])
        start = int(query_start_loc[owner])
        end = int(query_start_loc[owner + 1])
        pos = int(positions[row])
        head = (row == start) or (pos % 8 == 0)
        step = offset - pos % 8
        cand = row + step
        in_group = head & (step >= 0) & (cand < end)
        slot_vals = torch.where(in_group, slots[cand.clamp(0, rows - 1)], torch.tensor(-1))
        valid = in_group & (slot_vals >= 0)
        first = int(torch.where(valid, offset, torch.tensor(8)).min())
        region = int(torch.where(valid, slot_vals // 8, torch.tensor(-1)).max())
        metadata[row, 0] = region if first < 8 else -1
        metadata[row, 1] = first
        metadata[row, 2:] = torch.where(valid, cand, torch.tensor(-1))
    return metadata


def ref_update_prefill(key, z, metadata, positions, ring_base, ring_slots, state):
    """Close folds first (flat tiles), then the ring stores - launch order."""
    touched = []
    device = key.device
    offset = torch.arange(8, device=device)
    for row in range(metadata.shape[0]):
        region = int(metadata[row, 0])
        rows8 = metadata[row, 2:]
        if region < 0 or int(rows8[7]) < 0:
            continue
        first = int(metadata[row, 1])
        head = int(rows8[first])
        pos = int(positions[head])
        base = int(ring_base[head])

        carry = offset < first
        ring_slots_t = base + (pos - first + offset) % state.capacity
        rkey = torch.stack([state.ring[s, :PROXY] for s in ring_slots_t]).float()
        rz = torch.stack([state.ring[s, PROXY:] for s in ring_slots_t]).float()
        rkey = torch.where(carry[:, None], rkey, torch.zeros_like(rkey))
        rz = torch.where(carry[:, None], rz, torch.full_like(rz, -float("inf")))

        valid = rows8 >= 0
        safe = torch.where(valid, rows8, torch.zeros_like(rows8))
        ckey = key[safe, 0].float()
        cz = z[safe, 0].float()
        ckey = torch.where(valid[:, None], ckey, torch.zeros_like(ckey))
        cz = torch.where(valid[:, None], cz, torch.full_like(cz, -float("inf")))

        maximum = torch.maximum(
            torch.max(torch.where(carry[:, None], rz, torch.full_like(rz, -float("inf")))),
            torch.max(torch.where(valid[:, None], cz, torch.full_like(cz, -float("inf")))),
        )
        rweight = torch.exp(rz - maximum)
        cweight = torch.exp(cz - maximum)
        numerator = (rweight * rkey).sum(0) + (cweight * ckey).sum(0)
        denominator = rweight.sum(0) + cweight.sum(0)
        state.write_summary(region * 8, numerator, denominator)
        touched.append(region * 8)

    for row in range(ring_slots.shape[0]):
        slot = int(ring_slots[row])
        if slot >= 0:
            state.store_ring_row(slot, key[row, 0], z[row, 0])
    return touched


def _build_prefill_inputs(blocks_pad, device):
    """构造 update_prefill 的真实输入（精度用例与性能用例共用，同 seed / dtype / 数值范围）。"""
    torch.manual_seed(0)
    num_reqs = 5
    state = SummaryState(
        num_ring_rows=16 * (num_reqs + 2),
        blocks=num_reqs + 2,
        regions_per_block=16,
        pad_regions=blocks_pad,
        device=device,
    )

    slots, positions, owners = [], [], []
    ring_base, ring_slots = [], []
    spans = [0]
    for req in range(num_reqs):
        # Unaligned start so regions straddle steps; some chunks close, some
        # stay open; chunk lengths cross the 8-row group size.
        start_pos = 3 + 11 * req + 8 * (req % 3)
        chunk_len = 5 + 3 * req + (req % 2)
        ring_block = req + 1
        # History: rows of the open region stored by an earlier step.
        prefill_open_region_history(state, ring_block, start_pos, start_pos - start_pos % 8)
        for j in range(chunk_len):
            pos = start_pos + j
            valid = not (req == 2 and j == 4)  # one padding row with slot -1
            summary_slot = (req + 1) * 16 * 8 + pos if valid else -1
            base = ring_block * state.capacity if valid else -1
            slots.append(summary_slot)
            positions.append(pos)
            owners.append(req)
            ring_base.append(base)
            # Ring keep rule of _ring_metadata_kernel (pos >= seq_len -
            # capacity): rows older than the capacity window get slot -1, so
            # each ring row is written at most once per launch (a chunk
            # longer than the capacity would otherwise wrap onto itself).
            seq_end = start_pos + chunk_len
            keep = valid and pos >= seq_end - state.capacity
            ring_slots.append(base + pos % state.capacity if keep else -1)
        spans.append(len(slots))

    slots_t = torch.tensor(slots, dtype=torch.int64, device=device)
    positions_t = torch.tensor(positions, dtype=torch.int64, device=device)
    owners_t = torch.tensor(owners, dtype=torch.int64, device=device)
    query_start_loc = torch.tensor(spans, dtype=torch.int64, device=device)
    ring_base_t = torch.tensor(ring_base, dtype=torch.int64, device=device)
    ring_slots_t = torch.tensor(ring_slots, dtype=torch.int64, device=device)
    key, z = random_rows(len(slots), device)
    return (
        state,
        key,
        z,
        slots_t,
        positions_t,
        owners_t,
        query_start_loc,
        ring_base_t,
        ring_slots_t,
    )


@pytest.mark.functiontest
@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend A5",
)
@pytest.mark.parametrize("blocks_pad", [0, 3], ids=["contiguous", "strided-blocks"])
def test_build_prefill_groups_and_update_prefill(blocks_pad):
    device = "npu"
    (
        state,
        key,
        z,
        slots_t,
        positions_t,
        owners_t,
        query_start_loc,
        ring_base_t,
        ring_slots_t,
    ) = _build_prefill_inputs(blocks_pad, device)

    ref_state = state.clone()
    metadata = build_prefill_groups(slots_t, positions_t, owners_t, query_start_loc)
    metadata_ref = ref_build_prefill_groups(slots_t.cpu(), positions_t.cpu(), owners_t.cpu(), query_start_loc.cpu())
    torch.testing.assert_close(metadata.cpu(), metadata_ref, rtol=0, atol=0, msg="grouping metadata mismatch")

    update_prefill(
        key,
        z,
        metadata,
        positions_t,
        ring_base_t,
        ring_slots_t,
        state.mean,
        state.ring,
        state.capacity,
    )

    touched = ref_update_prefill(key, z, metadata, positions_t, ring_base_t, ring_slots_t, ref_state)
    torch.testing.assert_close(state.ring, ref_state.ring, rtol=0, atol=0, msg="ring stores are not bit-exact")
    check_summaries(state, ref_state, touched)

    gc.collect()
    torch.npu.empty_cache()


# ---------------------------------------------------------------------------
# 性能测试：复用 Q1TritonKernel/test_common.py 的 profiling_test
#   NPU -> torch_npu.profiler，产出 ./result_dir/.../kernel_details.csv
#   用例与精度用例完全一致（blocks_pad = 0 / 3），输入构造复用 _build_prefill_inputs。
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


def run_perf_case(blocks_pad):
    device = torch.device("npu")
    (
        state,
        key,
        z,
        slots_t,
        positions_t,
        owners_t,
        query_start_loc,
        ring_base_t,
        ring_slots_t,
    ) = _build_prefill_inputs(blocks_pad, "npu")
    metadata = build_prefill_groups(slots_t, positions_t, owners_t, query_start_loc)
    mean, ring, capacity = state.mean, state.ring, state.capacity

    def fn_triton():
        update_prefill(key, z, metadata, positions_t, ring_base_t, ring_slots_t, mean, ring, capacity)

    fn_triton()  # JIT 编译热身，避免编译开销落入采集窗口
    _profiling_test(fn_triton, "npu", device)


@pytest.mark.perftest
@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend A5",
)
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test 不可用")
@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
@pytest.mark.parametrize("blocks_pad", [0, 3], ids=["contiguous", "strided-blocks"])
def test_update_prefill_performance(blocks_pad):
    """update_prefill 性能用例：blocks_pad=0（连续 mean cache）/ 3（块间 stride）两组，与精度用例同参。"""
    run_perf_case(blocks_pad)
