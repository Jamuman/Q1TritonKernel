# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-kernel test for `_suffix_observe_kernel` (spec decode suffix observe, device=npu).

Source:
  vLLM #60339, `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py` (suffix observe);
  local kernel/launcher: `q1kernels/vllm_ascend/ops/triton/spec_decode/suffix_observe.py`
  (`_suffix_observe_kernel` + `launch_suffix_observe`).
Upstream test (ported in-repo, moved in whole):
  test_npu/upstream/vllm_ascend__test_suffix_observe.py
  (it only has `_suffix_observe_kernel` accuracy cases, so no split/fallback happened;
  all cases, parametrization, assertions and marks are kept unchanged, each accuracy
  case additionally marked `@pytest.mark.functiontest`).
Kernel under test:
  `_suffix_observe_kernel`, defined in
  `q1kernels.vllm_ascend.ops.triton.spec_decode.suffix_observe`.
Semantics:
  Adaptive verification observation: for each accepted bucket, fold the target's verdict on
  each request's last draft into `accept_stats[2*9, K, 2]` (accepted, observed) and consume
  `last_bucket` markers. Upstream drives it through `AscendSuffixSpeculator.propose`'s
  observe path and checks the learned statistics and per-position confidences.
Device:
  npu, requires Ascend NPU (`suffix_test_utils` skips the module when
  `current_platform.device_type != "npu"`; no CPU fake pass).
Performance case:
  exactly one performance-marked case, `test__suffix_observe_kernel_performance`.
  Representative upstream parametrization: `test_observe_large_batches_match_reference`
  with `num_reqs=64, k=8` (production batch size, padded int64 reductions, 129 slots,
  18 length buckets). Inputs are built with the upstream recipe (`_make` / `_set` /
  first `_propose` to fill `last_bucket` and `last_valid`, same dtypes/ranges, npu),
  then `fn_triton` calls `_suffix_observe_kernel` directly with the exact launch arguments
  of `launch_suffix_observe` (grid `(stats.shape[0],)`, `K`, `K_PO2`, `REQS_PO2`,
  `num_warps=_OBSERVE_NUM_WARPS`). Calling the kernel directly instead of the launcher
  avoids counting the companion `_suffix_clear_observed_kernel` in the profile and keeps
  `last_bucket` armed across the 35 profiling iterations. No golden/assertions in the
  performance case; timing is collected by
  `test_common.profiling_test(fn_triton, "npu", torch.device("npu"))`.
"""

import os
import sys
from unittest.mock import Mock

import pytest
import torch

from suffix_test_utils import (
    DEVICE,
    NewRequestData,
    _make,
    _propose,
    _set,
)

# isort: split
# Shared setup skips unsupported platforms before importing the NPU kernel.
import triton  # noqa: E402
from q1kernels.vllm_ascend.ops.triton.spec_decode.suffix_observe import (  # noqa: E402
    _OBSERVE_NUM_WARPS,
    _suffix_observe_kernel,
)

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None


@pytest.mark.functiontest
def test_adaptive_verification_confidences():
    k, depth, max_reqs, max_len = 4, 8, 2, 64
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=0, adaptive=True)
    _set(rs, 0, [], [1, 2, 3, 1, 2])
    drafts, num_valid = _propose(spec, rs, [0])
    assert num_valid[0] == 3
    conf = spec.draft_token_confidence_probs[0].tolist()
    # No observations yet: smoothed 1/2 for real drafts, 0 for the filler.
    assert conf == pytest.approx([0.5, 0.5, 0.5, 0.0])

    # The target accepted 2 of the 3 real tokens and rejected the third.
    _set(rs, 0, [], [1, 2, 3, 1, 2, 3, 1, 9])
    _propose(spec, rs, [0], num_sampled=[3], num_rejected=[1])
    stats = spec.accept_stats.sum(dim=0).tolist()  # [K, (accepted, observed)]
    assert stats[:3] == [[1, 1], [1, 1], [0, 1]]
    assert stats[3] == [0, 0]


@pytest.mark.functiontest
def test_reused_slot_does_not_inherit_verification_stats():
    k, depth, max_reqs, max_len = 4, 8, 2, 64
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=0, adaptive=True)
    _set(rs, 0, [], [1, 2, 3, 1, 2])
    _propose(spec, rs, [0])  # the request finishes before this draft is verified
    # A new request takes slot 0; its first step verifies only placeholders.
    spec.add_request(0, new_req_data=Mock(spec=NewRequestData))
    _set(rs, 0, [], [5, 6, 7])
    _propose(spec, rs, [0], num_sampled=[1], num_rejected=[k])
    assert spec.accept_stats.sum().item() == 0


@pytest.mark.functiontest
@pytest.mark.parametrize("num_reqs,k", [(64, 8), (65, 3)])
def test_observe_large_batches_match_reference(num_reqs, k):
    """Check production batch size and padded reductions with sparse slots."""
    spec, rs = _make(k, 24, 2 * num_reqs + 1, 64, corpus_tokens=0, adaptive=True)
    slots = list(range(2 * num_reqs - 1, 0, -2))
    for slot in slots:
        _set(rs, slot, [], [1, 2, 3, 1, 2])
    _propose(spec, rs, slots)
    sampled = [[3, 1, 0][i % 3] for i in range(num_reqs)]
    rejected = [[1, 3, 0][i % 3] for i in range(num_reqs)]
    _propose(spec, rs, slots, num_sampled=sampled, num_rejected=rejected)
    accepted_count = sampled.count(3)
    rejected_count = sampled.count(1)
    expected = [
        [accepted_count, accepted_count + rejected_count],
        [accepted_count, accepted_count],
        [0, accepted_count],
    ]
    expected += [[0, 0]] * (k - 3)
    assert spec.accept_stats.sum(dim=0).tolist() == expected


@pytest.mark.functiontest
@pytest.mark.parametrize("k", [3, 7, 9])
def test_adaptive_padded_drafts_match_learned_statistics(k):
    spec, rs = _make(k, 24, 8, 300, corpus_tokens=0, adaptive=True)
    slots = [6, 1, 4]
    # Local matches of lengths two and three use buckets 1 and 2.
    _set(rs, 6, [], [1, 2, 10, 11, 12, 13, 14, 1, 2])
    _set(rs, 1, [], [4, 5, 6, 4, 5, 6])
    _set(rs, 4, [], [1, 2, 3, 1, 2])
    _propose(spec, rs, slots)

    # Reject the last valid token in slot 6 and the first in slot 1.
    num_valid = min(k, 7)
    _, valid = _propose(spec, rs, slots, num_sampled=[num_valid, 1, 0], num_rejected=[1, 3, 0])
    assert valid.tolist() == [num_valid, 3, 0]
    expected_stats = [[[0, 0]] * k for _ in range(18)]
    expected_stats[1][:num_valid] = [[1, 1]] * (num_valid - 1) + [[0, 1]]
    expected_stats[2][0] = [0, 1]
    assert spec.accept_stats.tolist() == expected_stats

    confidence = spec.draft_token_confidence_probs[:3].tolist()
    assert confidence[0] == pytest.approx([2 / 3] * (num_valid - 1) + [1 / 3] + [0.0] * (k - num_valid))
    assert confidence[1] == pytest.approx([1 / 3, 0.5, 0.5] + [0.0] * (k - 3))
    assert confidence[2] == [0.0] * k


# ---------------------------------------------------------------------------
# 性能测试：复用 Q1TritonKernel/test_common.py 的 profiling_test
# ---------------------------------------------------------------------------
# Representative accuracy parametrization: production batch size `num_reqs=64` with
# `k=8` (padded power-of-two int64 reduction path).
_PERF_NUM_REQS = 64
_PERF_K = 8


def _make_perf_inputs(device):
    """Same construction as `test_observe_large_batches_match_reference(64, 8)`."""
    k, num_reqs = _PERF_K, _PERF_NUM_REQS
    spec, rs = _make(k, 24, 2 * num_reqs + 1, 64, corpus_tokens=0, adaptive=True)
    slots = list(range(2 * num_reqs - 1, 0, -2))
    for slot in slots:
        _set(rs, slot, [], [1, 2, 3, 1, 2])
    # First propose populates last_bucket / last_valid as in the accuracy case.
    _propose(spec, rs, slots)
    sampled = [[3, 1, 0][i % 3] for i in range(num_reqs)]
    rejected = [[1, 3, 0][i % 3] for i in range(num_reqs)]
    idx_mapping = torch.tensor(slots, dtype=torch.int32, device=device)
    num_sampled = torch.tensor(sampled, dtype=torch.int32, device=device)
    num_rejected = torch.tensor(rejected, dtype=torch.int32, device=device)
    return idx_mapping, num_sampled, num_rejected, spec.accept_stats, spec.last_bucket, spec.last_valid


@pytest.mark.perftest
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test is unavailable")
@pytest.mark.skipif(DEVICE.type != "npu", reason="requires Ascend NPU")
def test__suffix_observe_kernel_performance():
    """性能用例：num_reqs=64、k=8（上游 large-batch 代表性参数），仅采集 observe kernel。"""
    device = torch.device("npu")
    idx_mapping, num_sampled, num_rejected, stats, last_bucket, last_valid = _make_perf_inputs(device)
    num_reqs = idx_mapping.shape[0]
    k = _PERF_K

    def fn_triton():
        # 与 launch_suffix_observe 相同的启动参数；直接调 kernel 以排除 clear kernel。
        _suffix_observe_kernel[(stats.shape[0],)](
            idx_mapping,
            num_sampled,
            num_rejected,
            stats,
            last_bucket,
            last_valid,
            num_reqs,
            K=k,
            K_PO2=triton.next_power_of_2(k),
            REQS_PO2=triton.next_power_of_2(num_reqs),
            num_warps=_OBSERVE_NUM_WARPS,
        )

    fn_triton()  # 首次编译热身，避免编译开销落入采集窗口
    _profiling_test(fn_triton, "npu", torch.device("npu"))
