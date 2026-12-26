# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-kernel test for `_suffix_local_scan_kernel` (device=npu).

Source:
  vLLM #60339, `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py` (suffix local scan);
  local kernel/launcher: `q1kernels/vllm_ascend/ops/triton/spec_decode/suffix_local_scan.py`
  (`_suffix_local_scan_kernel` + `launch_suffix_local_scan`).
Upstream test (ported in-repo, moved in whole):
  test_npu/upstream/vllm_ascend__test_suffix_local_scan.py
  (it only covers `_suffix_local_scan_kernel`, so no split/fallback happened; all cases,
  parametrization, assertions and settings are kept unchanged.)
Kernel under test:
  `_suffix_local_scan_kernel`, defined in
  `q1kernels.vllm_ascend.ops.triton.spec_decode.suffix_local_scan`; launched by the upstream
  case directly and by `launch_suffix_local_scan` in the performance case (same grid
  `(num_reqs, num_blocks)` and arguments, only this kernel is measured).
Device:
  npu (`suffix_test_utils` skips the module when `current_platform.device_type != "npu"`;
  no CPU fake pass).
Semantics:
  Per (batch row, block), scan an active request's own history `token_ids[req, :total_len]`
  and for each candidate end position `pos` compute the longest prefix match (up to MAX_DEPTH,
  newest token first) against the request tail, pack `match_len * Lp1 + pos` (longest match
  wins, ties go to the later position), and store the per-block max as int64 in
  `scratch[b, blk]`; blocks starting at/after `total_len` and `num_sampled == 0` rows are 0.
  Output is exact integer data, compared with `np.testing.assert_array_equal`.
Accuracy cases:
  `test_local_scan_matches_reference`, parametrized over `max_len` in [300, 2048] and
  `depth` in [8, 24] (4 cases), `block = 128 if max_len < 2048 else 256`.
Performance case:
  exactly one performance-marked case, `test__suffix_local_scan_kernel_performance`.
  It uses the representative upstream parametrization `depth=8, max_len=2048` (the long-history
  branch: `block=256`, 16 slots x 8 blocks of real 2K-length history, covering the full-depth
  match / boundary rows of the accuracy case). Inputs are built with the exact upstream recipe
  (rng default seed 42, tokens in [0, 4) int32, slots/lengths/sampled as in the accuracy case)
  directly on npu, `fn_triton` only calls `launch_suffix_local_scan` (no golden, no assertions),
  and timing is collected by
  `test_common.profiling_test(fn_triton, "npu", torch.device("npu"))`.
"""

import os
import sys

import numpy as np
import pytest
import torch

from suffix_test_utils import (
    DEVICE,
)

# isort: split
# Shared setup skips unsupported platforms before importing the NPU kernel.
from q1kernels.vllm_ascend.ops.triton.spec_decode.suffix_local_scan import (  # noqa: E402
    _suffix_local_scan_kernel,
    launch_suffix_local_scan,
)

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None


@pytest.mark.functiontest
@pytest.mark.parametrize("depth", [8, 24])
@pytest.mark.parametrize("max_len", [300, 2048])
def test_local_scan_matches_reference(depth, max_len):
    """Exercise loop compilation, boundaries and mismatch persistence directly."""
    block = 128 if max_len < 2048 else 256
    lengths = [0, 1, 2, block - 1, block, block + 1, max_len - 1, max_len, max_len]
    slots = [13, 2, 11, 4, 9, 6, 7, 0, 15]
    sampled = [1] * (len(slots) - 1) + [0]
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, 4, size=(16, max_len), dtype=np.int32)
    # Repeated tokens cover full-depth matches and rightmost-position ties.
    tokens[slots[-3:]] = 1
    total_len: np.ndarray = np.zeros(16, dtype=np.int32)
    total_len[slots] = lengths
    num_blocks = (max_len + block - 1) // block
    expected = np.zeros((len(slots), num_blocks), dtype=np.int64)
    for batch_idx, (slot, length, num_sampled) in enumerate(zip(slots, lengths, sampled)):
        if not num_sampled:
            continue
        for pos in range(1, length):
            matched = 0
            while matched < min(depth, pos) and tokens[slot, pos - 1 - matched] == tokens[slot, length - 1 - matched]:
                matched += 1
            if matched:
                block_idx = pos // block
                expected[batch_idx, block_idx] = max(expected[batch_idx, block_idx], matched * (max_len + 1) + pos)

    scratch = torch.full(expected.shape, -1, dtype=torch.int64, device=DEVICE)
    _suffix_local_scan_kernel[(len(slots), num_blocks)](
        torch.tensor(tokens, device=DEVICE),
        max_len,
        torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        torch.tensor(total_len, device=DEVICE),
        torch.tensor(sampled, dtype=torch.int32, device=DEVICE),
        scratch,
        num_blocks,
        max_len + 1,
        MAX_DEPTH=depth,
        BLOCK=block,
        num_warps=4,
    )
    np.testing.assert_array_equal(scratch.cpu().numpy(), expected)


# Representative accuracy parametrization: at or above the 2048 `max_len` branch
# (`block=256`, 16 slots x 8 blocks).
_PERF_DEPTH = 8
_PERF_MAX_LEN = 2048
_PERF_BLOCK = 256


def _make_perf_inputs(device):
    """Same construction as `test_local_scan_matches_reference` (seed 42, int32, [0, 4))."""
    max_len, block = _PERF_MAX_LEN, _PERF_BLOCK
    lengths = [0, 1, 2, block - 1, block, block + 1, max_len - 1, max_len, max_len]
    slots = [13, 2, 11, 4, 9, 6, 7, 0, 15]
    sampled = [1] * (len(slots) - 1) + [0]
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, 4, size=(16, max_len), dtype=np.int32)
    tokens[slots[-3:]] = 1
    total_len = np.zeros(16, dtype=np.int32)
    total_len[slots] = lengths
    num_blocks = (max_len + block - 1) // block
    token_ids = torch.tensor(tokens, device=device)
    idx_mapping = torch.tensor(slots, dtype=torch.int32, device=device)
    total_len_t = torch.tensor(total_len, device=device)
    num_sampled = torch.tensor(sampled, dtype=torch.int32, device=device)
    scratch = torch.full((len(slots), num_blocks), -1, dtype=torch.int64, device=device)
    return token_ids, idx_mapping, total_len_t, num_sampled, scratch


@pytest.mark.perftest
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test is unavailable")
@pytest.mark.skipif(DEVICE.type != "npu", reason="requires Ascend NPU")
def test__suffix_local_scan_kernel_performance():
    device = torch.device("npu")
    token_ids, idx_mapping, total_len, num_sampled, scratch = _make_perf_inputs(device)

    def fn_triton():
        launch_suffix_local_scan(
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            scratch,
            scratch.stride(0),
            _PERF_MAX_LEN + 1,
            MAX_DEPTH=_PERF_DEPTH,
            BLOCK=_PERF_BLOCK,
            num_warps=4,
        )

    _profiling_test(fn_triton, "npu", torch.device("npu"))
