# SPDX-License-Identifier: Apache-2.0
"""Standalone Q4-style test for `_score_paged_pool` (operator: write_pool_scores).

Source:
  https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/hy_v4_flash/indexpool_scores.py#L71
Upstream test (ported in this repo):
  test_npu/upstream/vllm_ascend__test_hy4_indexpool_scores.py
Kernel / wrapper:
  q1kernels.vllm_ascend.ops.triton.hy_v4_flash.indexpool_scores.write_pool_scores
  (public wrapper launching the `_score_paged_pool` Triton kernel; kernel source is
  imported from q1kernels, not copied here).
Device:
  npu, requires Ascend A5 (pytestmark skipif from the upstream test, plus a device
  availability guard so CPU hosts never fake-pass).
Semantics:
  Scores six dense queries against a paged IndexPool cache:
  scores[q, g] = sum_h w[q, h] * relu(<q[q, h], key[g]>), with -inf on non-recall
  rows (visible[q] // RATIO <= BUDGET) and out-of-range groups. The upstream test
  exercises both the group-major (ratio=4, budget=511) and query-major
  (ratio=8, budget=255) specializations through the wrapper, checks the CPU paged
  reference, checks the cache is not mutated, and keeps the upstream ValueError
  assertions for non-six-query / non-contiguous inputs.
Cases:
  - accuracy: `test_six_query_scores_match_paged_reference`, parametrized over the
    upstream (ratio, budget) pairs [(4, 511), (8, 255)].
  - performance: `test_six_query_scores_performance`, exactly the same (ratio, budget)
    parametrization and input construction on npu; `fn_triton` only calls
    `write_pool_scores(...)` (no golden/assertions/exception paths) and is driven by
    `test_common.profiling_test(fn_triton, "npu", torch.device("npu"))`.
"""

import os
import sys

import pytest
import torch

from q1kernels.vllm_ascend.device.device_config import get_ascend_device_type
from q1kernels.vllm_ascend.device.hardware import AscendDeviceType
from q1kernels.vllm_ascend.ops.triton.hy_v4_flash.indexpool_scores import write_pool_scores

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
try:
    from test_common import profiling_test as _profiling_test
except Exception:
    _profiling_test = None

_DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else None

pytestmark = [
    pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5"),
    pytest.mark.skipif(_DEVICE is None, reason="requires Ascend NPU"),
]


def _build_case_inputs(ratio, budget):
    """Construct the upstream case inputs on CPU (same seed/dtype/value ranges).

    Callers move the tensors to the target device; the accuracy case builds its
    reference from the returned CPU tensors before moving, the performance case
    moves them straight to npu.
    """
    queries, heads, width, page_size = 6, 16, 128, 64
    max_groups = budget + 9
    num_pages = (max_groups * ratio + page_size - 1) // page_size
    table = torch.arange(num_pages - 1, -1, -1)
    generator = torch.Generator().manual_seed(1024)
    keys = (torch.randint(-8, 9, (max_groups, width), generator=generator).float() / 8).bfloat16()
    query = (torch.randint(-8, 9, (queries, heads, width), generator=generator).float() / 8).bfloat16()
    weights = torch.randint(-4, 5, (queries, heads), generator=generator).float() / 8
    visible = torch.arange(queries) + (budget + 1) * ratio
    # Independent CPU construction of the transferable key sidecar, not the production writer.
    storage = torch.zeros(num_pages * page_size, 500, dtype=torch.bfloat16)
    lane = torch.arange(width)
    logical = torch.arange(max_groups)[:, None] * ratio + lane // (width // ratio)
    physical = table[logical // page_size] * page_size + logical % page_size
    storage[physical, 500 - width // ratio + lane % (width // ratio)] = keys
    return {
        "queries": queries,
        "heads": heads,
        "width": width,
        "page_size": page_size,
        "max_groups": max_groups,
        "table": table,
        "keys": keys,
        "query": query,
        "weights": weights,
        "visible": visible,
        "storage": storage,
    }


@pytest.mark.functiontest
@pytest.mark.parametrize("ratio,budget", [(4, 511), (8, 255)])
@torch.inference_mode()
def test_six_query_scores_match_paged_reference(ratio, budget):
    # Exercise group-major and query-major kernels through their public wrapper.
    case = _build_case_inputs(ratio, budget)
    queries, width, page_size = case["queries"], case["width"], case["page_size"]
    max_groups = case["max_groups"]
    table, keys, query, weights = case["table"], case["keys"], case["query"], case["weights"]
    visible, storage = case["visible"], case["storage"]
    cache = storage.view(torch.uint8).npu()
    original = cache.clone()
    scores = (query.float().transpose(0, 1) @ keys.float().T).relu().transpose(0, 1)
    reference = (scores * weights[:, :, None]).sum(1)
    live = (visible[:, None] // ratio > budget) & (torch.arange(max_groups) < visible[:, None] // ratio)
    reference.masked_fill_(~live, -torch.inf)
    output = torch.full((queries, max_groups), torch.nan, device="npu")
    q, w, t, v = query.npu(), weights.npu(), table.npu(), visible.npu()
    write_pool_scores(q, w, cache, t, v, page_size, max_groups, ratio, budget, output)
    torch.testing.assert_close(output.cpu(), reference, rtol=2**-10, atol=2**-16)
    finite = torch.isfinite(reference)
    assert (output.cpu()[finite] - reference[finite]).abs().max() <= 0.01
    torch.testing.assert_close(cache, original, rtol=0, atol=0)
    with pytest.raises(ValueError, match="six dense queries"):
        write_pool_scores(q[:5], w[:5], cache, t, v[:5], page_size, max_groups, ratio, budget, output[:5])
    strided = torch.empty(queries, case["heads"], width * 2, dtype=q.dtype, device="npu")[..., ::2]
    strided.copy_(q)
    with pytest.raises(ValueError, match="contiguous"):
        write_pool_scores(strided, w, cache, t, v, page_size, max_groups, ratio, budget, output)


@pytest.mark.perftest
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test is unavailable")
@pytest.mark.parametrize("ratio,budget", [(4, 511), (8, 255)])
def test_six_query_scores_performance(ratio, budget):
    device_type = "npu"
    device = torch.device(device_type)
    case = _build_case_inputs(ratio, budget)
    q = case["query"].to(device)
    w = case["weights"].to(device)
    cache = case["storage"].view(torch.uint8).to(device)
    t = case["table"].to(device)
    v = case["visible"].to(device)
    page_size, max_groups = case["page_size"], case["max_groups"]
    output = torch.full((case["queries"], max_groups), torch.nan, device=device)

    def fn_triton():
        write_pool_scores(q, w, cache, t, v, page_size, max_groups, ratio, budget, output)

    _profiling_test(fn_triton, device_type, torch.device(device_type))
