# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone Q4-style test for `select_candidate_blocks` (mojo_opset PR538).

Source:
  XPU-Forces/mojo_opset PR538: https://github.com/XPU-Forces/mojo_opset/pull/538
  (DSA candidate-block selection over packed logits)
Upstream test (ported in this repo):
  test_npu/upstream/test_mojo_pr538_candidate_blocks.py
Kernel / wrapper:
  q1kernels.mojo_opset.functions.select_candidate_blocks
  (public wrapper dispatching, via `implementation=`, to the ported Triton kernel;
  the kernel source lives in q1kernels and is not copied here).
Device:
  npu or cuda, decided by the `accuracy_backend` fixture in
  customer_shape_autotune/conftest.py (returns ("triton", target, device_type) and
  skips on CPU-only hosts, so CPU never fake-passes).
Semantics:
  For each row, block `b` covers packed columns `[start + b * block_size, start +
  (b + 1) * block_size)`; the row's newest block is pinned to +inf so it survives
  the top-k, blocks without in-bounds columns score -inf, and `out` holds the top
  `topk_blocks` block ids (padded with -1). Ids/counts are integers and the only
  float path is an exact max reduction, so the Triton output is compared bit for
  bit against the `implementation="torch"` reference (`rtol=0, atol=0`).
Cases (upstream `select_candidate_blocks` cases only, each additionally marked
`functiontest`; upstream `api`/`accuracy` markers, parametrizations and assertions
unchanged):
  - `test_select_candidate_blocks_accuracy`: parametrized over the 4 upstream
    `(width, block_size, topk_blocks, decode)` cases
    [(73, 8, 16, False), (97, 3, 7, False), (32768, 8, 2048, False),
     (32768, 8, 2048, True)].
  - `test_select_candidate_blocks_decode_accuracy`: next_n in [1, 4] (64 rows,
    width 131072, decode packed bounds).
  - `test_select_candidate_blocks_pins_newest_block`: empty rows select nothing
    while real rows pin their newest block.
  - `test_select_candidate_blocks_empty_accuracy`: degenerate shapes
    [(3, 0), (0, 64)].
  The upstream file also covers `apply_candidate_mask`
  (`test_apply_candidate_mask_*`) and the two-op `test_candidate_blocks_custom_op_check`
  / `test_candidate_blocks_compile_matches_eager`; those belong to the other
  operator and its helper `_mask_cases`, so they are intentionally not included.
Performance case (exactly one, marked `perftest`):
  `test_select_candidate_blocks_performance` takes the representative upstream
  parametrization `(width=32768, block_size=8, topk_blocks=2048, decode=False)` from
  `test_select_candidate_blocks_accuracy` (largest prefill-style packed span and
  top-k) and reuses `_packed_case` with the same seed/dtypes/ranges on the device
  returned by `accuracy_backend`. `fn_triton` only calls
  `functions.select_candidate_blocks(..., implementation=implementation)` (no
  golden/assertions) and is driven by
  `test_common.profiling_test(fn_triton, device_type, torch.device(device_type))`;
  the case is skipped when `_profiling_test is None`.
"""

import os
import sys

import pytest
import torch

from q1kernels.mojo_opset import functions
from _checks import assert_close

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# Block ids, block counts and keep flags are integers and the only float path is
# an exact max reduction, so both operators are checked bit for bit. A tolerance
# here would hide the one failure mode that matters: a score tie at the top-k
# boundary silently selecting a different block set.
EXACT = {"rtol": 0, "atol": 0}


def _packed_case(width, block_size, topk_blocks, decode, device, rows=6):
    torch.manual_seed(42)
    packed = torch.randn(rows, width * 2, device=device)[:, ::2]
    packed[0, :16] = 0
    packed[2, 5] = float("nan")
    if decode:
        row_repeat = rows // 3
        row_ks = None
        row_ke = torch.tensor([0, 1, width], device=device, dtype=torch.int32)
    else:
        row_repeat = 1
        row_ks = torch.tensor([0, 5, 3, 0, 7, 1], device=device, dtype=torch.int32)
        row_ke = torch.tensor([0, width, width - 1, 1, 11, width], device=device, dtype=torch.int32)
    out = torch.empty(rows, topk_blocks * 2, device=device, dtype=torch.int32)[:, ::2]
    return packed, row_ks, row_ke, out, row_repeat


def _decode_case(rows, width, block_size, topk_blocks, next_n, device, dtype=torch.bfloat16):
    torch.manual_seed(7)
    logits = torch.randn(rows, width, device=device, dtype=dtype)
    row_ke = torch.randint(width // 2, width + 1, (rows // next_n,), device=device).to(torch.int32)
    out = torch.empty(rows, topk_blocks, device=device, dtype=torch.int32)
    return logits, row_ke, out, next_n


@pytest.mark.functiontest
@pytest.mark.api("functions.select_candidate_blocks")
@pytest.mark.parametrize(
    "width,block_size,topk_blocks,decode",
    [
        (73, 8, 16, False),
        (97, 3, 7, False),
        (32768, 8, 2048, False),
        (32768, 8, 2048, True),
    ],
)
@pytest.mark.accuracy
def test_select_candidate_blocks_accuracy(accuracy_backend, width, block_size, topk_blocks, decode):
    implementation, _, device = accuracy_backend
    logits, row_ks, row_ke, out, row_repeat = _packed_case(
        width, block_size, topk_blocks, decode, device
    )
    expected = torch.empty_like(out)
    actual = functions.select_candidate_blocks(
        logits, row_ks, row_ke, topk_blocks, block_size, out, row_repeat, implementation=implementation
    )
    functions.select_candidate_blocks(
        logits, row_ks, row_ke, topk_blocks, block_size, expected, row_repeat, implementation="torch"
    )
    assert actual is out
    assert_close(actual, expected, **EXACT)


@pytest.mark.functiontest
@pytest.mark.api("functions.select_candidate_blocks")
@pytest.mark.parametrize("next_n", [1, 4])
@pytest.mark.accuracy
def test_select_candidate_blocks_decode_accuracy(accuracy_backend, next_n):
    implementation, _, device = accuracy_backend
    logits, row_ke, out, row_repeat = _decode_case(64, 131072, 8, 2048, next_n, device)
    expected = torch.empty_like(out)
    functions.select_candidate_blocks(
        logits, None, row_ke, 2048, 8, out, row_repeat, implementation=implementation
    )
    functions.select_candidate_blocks(logits, None, row_ke, 2048, 8, expected, row_repeat, implementation="torch")
    assert_close(out, expected, **EXACT)


@pytest.mark.functiontest
@pytest.mark.api("functions.select_candidate_blocks")
@pytest.mark.accuracy
def test_select_candidate_blocks_pins_newest_block(accuracy_backend):
    """Empty rows select nothing while real rows keep their newest block."""
    implementation, _, device = accuracy_backend
    logits = torch.zeros(3, 64, device=device)
    logits[0, 3] = 5.0
    logits[2, 9] = 5.0
    row_ks = torch.zeros(3, dtype=torch.int32, device=device)
    row_ke = torch.tensor([40, 0, 17], dtype=torch.int32, device=device)
    out = torch.empty(3, 3, dtype=torch.int32, device=device)
    functions.select_candidate_blocks(logits, row_ks, row_ke, 3, 8, out, implementation=implementation)
    assert out[1].tolist() == [-1, -1, -1]
    assert out[0, 0].item() == 4 and 0 in out[0].tolist()
    assert out[2, 0].item() == 2 and 1 in out[2].tolist()


@pytest.mark.functiontest
@pytest.mark.api("functions.select_candidate_blocks")
@pytest.mark.parametrize("shape", [(3, 0), (0, 64)])
@pytest.mark.accuracy
def test_select_candidate_blocks_empty_accuracy(accuracy_backend, shape):
    implementation, _, device = accuracy_backend
    rows, width = shape
    logits = torch.zeros(shape, device=device)
    row_ks = torch.zeros(rows, dtype=torch.int32, device=device)
    row_ke = torch.zeros(rows, dtype=torch.int32, device=device)
    out = torch.empty(rows, 4, dtype=torch.int32, device=device)
    expected = torch.empty_like(out)
    functions.select_candidate_blocks(logits, row_ks, row_ke, 4, 8, out, implementation=implementation)
    functions.select_candidate_blocks(logits, row_ks, row_ke, 4, 8, expected, implementation="torch")
    assert_close(out, expected, **EXACT)


# --- Q4 performance case: representative upstream parametrization ---
# (width=32768, block_size=8, topk_blocks=2048, decode=False) from
# test_select_candidate_blocks_accuracy.
PERF_CASE = (32768, 8, 2048, False)


@pytest.mark.perftest
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test is unavailable")
@pytest.mark.parametrize(
    "width,block_size,topk_blocks,decode",
    [PERF_CASE],
    ids=["w32768-b8-k2048-prefill"],
)
def test_select_candidate_blocks_performance(accuracy_backend, width, block_size, topk_blocks, decode):
    """性能用例：上游 accuracy 代表性参数化 w32768-b8-k2048-prefill。"""
    implementation, _, device_type = accuracy_backend
    logits, row_ks, row_ke, out, row_repeat = _packed_case(
        width, block_size, topk_blocks, decode, device_type
    )

    def fn_triton():
        functions.select_candidate_blocks(
            logits, row_ks, row_ke, topk_blocks, block_size, out, row_repeat, implementation=implementation
        )

    fn_triton()  # 编译热身，避免 JIT 开销落入采集窗口
    _profiling_test(fn_triton, device_type, torch.device(device_type))
