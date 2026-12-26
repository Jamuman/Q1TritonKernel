# SPDX-License-Identifier: Apache-2.0
"""Standalone Q4-style test for `kpool_decode_update_and_maybe_write_cache_batched` (mojo_opset PR591).

Source:
  XPU-Forces/mojo_opset PR591: https://github.com/XPU-Forces/mojo_opset/pull/591
  (decode-step key-pool update: roll the tail ring and compress completed pools
  into the pool cache, vLLM KPool decode path)
Upstream test (ported in this repo, imported whole without splitting):
  test_npu/upstream/test_mojo_pr591_kpool_decode_update_and_maybe_write_cache_batched.py
Kernel / wrapper:
  q1kernels.mojo_opset.functions.kpool_decode_update_and_maybe_write_cache_batched
  (public wrapper dispatching, via `implementation=`, to the ported Triton kernel;
  the kernel source lives in q1kernels and is not copied here).
Device:
  npu or cuda, decided by the `accuracy_backend` fixture in
  customer_shape_autotune/conftest.py (returns ("triton", target, device_type) and
  skips on CPU-only hosts, so CPU never fake-passes).
Semantics:
  One program per request walks its `next_n` tokens in order: every token stashes
  key/gate into the request's tail ring; when a token completes a pool
  (`position % pool_size == pool_size - 1`) the pool's `pool_size` tokens are
  softmax-weighted with `slot_score + ape` and written to `pool_cache` at
  `slot_mapping`. Both caches are written in place, so every case runs the selected
  implementation and the torch reference on inputs built from the same seed. The
  regions the call must write (pool rows and tail slots) are compared with the
  dtype tolerance and the rest of both caches bit-exactly; the caches are
  pre-filled with random values, so a region the kernel fails to write shows up as
  a mismatch. A subset also runs the Tier 1 dual-reference check of
  docs/operator_accuracy_standard.md (same-precision CPU reference and fp32 golden),
  restricted to the written regions.
Cases (all upstream cases preserved, each additionally marked as a function test):
  - `test_kpool_decode_update_accuracy`: parametrized over the 32 upstream `CASES`
    (completion at end, no completion, plain decode, multiple pools, empty batch /
    zero next_n, pool_size 1/3/5, head_dim 64/96/100/127/minimal, 64 requests,
    pool_16_ring_16, ring_wrap, block sizes, int64 index, padded pool/tail/key
    rows, page-edge slots, invalid positions/tail/pool slots, distribution edge
    cases large_mean/wide_scale/skewed_gate) and both dtypes (bf16, fp16).
  - `test_dual_reference`: Tier 1 dual reference over the 5 upstream `DUAL_CASES`
    (completion_at_end, two_pools, large_mean_low_var, wide_scale, skewed_gate).
  - `test_completed_pool_matches_eager_pooling`: completed pool equals eager
    softmax-weighted pooling of the ring slots.
  - `test_entry_contract`: upstream ValueError / RuntimeError contract assertions.
  - `test_kpool_decode_update_compiled`: NPU full-graph compile contract.
Performance case (exactly one, marked as a perf test):
  `test_kpool_decode_update_performance` takes representative parametrizations of
  the main accuracy test `test_kpool_decode_update_accuracy` (which itself spans
  32 `CASES` x 2 dtypes): `completion_at_end` with bfloat16 (the canonical case,
  single pool completed at the last token, pool write + tail write) and `two_pools`
  with float16 (next_n=8, next_n tokens crossing into a second pool, both dtypes and
  both pool-completion paths covered). Inputs are built by reusing the upstream
  `_build` with the same seed/dtype/ranges on the device returned by
  `accuracy_backend`. `fn_triton` only calls
  `functions.kpool_decode_update_and_maybe_write_cache_batched(..., implementation=implementation)`
  (no golden/assertions) and is driven by
  `test_common.profiling_test(fn_triton, device_type, torch.device(device_type))`;
  the case is skipped when `_profiling_test is None` (device availability is the
  same skip condition as the accuracy cases, provided by `accuracy_backend`).
"""

import os
import sys

import pytest
import torch

from q1kernels.mojo_opset import functions as F
from q1kernels.mojo_opset import preload
from q1kernels.mojo_opset.kernels.torch.kpool_decode_update_and_maybe_write_cache_batched import (
    kpool_decode_update_and_maybe_write_cache_batched_fwd as _ref,
)
from _checks import assert_bitwise_equal
from _checks import assert_close
from _checks import assert_dual_close
from _compile import compile_fullgraph

DTYPES = [torch.bfloat16, torch.float16]
OP = "kpool_decode_update_and_maybe_write_cache_batched"


def _case(name, **kwargs):
    case = dict(
        name=name,
        requests=3,
        next_n=4,
        head_dim=128,
        pool_size=4,
        ring=8,
        block=64,
        pages=8,
        tail_pages=8,
        starts=(12, 0, 5),
        index_dtype=torch.int32,
        pool_pad=0,
        tail_pad=0,
        key_pad=0,
        slot_base=0,
        dist=None,
        seed=0,
    )
    case.update(kwargs)
    return case


CASES = [
    _case("completion_at_end"),
    _case("no_completion", starts=(4, 5, 6)),
    _case("plain_decode", next_n=1, starts=(3, 7, 11)),
    _case("two_pools", next_n=8, starts=(8, 0, 1)),
    _case("empty_batch", requests=0, starts=()),
    _case("zero_next_n", next_n=0),
    _case("pool_size_1", pool_size=1, ring=1),
    _case("pool_size_3", pool_size=3, ring=6),
    _case("pool_size_5", pool_size=5, ring=10),
    _case("head_dim_64", head_dim=64),
    _case("head_dim_96", head_dim=96),
    _case("head_dim_100", head_dim=100),
    _case("head_dim_127", head_dim=127),
    _case("minimal", requests=1, next_n=1, head_dim=1, pool_size=1, ring=1, block=1,
          pages=1, tail_pages=1, starts=(0,)),
    _case("many_requests", requests=64, tail_pages=64, starts=tuple(i % 4 for i in range(64))),
    _case("pool_16_ring_16", next_n=16, pool_size=16, ring=16, starts=(15, 0, 1)),
    _case("ring_wrap", next_n=12, ring=8),
    _case("block_16", block=16),
    _case("block_2_pool_4", block=2, pool_size=4),
    _case("int64_index", index_dtype=torch.int64),
    _case("padded_pool_rows", pool_pad=37),
    _case("padded_tail_block", tail_pad=256),
    _case("padded_key_rows", key_pad=16),
    _case("slot_at_page_edge", slot_base=63),
    _case("slot_in_last_page", slot_base=448),
    _case("invalid_positions", starts=(12, 0, 5), invalid_positions=((0, 0),)),
    _case("invalid_tail_slot", starts=(12, 0, 5), invalid_tail_slots=((0, 0),)),
    _case("invalid_pool_slot", starts=(12, 0, 5), invalid_pool_slots=((0, 3),)),
    _case("all_invalid", starts=(12, 0, 5), invalid_positions=((0, 0), (0, 1), (0, 2), (0, 3)),
          invalid_tail_slots=((0, 0), (0, 1), (0, 2), (0, 3))),
    _case("large_mean_low_var", dist="large_mean"),
    _case("wide_scale", dist="wide_scale"),
    _case("skewed_gate", dist="skewed_gate"),
]


def _build(case, dtype, device):
    torch.manual_seed(case["seed"])
    requests, next_n = case["requests"], case["next_n"]
    head_dim, pool_size, ring = case["head_dim"], case["pool_size"], case["ring"]
    block, pages, tail_pages = case["block"], case["pages"], case["tail_pages"]

    key = torch.randn(requests, next_n, head_dim, dtype=dtype, device=device)
    slot_score = torch.randn(requests, next_n, head_dim, dtype=dtype, device=device)
    ape = torch.randn(pool_size, head_dim, dtype=torch.float32, device=device)
    if case["dist"] == "large_mean":
        key = 40.0 + 0.01 * key
        slot_score = 40.0 + 0.01 * slot_score
    elif case["dist"] == "wide_scale":
        key = key * 1e3
        slot_score = slot_score * 1e-3
    elif case["dist"] == "skewed_gate":
        ape[0] += 20.0

    pool_stride = block * head_dim + case["pool_pad"]
    pool_backing = torch.randn(pages, pool_stride, dtype=dtype, device=device)
    pool_cache = pool_backing.as_strided((pages, block, head_dim), (pool_stride, head_dim, 1))

    tail_stride = 2 * ring * head_dim + case["tail_pad"]
    tail_backing = torch.randn(tail_pages, tail_stride, dtype=dtype, device=device)
    tail_cache = tail_backing.as_strided(
        (tail_pages, 2, ring, head_dim), (tail_stride, ring * head_dim, head_dim, 1)
    )

    if case["key_pad"]:
        wide = torch.randn(requests, next_n, head_dim + case["key_pad"], dtype=dtype, device=device)
        wide[:, :, :head_dim] = key
        key = wide[:, :, :head_dim]
        wide = torch.randn(requests, next_n, head_dim + case["key_pad"], dtype=dtype, device=device)
        wide[:, :, :head_dim] = slot_score
        slot_score = wide[:, :, :head_dim]

    starts = torch.tensor(case["starts"], dtype=torch.int64).reshape(requests, 1)
    positions = starts + torch.arange(next_n, dtype=torch.int64).reshape(1, next_n)
    tail_slot_mapping = torch.arange(requests, dtype=torch.int64).reshape(requests, 1) * ring + positions % ring

    completes = positions % pool_size == pool_size - 1
    slot_mapping = torch.full((requests, next_n), -1, dtype=torch.int64)
    done = completes.flatten().nonzero().flatten()
    slot_mapping.flatten()[done] = case["slot_base"] + torch.arange(done.numel(), dtype=torch.int64)

    for row, col in case.get("invalid_positions", ()):
        positions[row, col] = -1
    for row, col in case.get("invalid_tail_slots", ()):
        tail_slot_mapping[row, col] = -1
    for row, col in case.get("invalid_pool_slots", ()):
        slot_mapping[row, col] = -1

    index_dtype = case["index_dtype"]
    return dict(
        key=key,
        slot_score=slot_score,
        ape=ape,
        pool_cache=pool_cache,
        tail_cache=tail_cache,
        tail_slot_mapping=tail_slot_mapping.to(device=device, dtype=index_dtype),
        slot_mapping=slot_mapping.to(device=device, dtype=index_dtype),
        positions=positions.to(device=device, dtype=index_dtype),
        pool_size=pool_size,
    )


def _run(case, dtype, device, implementation):
    args = _build(case, dtype, device)
    returned = F.kpool_decode_update_and_maybe_write_cache_batched(**args, implementation=implementation)
    assert returned is args["pool_cache"]
    return args["pool_cache"], args["tail_cache"], args


def _copy(args, device, dtype=None):
    """Clone every tensor onto ``device``; floats are cast to ``dtype`` when given."""
    out = {}
    for name, value in args.items():
        if torch.is_tensor(value):
            value = value.clone().to(device)
            if dtype is not None and value.is_floating_point():
                value = value.to(dtype)
        out[name] = value
    return out


def _written_masks(args):
    """Cache regions the call must fill, as CPU masks derived from the index tensors alone."""
    pool_size = args["pool_size"]
    pool_cache, tail_cache = args["pool_cache"], args["tail_cache"]
    block, ring = pool_cache.shape[1], tail_cache.shape[2]
    positions = args["positions"].to(torch.int64).cpu()
    slot_mapping = args["slot_mapping"].to(torch.int64).cpu()
    tail_slot_mapping = args["tail_slot_mapping"].to(torch.int64).cpu()

    pool_mask = torch.zeros(pool_cache.shape, dtype=torch.bool)
    tail_mask = torch.zeros(tail_cache.shape, dtype=torch.bool)
    for row in range(positions.shape[0]):
        for col in range(positions.shape[1]):
            pos = int(positions[row, col])
            slot = int(slot_mapping[row, col])
            tail_slot = int(tail_slot_mapping[row, col])
            if pos >= 0 and slot >= 0 and pos % pool_size == pool_size - 1:
                pool_mask[slot // block, slot % block] = True
            if pos >= 0 and tail_slot >= 0:
                tail_mask[tail_slot // ring, :, pos % ring] = True
    return pool_mask, tail_mask


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.functiontest
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_kpool_decode_update_accuracy(accuracy_backend, case, dtype):
    implementation, target, device = accuracy_backend
    pool, tail, args = _run(case, dtype, device, implementation)
    pool_ref, tail_ref, _ = _run(case, dtype, device, "torch")
    pool_mask, tail_mask = _written_masks(args)
    for name, actual, expected, mask in (
        ("pool_cache", pool, pool_ref, pool_mask),
        ("tail_cache", tail, tail_ref, tail_mask),
    ):
        actual, expected = actual.cpu(), expected.cpu()
        assert_close(actual[mask], expected[mask], dtype, name=f"{OP}.{name}.written[{case['name']}]")
        assert_bitwise_equal(actual[~mask], expected[~mask], phase=f"{name}.untouched[{case['name']}]")


DUAL_CASES = ["completion_at_end", "two_pools", "large_mean_low_var", "wide_scale", "skewed_gate"]


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.functiontest
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case_name", DUAL_CASES)
def test_dual_reference(accuracy_backend, case_name, dtype):
    implementation, target, device = accuracy_backend
    case = next(c for c in CASES if c["name"] == case_name)
    args = _build(case, dtype, device)
    before = _copy(args, device)
    F.kpool_decode_update_and_maybe_write_cache_batched(**args, implementation=implementation)

    baseline = _copy(before, "cpu")
    _ref(**baseline)
    golden = _copy(before, "cpu", torch.float32)
    _ref(**golden)

    pool_mask, tail_mask = _written_masks(args)
    for cache, mask in (("pool_cache", pool_mask), ("tail_cache", tail_mask)):
        assert_dual_close(
            args[cache].cpu()[mask], baseline[cache][mask], golden[cache][mask],
            dtype, name=f"{OP}.{cache}[{case_name}]",
        )


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.functiontest
@pytest.mark.parametrize("dtype", DTYPES)
def test_completed_pool_matches_eager_pooling(accuracy_backend, dtype):
    implementation, target, device = accuracy_backend
    case = _case("completion_at_end")
    args = _build(case, dtype, device)
    F.kpool_decode_update_and_maybe_write_cache_batched(**args, implementation=implementation)

    positions = args["positions"].to(torch.int64)
    pool_size = args["pool_size"]
    slot = positions[0, -1] % pool_size
    start = positions[0, -1] - slot
    ring = args["tail_cache"].shape[2]
    ring_slots = (start + torch.arange(pool_size, device=device)) % ring
    keys = args["tail_cache"][0, 0, ring_slots]
    gates = args["tail_cache"][0, 1, ring_slots]
    probs = torch.softmax(gates.float() + args["ape"].float(), dim=0).to(dtype)
    expected = (probs * keys).sum(dim=0)

    written = args["pool_cache"][args["slot_mapping"][0, -1] // case["block"],
                                 args["slot_mapping"][0, -1] % case["block"]]
    assert_bitwise_equal(written, expected, phase="pooled_key")


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.functiontest
def test_entry_contract(accuracy_backend):
    _, _, device = accuracy_backend
    base = _build(_case("completion_at_end"), torch.bfloat16, device)

    def call(**overrides):
        args = {**base, **overrides}
        return F.kpool_decode_update_and_maybe_write_cache_batched(**args, implementation="torch")

    with pytest.raises(ValueError):
        call(pool_size=0)
    with pytest.raises(ValueError):
        call(pool_size=True)
    with pytest.raises(ValueError):
        call(key=base["key"].float())
    with pytest.raises(ValueError):
        call(key=base["key"].double())
    with pytest.raises(ValueError):
        call(key=base["key"][:, :, :0])
    with pytest.raises(ValueError):
        call(slot_score=base["slot_score"].float())
    with pytest.raises(ValueError):
        call(ape=base["ape"].to(torch.bfloat16))
    with pytest.raises(ValueError):
        call(ape=base["ape"][:2])
    with pytest.raises(ValueError):
        call(pool_cache=base["pool_cache"].float())
    with pytest.raises(ValueError):
        call(tail_cache=base["tail_cache"].float())
    with pytest.raises(ValueError):
        call(tail_cache=base["tail_cache"][:, :, :6])
    with pytest.raises(ValueError):
        call(tail_cache=base["tail_cache"][:, :, :2])
    with pytest.raises(ValueError):
        call(positions=base["positions"][:, :2])
    with pytest.raises(ValueError):
        call(positions=base["positions"].float())
    with pytest.raises(ValueError):
        call(key=base["key"].transpose(1, 2))
    with pytest.raises(ValueError):
        call(pool_cache=base["pool_cache"][:0])
    with pytest.raises(ValueError):
        call(pool_cache=base["pool_cache"][:, :0])
    with pytest.raises(ValueError):
        call(tail_cache=base["tail_cache"][:0])
    with pytest.raises(RuntimeError, match="does not support autograd"):
        call(key=base["key"].detach().requires_grad_(True))


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.functiontest
def test_kpool_decode_update_compiled(accuracy_backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    preload(OP, implementation=implementation)
    args = _build(_case("completion_at_end"), torch.bfloat16, device)

    def run(key, slot_score, ape, pool_cache, tail_cache, tail_slot_mapping, slot_mapping, positions, pool_size):
        return F.kpool_decode_update_and_maybe_write_cache_batched(
            key,
            slot_score,
            ape,
            pool_cache,
            tail_cache,
            tail_slot_mapping,
            slot_mapping,
            positions,
            pool_size,
            implementation=implementation,
        )

    try:
        eager_args = _copy(args, device)
        run(**eager_args)
        compiled_args = _copy(args, device)
        compile_fullgraph(run)(**compiled_args)
        assert_bitwise_equal(compiled_args["pool_cache"], eager_args["pool_cache"], phase=f"{OP}.pool_cache.compiled")
        assert_bitwise_equal(compiled_args["tail_cache"], eager_args["tail_cache"], phase=f"{OP}.tail_cache.compiled")
    finally:
        torch._dynamo.reset()


# ---------------------------------------------------------------------------
# Performance test: reuse Q1TritonKernel/test_common.py profiling_test.
#   NPU  -> torch_npu.profiler, writes ./result_dir/.../kernel_details.csv
#   CUDA -> torch.profiler, prints self_cuda_time_total table
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common dependency missing (e.g. pandas) must not break accuracy tests
    _profiling_test = None

# Representative parametrizations of the main accuracy test (32 CASES x 2 dtypes):
#   completion_at_end + bfloat16: canonical case, one pool completed at the last token
#   two_pools + float16: next_n=8 crossing into a second pool, other dtype
PERF_CASES = [
    ("completion_at_end", torch.bfloat16),
    ("two_pools", torch.float16),
]


@pytest.mark.perftest
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test is unavailable")
@pytest.mark.parametrize(
    "case_name,dtype",
    PERF_CASES,
    ids=[f"{name}-{str(dt).split('.')[-1]}" for name, dt in PERF_CASES],
)
def test_kpool_decode_update_performance(accuracy_backend, case_name, dtype):
    implementation, _, device = accuracy_backend
    device_type = device if isinstance(device, str) else device.type
    case = next(c for c in CASES if c["name"] == case_name)
    # Same seed/dtype/ranges as the accuracy test, tensors built straight on device.
    args = _build(case, dtype, device)

    def fn_triton():
        F.kpool_decode_update_and_maybe_write_cache_batched(**args, implementation=implementation)

    _profiling_test(fn_triton, device_type, torch.device(device_type))
