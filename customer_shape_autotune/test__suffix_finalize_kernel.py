# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-kernel test for `_suffix_finalize_kernel` (spec decode suffix finalize, device=npu).

Source:
  vLLM #60339 (MRV2 suffix decoding), `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py`
  (suffix finalize / `_corpus_draft`);
  local kernel + launcher: `q1kernels/vllm_ascend/ops/triton/spec_decode/suffix_finalize.py`
  (`_suffix_finalize_kernel` + `launch_suffix_finalize`).
Upstream test (ported in-repo, moved in whole):
  test_npu/upstream/vllm_ascend__test_suffix_finalize.py
  It only covers `_suffix_finalize_kernel` (through the Ascend suffix speculator `propose`
  path), so no split/fallback happened; all cases, parametrization, assertions and existing
  marks are kept unchanged, each accuracy case only gains `@pytest.mark.functiontest`.
Kernel under test:
  `_suffix_finalize_kernel`: for every batch row, restore the best local-history match from
  `scratch`, optionally let the corpus vote (`HAS_CORPUS`) win if it matches longer, fill
  invalid slots with `last_sampled`, and with `ADAPTIVE` emit Laplace-smoothed confidence plus
  `last_bucket`/`last_valid`.
Device:
  npu (`suffix_test_utils` skips the module when `current_platform.device_type != "npu"`;
  no CPU fake pass).
Accuracy cases:
  `test_local_matches_reference` (vocab in [4, 16, 1000]),
  `test_corpus_match_must_be_longer_to_win` (2 ids),
  `test_no_draft_without_sampled_token`,
  `test_short_history_does_not_match_clamped_addresses` (length in [1, 2, 3]),
  `test_sparse_slots_at_context_limit` ((max_len, k) in [(32, 1), (257, 3), (8192, 8)]),
  `test_kernel_feature_combinations`
  (5 (k, depth, max_len, corpus_enabled, adaptive) combinations).
Performance case:
  exactly one performance-marked case, `test__suffix_finalize_kernel_performance`.
  Representative upstream parametrization: the largest feature combination of
  `test_kernel_feature_combinations`,
  `(k=8, depth=24, max_len=2048, corpus_enabled=True, adaptive=True)`, which compiles both the
  `HAS_CORPUS` and `ADAPTIVE` paths with K=8, depth=24, 8 scan blocks of real 2K-length
  histories, a 4096-token corpus and 3 sparse request slots. Inputs reuse the upstream
  construction (`_make`/`_set`/`_finish`, same token values/dtypes/ranges, npu device); one
  `_propose` call in setup leaves `scratch`/`accept_stats`/`last_bucket`/`last_valid` exactly
  as the accuracy case hands them to the finalize kernel, `fn_triton` only calls
  `launch_suffix_finalize` (no golden, no assertions), and timing is collected by
  `test_common.profiling_test(fn_triton, "npu", torch.device("npu"))`.
"""

import os
import sys

import numpy as np
import pytest
import torch

from suffix_test_utils import (
    DEVICE,
    _finish,
    _local_draft,
    _make,
    _propose,
    _set,
)

# isort: split
# Shared setup skips unsupported platforms before importing the NPU kernels.
from q1kernels._support.triton_utils import triton  # noqa: E402
from q1kernels.vllm_ascend.ops.triton.spec_decode.suffix_finalize import (  # noqa: E402
    launch_suffix_finalize,
)
from q1kernels.vllm_ascend.worker.v2.spec_decode.suffix.speculator import (  # noqa: E402
    _BUCKET_SLOTS,
    _HASH_MUL,
)

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None


@pytest.mark.functiontest
@pytest.mark.parametrize("vocab", [4, 16, 1000])
def test_local_matches_reference(vocab):
    k, depth, max_reqs, max_len = 6, 8, 8, 300
    rng = np.random.default_rng(vocab)
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=0)
    for _ in range(4):
        hists = []
        for s in range(max_reqs):
            plen, olen = int(rng.integers(1, 60)), int(rng.integers(1, 200))
            toks = rng.integers(0, vocab, plen + olen)
            _set(rs, s, toks[:plen], toks[plen:])
            hists.append(toks)
        drafts, num_valid = _propose(spec, rs, list(range(max_reqs)))
        for s, hist in enumerate(hists):
            ref = _local_draft(hist, k, depth)
            assert num_valid[s] == len(ref)
            assert drafts[s, : len(ref)].tolist() == ref
            # Filler slots carry the last sampled token.
            assert (drafts[s, len(ref) :] == hist[-1]).all()


@pytest.mark.functiontest
@pytest.mark.parametrize(
    "local_prefix,expected",
    [([4], [70, 71, 72]), ([1, 2, 3, 4], [99, 98, 97])],
    ids=["longer-corpus", "equal-length-prefers-local"],
)
def test_corpus_match_must_be_longer_to_win(local_prefix, expected):
    k, depth, max_reqs, max_len = 3, 8, 2, 128
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=1024)
    _set(rs, 0, [], [1, 2, 3, 4, 70, 71, 72])
    _finish(spec, rs, {"done": 0})
    _set(rs, 1, local_prefix + [99, 98, 97], [1, 2, 3, 4])
    drafts, num_valid = _propose(spec, rs, [1])
    assert num_valid[0] == 3
    assert drafts[0].tolist() == expected


@pytest.mark.functiontest
def test_no_draft_without_sampled_token():
    k, depth, max_reqs, max_len = 3, 8, 2, 64
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=0)
    _set(rs, 0, [], [1, 2, 3, 1, 2])
    # A partial prefill samples no token and must not draft.
    drafts, num_valid = _propose(spec, rs, [0], num_sampled=[0])
    assert num_valid[0] == 0
    drafts, num_valid = _propose(spec, rs, [0])
    assert drafts[0].tolist() == [3, 1, 2]


@pytest.mark.functiontest
@pytest.mark.parametrize("length", [1, 2, 3])
def test_short_history_does_not_match_clamped_addresses(length):
    spec, rs = _make(3, 24, 4, 128, corpus_tokens=1024)
    _set(rs, 0, [], [5, 6, 7, 8])
    _finish(spec, rs, {"done": 0})
    history = [5, 6, 7][:length]
    _set(rs, 3, [], history)
    drafts, valid = _propose(spec, rs, [3])
    expected = [] if length == 1 else [7, 8] if length == 2 else [8]
    assert valid.tolist() == [len(expected)]
    assert drafts[0].tolist() == expected + [history[-1]] * (3 - len(expected))


@pytest.mark.functiontest
@pytest.mark.parametrize("max_len,k", [(32, 1), (257, 3), (8192, 8)])
def test_sparse_slots_at_context_limit(max_len, k):
    spec, rs = _make(k, 24, 8, max_len, corpus_tokens=0)
    history = list(range(100, 100 + max_len))
    history[4:8] = [1, 2, 3, 4]
    history[-4:] = [1, 2, 3, 4]
    _set(rs, 6, [], history)
    _set(rs, 1, [], [7])
    drafts, valid = _propose(spec, rs, [6, 1])
    assert drafts[0].tolist() == _local_draft(history, k, 24)
    assert valid.tolist() == [k, 0]
    assert drafts[1].tolist() == [7] * k


@pytest.mark.functiontest
@pytest.mark.parametrize(
    "k,depth,max_len,corpus_enabled,adaptive",
    [
        (1, 1, 300, False, False),
        # A5 regression: corpus voting with K=1 needs an internal width of two.
        (1, 2, 300, True, False),
        (1, 2, 300, True, True),
        (3, 8, 300, False, True),
        (8, 24, 2048, True, True),
    ],
)
def test_kernel_feature_combinations(k, depth, max_len, corpus_enabled, adaptive):
    """Compile each feature path and check local, corpus and fallback outputs."""
    spec, rs = _make(k, depth, 8, max_len, 4096 if corpus_enabled else 0, adaptive=adaptive)
    key = list(range(100, 100 + depth))
    continuation = list(range(300, 300 + k))
    if corpus_enabled:
        _set(rs, 7, [], key + continuation)
        _finish(spec, rs, {"done": 7})

    # Three sparse slots exercise padded request reductions; histories use
    # both partial and full scan blocks, and K=3 requires padded draft lanes.
    local = list(range(1000, 1000 + max_len - 2 * depth - 1)) + key + [700] + key
    corpus_query = list(range(5000, 5000 + max_len - depth)) + key
    histories = [local, corpus_query, [991]]
    slots = [6, 1, 4]
    for slot, history in zip(slots, histories):
        _set(rs, slot, [], history)
    expected = [_local_draft(local, k, depth), continuation if corpus_enabled and depth >= 2 else [], []]
    drafts, valid = _propose(spec, rs, slots)
    for batch_idx, (history, reference) in enumerate(zip(histories, expected)):
        assert valid[batch_idx] == len(reference)
        assert drafts[batch_idx].tolist() == reference + [history[-1]] * (k - len(reference))
        if adaptive:
            confidence = spec.draft_token_confidence_probs[batch_idx].tolist()
            assert confidence == pytest.approx([0.5] * len(reference) + [0.0] * (k - len(reference)))


# Representative accuracy parametrization: the largest feature combination of
# `test_kernel_feature_combinations` (HAS_CORPUS + ADAPTIVE, K=8, depth=24, max_len=2048).
_PERF_K = 8
_PERF_DEPTH = 24
_PERF_MAX_LEN = 2048
_PERF_MAX_REQS = 8
_PERF_CORPUS_TOKENS = 4096
_PERF_ADAPTIVE = True


def _make_perf_inputs():
    """Same construction as `test_kernel_feature_combinations` (same values/dtypes, npu device)."""
    k, depth, max_len = _PERF_K, _PERF_DEPTH, _PERF_MAX_LEN
    spec, rs = _make(k, depth, _PERF_MAX_REQS, max_len, _PERF_CORPUS_TOKENS, adaptive=_PERF_ADAPTIVE)
    key = list(range(100, 100 + depth))
    continuation = list(range(300, 300 + k))
    _set(rs, 7, [], key + continuation)
    _finish(spec, rs, {"done": 7})
    local = list(range(1000, 1000 + max_len - 2 * depth - 1)) + key + [700] + key
    corpus_query = list(range(5000, 5000 + max_len - depth)) + key
    histories = [local, corpus_query, [991]]
    slots = [6, 1, 4]
    for slot, history in zip(slots, histories):
        _set(rs, slot, [], history)
    # One full propose warms the speculator chain and leaves `scratch`, `accept_stats`,
    # `last_bucket` / `last_valid` exactly as the accuracy case feeds the finalize kernel.
    _propose(spec, rs, slots)
    last_sampled = torch.zeros(_PERF_MAX_REQS, 1, dtype=torch.int64, device=DEVICE)
    for s in slots:
        last = int(rs.total_len.gpu[s]) - 1
        last_sampled[s, 0] = rs.all_token_ids.gpu[s, last]
    idx_mapping = torch.tensor(slots, dtype=torch.int32, device=DEVICE)
    num_sampled = torch.ones(len(slots), dtype=torch.int32, device=DEVICE)
    return spec, rs, idx_mapping, last_sampled.view(-1), num_sampled


@pytest.mark.perftest
@pytest.mark.skipif(_profiling_test is None, reason="test_common.profiling_test is unavailable")
@pytest.mark.skipif(DEVICE.type != "npu", reason="requires Ascend NPU")
def test__suffix_finalize_kernel_performance():
    spec, rs, idx_mapping, last_sampled, num_sampled = _make_perf_inputs()
    token_ids = rs.all_token_ids.gpu
    total_len = rs.total_len.gpu

    def fn_triton():
        launch_suffix_finalize(
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            last_sampled,
            spec.scratch,
            spec.scratch.stride(0),
            spec.n_blocks,
            spec.max_model_len + 1,
            spec.corpus,
            spec.corpus.shape[0],
            spec.table,
            spec.drafts,
            spec.num_valid,
            spec.accept_stats,
            spec.last_bucket,
            spec.last_valid,
            spec.draft_token_confidence_probs,
            HAS_CORPUS=spec.has_corpus,
            ADAPTIVE=spec.enable_adaptive_verification,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=spec.num_buckets,
            SLOTS=_BUCKET_SLOTS,
            MAX_DEPTH=spec.max_depth,
            DEPTH_PO2=triton.next_power_of_2(spec.max_depth),
            K=spec.num_speculative_steps,
            K_PO2=triton.next_power_of_2(spec.num_speculative_steps),
            NB_PO2=max(1, triton.next_power_of_2(spec.n_blocks)),
            num_warps=4,
        )

    _profiling_test(fn_triton, "npu", torch.device("npu"))
