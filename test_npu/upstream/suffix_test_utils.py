# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared setup and references for MRV2 suffix NPU tests.

移植说明：``vllm.platforms.current_platform`` 改用 ``q1kernels._support.platforms`` 的本地占位实现
（只提供 ``device_type``，按 torch_npu 是否可用探测）；``AscendSuffixSpeculator`` 改用 q1kernels 下
人工裁剪的同名模块（宿主逻辑取自 vLLM 的 SuffixSpeculator，kernel 为 NPU 版 launch_suffix_*）；
``NewRequestData`` 用本文件的本地等价 dataclass 代替 vLLM 运行时类型。``_make`` 的构造方式、
``_propose`` 的调用方式与各用例的断言均不变。
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from q1kernels._support.platforms import current_platform

if current_platform.device_type != "npu":
    pytest.skip("requires Ascend NPU", allow_module_level=True)

from q1kernels.vllm_ascend.worker.v2.spec_decode.suffix.speculator import AscendSuffixSpeculator  # noqa: E402

DEVICE = torch.device("npu")


@dataclass
class NewRequestData:
    """``vllm.v1.core.sched.output.NewRequestData`` 的本地等价 dataclass。

    字段名与顺序同上游，只保留不依赖 vLLM 运行时的字段（省略 mm_features / sampling_params /
    pooling_params / lora_request）。用例只用它作 ``Mock(spec=NewRequestData)`` 的规格，
    ``AscendSuffixSpeculator.add_request`` 不读取其中的字段。
    """

    req_id: str
    prompt_token_ids: list[int] | None
    # One int32 array per KV cache group.
    packed_block_ids: tuple[Any, ...]
    num_computed_tokens: int
    # All the tokens to prefill: the prompt, plus any generated tokens on resume.
    prefill_token_ids: list[int]
    prompt_embeds: torch.Tensor | None = None
    prompt_is_token_ids: list[bool] | None = None
    prompt_embeds_offset: int = 0
    replay_start: int = 0


def _local_draft(hist, k, depth):
    """Continuation of the longest, rightmost earlier occurrence of a suffix
    of ``hist`` within ``hist`` (empty if no token matches)."""
    best_len, best_pos = 0, 0
    for i in range(1, len(hist)):
        m = 0
        while m < depth and i - 1 - m >= 0 and hist[i - 1 - m] == hist[-1 - m]:
            m += 1
        if m > 0 and (m, i) >= (best_len, best_pos):
            best_len, best_pos = m, i
    return [int(t) for t in hist[best_pos : best_pos + k]] if best_len else []


def _follows_in_corpus(docs, hist, draft, n=2):
    """Draft continues some occurrence of hist's last n tokens in a doc."""
    tail = [int(t) for t in hist[-n:]]
    for doc in docs:
        for i in range(n, len(doc)):
            if doc[i - n : i] == tail and doc[i : i + len(draft)] == draft:
                return True
    return False


def _make(k, depth, max_reqs, max_len, corpus_tokens, adaptive=False):
    spec = SimpleNamespace(
        num_speculative_tokens=k,
        suffix_decoding_max_tree_depth=depth,
        suffix_decoding_corpus_tokens=corpus_tokens,
        enable_adaptive_verification=adaptive,
        suffix_decoding_max_cached_requests=10000,
    )
    cfg = SimpleNamespace(
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=max_reqs),
        model_config=SimpleNamespace(max_model_len=max_len),
    )

    def buf(*shape):
        return SimpleNamespace(gpu=torch.zeros(*shape, dtype=torch.int32, device=DEVICE))

    req_states = SimpleNamespace(
        all_token_ids=buf(max_reqs, max_len),
        total_len=buf(max_reqs),
        prompt_len=SimpleNamespace(np=np.zeros(max_reqs, dtype=np.int32)),
        req_id_to_index={},
    )
    return AscendSuffixSpeculator(cfg, DEVICE, req_states), req_states


def _set(req_states, slot, prompt, output):
    toks = [int(t) for t in prompt] + [int(t) for t in output]
    req_states.all_token_ids.gpu[slot, : len(toks)] = torch.tensor(toks)
    req_states.total_len.gpu[slot] = len(toks)
    req_states.prompt_len.np[slot] = len(prompt)


def _finish(spec, req_states, slot_by_id):
    req_states.req_id_to_index = dict(slot_by_id)
    spec.on_requests_finished(list(slot_by_id))


def _propose(spec, req_states, slots, num_sampled=None, num_rejected=None):
    n = len(slots)
    max_reqs = req_states.total_len.gpu.shape[0]
    last_sampled = torch.zeros(max_reqs, 1, dtype=torch.int64, device=DEVICE)
    for s in slots:
        last = int(req_states.total_len.gpu[s]) - 1
        last_sampled[s, 0] = req_states.all_token_ids.gpu[s, last]
    batch = SimpleNamespace(
        num_reqs=n,
        idx_mapping=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        idx_mapping_np=np.array(slots),
    )
    if num_sampled is None:
        num_sampled = [1] * n
    if num_rejected is None:
        num_rejected = [0] * n
    drafts = spec.propose(
        batch,
        None,
        None,
        None,
        None,
        torch.tensor(num_sampled, dtype=torch.int32, device=DEVICE),
        torch.tensor(num_rejected, dtype=torch.int32, device=DEVICE),
        last_sampled,
        None,
        None,
        None,
    )
    return drafts.cpu().numpy(), spec.num_valid[:n].cpu().numpy()
