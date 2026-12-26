# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""q1kernels 移植包：vllm_ascend.models.hy_v4_flash.attention_backend（人工裁剪）。

移植说明：上游模块是依赖 vLLM 运行时的 attention backend，本仓只保留被
vllm_ascend.ops.triton.hy_v4_flash.attention_ops 引用（仅类型注解）的 FlashAttentionMetadata，
定义与上游一致。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class FlashAttentionMetadata:
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    precise_decode_reqs: tuple[bool, ...] = ()
    decode_seq_lens: torch.Tensor | None = None
    prefill_reqs: tuple[bool, ...] = ()
    query_start_loc_device: torch.Tensor | None = None
    expanded_window_plan: tuple | None = None
    flashmla_request_slots: torch.Tensor | None = None
    flashmla_request_slots_cpu: tuple[int, ...] = ()
    flashmla_seed_reqs: tuple[bool, ...] = ()
    flashmla_seed_flags: torch.Tensor | None = None
    flashmla_seq_lens: torch.Tensor | None = None
