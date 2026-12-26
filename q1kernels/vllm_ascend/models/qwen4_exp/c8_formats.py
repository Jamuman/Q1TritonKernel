# SPDX-License-Identifier: Apache-2.0
"""INT8 C8 (Ascend A2 / A3) scale contract and indexer cache views for Qwen3.8 QSA.

q1kernels 移植说明：人工裁剪自上游 vllm_ascend/models/qwen4_exp/c8_formats.py，
只保留 ops/triton/qwen4_exp/qsa.py 引用的 INT8 C8 常量与 qsa_int8_c8_indexer_cache_views，
实现保持不变。依赖 vllm/vllm_ascend 运行时的 KV-cache 格式解析、硬件能力校验、
KV-cache spec 与 ModelSlim 配方相关函数均未移植。
"""

from __future__ import annotations

from typing import Final

import torch

INT8_C8_SCALE_BYTES: Final = 4
INT8_C8_QUANT_MAX: Final = 127
INT8_C8_SCALE_MIN: Final = torch.finfo(torch.float32).eps


def qsa_int8_c8_indexer_cache_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose dense INT8 codes and FP16 scales within each A2/A3 indexer page."""
    if cache.ndim != 4 or cache.dtype != torch.int8 or min(cache.shape) <= 0:
        raise ValueError("QSA INT8 C8 indexer cache must be a nonempty 4-D INT8 tensor")
    width = cache.shape[-1] - INT8_C8_SCALE_BYTES
    if width <= 0 or width % INT8_C8_SCALE_BYTES or cache.stride(-1) != 1:
        raise ValueError("QSA INT8 C8 head width must be positive and FP32 aligned")
    if (
        any(stride % INT8_C8_SCALE_BYTES for stride in cache.stride()[:-1])
        or cache.storage_offset() % INT8_C8_SCALE_BYTES
    ):
        raise ValueError("QSA INT8 C8 page and record offsets must be FP32 aligned")
    if cache.shape[2] != 1:
        raise ValueError("QSA INT8 C8 indexer requires one KV head")
    pages, states = cache.shape[:2]
    codes = cache.as_strided((pages, states, 1, width), (cache.stride(0), width, width, 1))
    scale_storage = cache.view(torch.float16)
    scales = scale_storage.as_strided(
        (pages, states, 1),
        (cache.stride(0) // 2, 1, 1),
        storage_offset=cache.storage_offset() // 2 + states * width // 2,
    )
    return codes, scales


__all__ = [
    "INT8_C8_QUANT_MAX",
    "INT8_C8_SCALE_BYTES",
    "INT8_C8_SCALE_MIN",
    "qsa_int8_c8_indexer_cache_views",
]
