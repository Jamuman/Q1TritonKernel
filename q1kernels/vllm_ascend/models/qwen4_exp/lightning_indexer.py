# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""LightningIndexerV2 compressed-key row quantization and cache views for Qwen3.8 QSA.

q1kernels 移植说明：人工裁剪自上游 vllm_ascend/models/qwen4_exp/lightning_indexer.py，
只保留 indexer_cache_views / quantize_indexer_rows 及其依赖的常量，实现保持不变。
依赖 vllm 运行时（forward_context、CUDAGraphMode）、CANN 自定义算子包 cann_ops_transformer、
hardware_profile 的 QLI 调度 / 页表重排路径均未移植。
quant_mode=5（MXFP4）所需的 ops.triton.qwen4_exp.mxfp4 未搬运，调用时显式报错。
"""

from __future__ import annotations

from typing import TypeAlias

import torch

from q1kernels.vllm_ascend.ops.triton.qwen4_exp.qsa import quantize_qsa_indexer_rows
from q1kernels.vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    INDEXER_HEAD_DIM as _HEAD_DIM,
    INDEXER_MXFP4_KEY_BYTES,
    INDEXER_MXFP4_SCALE_BYTES,
)

# 上游定义于 qsa_quantization.py：MXFP4 packet = packed E2M1 keys + E8M0 scales。
INDEXER_MXFP4_PACKET_BYTES = INDEXER_MXFP4_KEY_BYTES + INDEXER_MXFP4_SCALE_BYTES

QSAIndexerCache: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def quantize_indexer_rows(rows: torch.Tensor, quant_mode: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    if quant_mode == 5:
        if rows.shape[-1] != _HEAD_DIM:
            raise ValueError("QSA MXFP4 LightningIndexer requires D128")
        raise ValueError("QSA MXFP4 indexer quantization (quant_mode=5) is not ported to q1kernels")
    # E4M3 uses one FP32 dequantization scale per token and index head.
    if rows.device.type == "npu" and rows.dtype == torch.bfloat16 and rows.ndim == 3 and rows.shape[-1] == _HEAD_DIM:
        return quantize_qsa_indexer_rows(rows)
    values = rows.float()
    scale = values.abs().amax(dim=-1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    scale = torch.where(scale == 0, 1.0, scale)
    return (values / scale).to(torch.float8_e4m3fn), scale


def indexer_cache_views(packet: QSAIndexerCache) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose key and scale tensors for either cache allocation layout."""
    if isinstance(packet, tuple):
        keys, scales = packet
        return keys, scales if keys.dtype == torch.uint8 else scales.squeeze(-1)
    pages, states, heads, width = packet.shape
    mxfp4 = width == INDEXER_MXFP4_PACKET_BYTES
    if heads != 1 or packet.dtype != torch.uint8 or (not mxfp4 and width != _HEAD_DIM + 4):
        raise ValueError("Invalid FP8 indexer cache packet")
    alignment = 2 if mxfp4 else 4
    if packet.storage_offset() % alignment or (pages > 1 and packet.stride(0) % alignment):
        kind = "MXFP4" if mxfp4 else "FP8"
        raise ValueError(f"{kind} indexer cache packet must be {alignment}-byte aligned")
    key_width = INDEXER_MXFP4_KEY_BYTES if mxfp4 else _HEAD_DIM
    keys, scales = packet.view(pages, states * width).split((states * key_width, states * (width - key_width)), dim=-1)
    keys = keys.view(pages, states, 1, key_width)
    if mxfp4:
        return keys, scales.view(torch.float8_e8m0fnu).view(pages, states, 1, INDEXER_MXFP4_SCALE_BYTES // 2, 2)
    return keys.view(torch.float8_e4m3fn), scales.view(torch.float32).view(pages, states, 1)
