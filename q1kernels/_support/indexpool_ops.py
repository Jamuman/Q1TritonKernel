# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm.models.hy_v4_flash.amd.indexpool_ops 的本地精简实现。

只保留被 vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 引用的 fwht_quantize
（纯 torch 实现，与上游一致）；其余依赖 vLLM 运行时的函数未移植。
"""

import torch

INDEX_DIM = 128
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def fwht_quantize(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if vectors.ndim != 2 or vectors.shape[1] != INDEX_DIM:
        raise ValueError("IndexPool quantization requires [rows, 128] vectors")
    x = vectors.float()
    stride = 1
    while stride < INDEX_DIM:
        pairs = x.reshape(-1, 2, stride)
        left, right = pairs[:, 0], pairs[:, 1]
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    x = x * INDEX_DIM**-0.5
    scale = torch.exp2(
        torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / FP8_MAX))
    )
    quant = (x / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return quant, scale
