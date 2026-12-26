# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""q1kernels 移植包：vllm_ascend.models.hy_v4_flash.engram（人工裁剪）。

上游简介：HYV4 Flash Engram with request-local n-grams and TP-sharded row storage.

移植说明：只保留 ``vllm_ascend__test_hy4_engram_lookup`` 用到的宿主映射查表路径——只读注册的
``ReadOnlyHostUvaBuffer``，以及 ``FlashEmbedding`` 的 ``prefetch_rows`` / ``gather_rows`` /
``_dequant_int8`` / ``forward`` 等查表方法，计算逻辑与上游一致。依赖 vLLM 运行时（配置、
TP/DP 进程组、forward context、权重加载、worker model state）的部分未移植：n-gram 哈希
（``FlashNgramHashState`` 等）、``FlashEmbedding`` 的 ``__init__`` / ``_allocate_storage`` /
``load_weight`` 等构造与加载路径、``PageableEngramBuffer``、``ReadOnlySharedUvaBuffer``、
``FlashEngram`` 与 ``FlashModelState``。因此 ``FlashEmbedding`` 需像测试中那样通过 ``__new__`` 加
``torch.nn.Module.__init__`` 创建并逐个设置属性。唯一改写的代码行：vLLM logger 的 ``info_once``
换成本地 logger 的 ``info``（不再按消息去重）。
"""

from typing import Any, cast

import torch
import torch_npu
from torch import nn

from q1kernels._support.logger import logger
from q1kernels.vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, HostUvaBuffer, SharedUvaBuffer

_ACL_HOST_REG_READONLY = 0x8


class _ReadOnlyHostLibrary:
    """Add the read-only bit to this HY4 instance's host registration only."""

    def __init__(self, library):
        self._library = library

    def aclrtHostRegisterV2(self, pointer, size, flags):
        return self._library.aclrtHostRegisterV2(pointer, size, flags | _ACL_HOST_REG_READONLY)

    def __getattr__(self, name):
        return getattr(self._library, name)


class _ReadOnlyRegistration:
    @property
    def lib(self):
        return self._registration_library

    @lib.setter
    def lib(self, library):
        # Base constructors bind their runtime here. Wrap it per instance;
        # never replace a function on the shared CDLL or DeviceOperator.
        self._registration_library = _ReadOnlyHostLibrary(library)


class ReadOnlyHostUvaBuffer(_ReadOnlyRegistration, HostUvaBuffer):
    """HY4 read-only registration with the inherited private-buffer lifetime."""

    lib: Any


def decode_e4m3fn(bits: torch.Tensor) -> torch.Tensor:
    """Decode FP8 bytes without requiring float8 tensor support on device."""
    bits = bits.int()
    exp = (bits >> 3) & 15
    fraction = (bits & 7).float() / 8
    magnitude = torch.exp2(exp.float().clamp_min(1) - 7)
    magnitude = magnitude * (fraction + (exp != 0))
    value = torch.where(bits >= 128, -magnitude, magnitude)
    return value.masked_fill((bits & 127) == 127, torch.nan)


class FlashEmbedding(nn.Module):
    def _dequant_int8(self, rows, flat_local):
        scale = self.embedding.scale
        group = self.scale_group
        width = rows.shape[-1]
        if group is None or width % group:
            raise ValueError("INT8 Engram table has no valid group scale")
        scales = scale.index_select(0, flat_local).float()
        codes = rows.float().unflatten(-1, (width // group, group))
        scales = scales.view(*codes.shape[:-2], width // group, 1)
        return (codes * scales).flatten(-2)

    def _prefetch_int8(self, hashes, *, out=None):
        weight: Any = self._host_buffers.get("weight")
        scale: Any = self._host_buffers.get("scale")
        if (
            hashes.device.type == "npu"
            and getattr(weight, "ptrs", None) is not None
            and getattr(scale, "ptrs", None) is not None
        ):
            from q1kernels.vllm_ascend.ops.triton.hy_v4_flash.engram_lookup import gather_flash_engram_rows

            logger.info(
                "HYV4 Flash INT8 Engram UVA: read-only weight/scale, group=%d local_heads=%d",
                self.scale_group,
                self.head_end - self.head_start,
            )
            return gather_flash_engram_rows(
                hashes,
                weight.ptrs,
                scale.ptrs,
                self.head_start,
                self.head_end,
                self.vocab_start,
                self.vocab_end,
                width=self.dim,
                chunk_rows=CHUNK_ROWS,
                contiguous_bf16=False,
                int8_group=self.scale_group,
                out=out,
            )
        local_hashes = hashes[:, self.head_start : self.head_end]
        rows, flat_local = self.gather_rows(hashes)
        rows = self._dequant_int8(rows, flat_local)
        owned = (local_hashes >= self.vocab_start) & (local_hashes < self.vocab_end)
        rows = rows.masked_fill(~owned.unsqueeze(-1).to(rows.device), 0)
        rows = rows.to(hashes.device)
        if out is not None:
            if (
                out.shape != rows.shape
                or out.dtype != rows.dtype
                or out.device != rows.device
                or not out.is_contiguous()
            ):
                raise ValueError("HY4 mapped Engram output must be a contiguous FP32 tensor on the hash device")
            return out.copy_(rows)
        return rows

    @property
    def has_decode_bf16_mapping(self):
        weight = self._host_buffers.get("weight")
        return (
            self.map_decode_bf16
            and self.embedding.weight.dtype == torch.bfloat16
            and weight is not None
            and getattr(weight, "ptrs", None) is not None
        )

    def prefetch_rows(self, hashes, *, out=None):
        if self.int8:
            return self._prefetch_int8(hashes, out=out)

        from q1kernels.vllm_ascend.ops.triton.hy_v4_flash.engram_lookup import gather_flash_engram_rows

        weight = self._host_buffers["weight"]
        scale = self._host_buffers.get("weight_scale_inv") if self.fp8 else None
        return gather_flash_engram_rows(
            hashes,
            weight.ptrs,
            scale.ptrs if scale is not None else None,
            self.head_start,
            self.head_end,
            self.vocab_start,
            self.vocab_end,
            width=weight.tensor.size(1),
            chunk_rows=CHUNK_ROWS,
            contiguous_bf16=isinstance(weight, (HostUvaBuffer, SharedUvaBuffer))
            and cast(torch.Tensor, weight.tensor).dtype == torch.bfloat16,
            out=out,
        )

    def gather_rows(self, hashes):
        indices = hashes[:, self.head_start : self.head_end].long() - self.vocab_start
        local = indices.clamp(0, self.vocab_end - self.vocab_start - 1)
        weight = self.embedding.weight
        flat_local = local.flatten().to(weight.device)
        return weight.index_select(0, flat_local).view(*indices.shape, self.dim), flat_local

    def forward(self, hashes):
        # Eager serving also has stable table mappings; it does not need graph
        # capture to consume the same mapped BF16/FP8 row-gather wrapper.
        if hashes.device.type == "npu" and getattr(self._host_buffers.get("weight"), "ptrs", None) is not None:
            return self.prefetch_rows(hashes)
        rows, flat_local = self.gather_rows(hashes)
        if self.int8:
            return self._dequant_int8(rows, flat_local).to(hashes.device)
        rows = rows.to(hashes.device)
        if self.fp8:
            scale = self.embedding.weight_scale_inv
            scales = scale.index_select(0, flat_local).view(rows.shape[:-1]).to(hashes.device)
            rows = decode_e4m3fn(rows) * scales.float().unsqueeze(-1)
        return rows.float()
