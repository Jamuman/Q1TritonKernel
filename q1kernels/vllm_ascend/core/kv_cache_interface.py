# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""q1kernels 移植包：vllm_ascend.core.kv_cache_interface（人工裁剪）。

移植说明：只保留被 vllm_ascend.hisparse.c8 引用的 AscendSFAIndexerCacheSpec。上游该类继承
vllm.v1.kv_cache_interface.MLAAttentionSpec，其方法依赖 vllm 运行时（KV cache 分组分配、dtype
工具等），本仓不可得，故只保留类定义与字段（与上游一致），未移植这些方法。
"""
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True, kw_only=True)
class AscendSFAIndexerCacheSpec:
    """KV cache spec for SFA indexer K/scale cache.

    This is a standalone spec (not part of an MLA attention spec group) so that
    the indexer cache can use a different cache dtype.
    """

    is_draft: bool = field(default=False, compare=False)
    non_causal_multi_token_decode: bool = False

    # Indexer keys and their scales are replicated across TP ranks.
    max_tp_shards: int | None = 1
    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.int8
    cache_sparse_li_c8: bool = False
    cache_sparse_li_c4: bool = False
    # True stores [K0 K1][S0 S1]. False stores [K0 S0][K1 S1].
    # TODO: Remove this flag once GLM DSA supports non-contiguous Indexer cache components.
    contiguous_cache_components: bool = True
    cache_dtype_str: str | None = None
    sfa_dcp_replicated_indexer_size: int = 1
    # Each TP rank stores block_size / indexer_cp_size tokens per logical block.
    indexer_cp_size: int = 1

    block_table_block_size: int | None = None
