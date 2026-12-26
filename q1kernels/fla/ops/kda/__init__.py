# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from q1kernels.fla.backends import TileLangBackend, TritonAscendBackend
from q1kernels.fla.ops.kda.chunk import chunk_kda
from q1kernels.fla.ops.kda.fused_recurrent import fused_recurrent_kda
from q1kernels.fla.ops.kda.gate import fused_kda_gate, naive_kda_gate, naive_kda_lowerbound_gate

__all__ = [
    'chunk_kda',
    'fused_kda_gate',
    'fused_recurrent_kda',
    'naive_kda_gate',
    'naive_kda_lowerbound_gate',
]


from q1kernels.fla.ops.kda.backends import flash_kda  # noqa: F401

if TileLangBackend.is_available():
    from q1kernels.fla.ops.kda.backends import tilelang  # noqa: F401

if TritonAscendBackend.is_available():
    from q1kernels.fla.ops.kda.backends import triton_ascend  # noqa: F401
