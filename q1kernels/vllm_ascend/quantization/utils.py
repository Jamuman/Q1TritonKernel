#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""q1kernels 移植包：vllm_ascend.quantization.utils（人工裁剪）。

移植说明：上游模块其余内容依赖 vllm 运行时与 torch_npu，本仓只保留被
vllm_ascend.ops.triton.hy_v4_flash.attention_ops 引用的 DynamicMXQuantScaleAlg，定义与上游一致。
"""
from enum import IntEnum


class DynamicMXQuantScaleAlg(IntEnum):
    MAX_EXPONENT = 0
    CEIL = 1
    FP4_CEIL = 2
