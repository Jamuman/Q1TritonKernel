---
name: triton-generalization-case
description: 为 Q1TritonKernel 表格中的 P0 算子生成自包含的泛化性精度测试用例（Q4TritonKernel 风格）。用于把表内 GitHub 链接对应的 Triton kernel 提取到本地测试文件并覆盖多组泛化 shape/config/dtype。
---

# Q1 Triton 算子泛化性测试用例生成规范

## 1. 背景与目标

`2027Q1高优算子.xlsx` 的“高优先级算子清单 (汇总)”列出了 P0 算子及其 GitHub 源码/PR 链接。
需要在本地仓库 `Q1TritonKernel` 内生成 **不超过 100 个 pytest 测试函数**，用于算子 **泛化性精度测试**，整套用例在目标加速器（Ascend NPU 或 CUDA GPU）上预期 **1 小时内** 跑完。

- 表格元数据：`generalization_tests/assignments/table_linked_kernels.json`
- 任务分配与文件清单：`generalization_tests/assignments/<group>.json`
- 生成目录：`generalization_tests/tests/<upstream_repo>/`
- 每个测试函数的 manifest 片段写入：`generalization_tests/assignments/fragments/<group>.json`

> 不要修改本规范、分配文件、`2027Q1高优算子.xlsx` 或 `upstream_repos/` 下的任何源码。

## 2. 参考格式（Q4TritonKernel）

格式参考 `C:/Users/li183/AppData/Local/Temp/q4repo/Q4TritonKernel-main/` 中的：
- `customer_shape_autotune/test__fia_prep_kernel.py`
- `customer_shape_autotune/test__pool_kernel.py`
- `vllm/1_test__fused_embed_norm_kernel_vllm.py`

核心原则（必须遵守）：

1. **单文件自包含**：每个测试文件自己包含被测算子代码、host launcher、PyTorch golden reference 和 pytest 用例；不得 `import vllm` / `vllm_ascend` / `fla` / `sglang` / `liger_kernel` / `verl` / `mojo_opset` 等上游包，也不要在测试运行时联网或读取 `upstream_repos/`。
2. **算子代码逐行照搬本地源码**：从分配文件中 `local_source` 指向的本地源码复制目标 kernel（以及它直接调用的同文件 helper kernel/常量/小函数），保持数学逻辑和 signature 不变，仅允许调整 import 和必要的装饰器/后端兼容处理。
3. **host launcher**：优先照搬源码中对应 launcher/wrapper 的 Triton 启动逻辑（参数、constexpr、grid、stride、dtype、对齐约束）；若上游 wrapper 依赖复杂训练框架或外部包，只提取/改写最小启动逻辑，但必须真实调用被测 kernel。
4. **PyTorch golden reference**：测试内独立实现纯 PyTorch 参考并与 kernel 输出比较；元数据/索引类用精确比较或集合/范围断言；不要写空测试或只有 `assert True`。
5. **设备选择**：参考 Q4 风格但按本文件要求显式选择 NPU/CUDA；禁止 CPU 上“假通过”。无可用设备时 skip（或按 Q4 的 `pytestmark = skipif(DEVICE is None)`）。

## 3. 本地源码位置

所有源码已拉到本地（不要再访问网络）：

| 上游 repo | 本地根目录（相对 `temp_20261224_01/`） | 克隆 commit |
|---|---|---|
| vllm-project/vllm | `upstream_repos/vllm` | 59e27f2 |
| vllm-project/vllm-ascend | `upstream_repos/vllm-ascend` | ce2c39a |
| fla-org/flash-linear-attention | `upstream_repos/flash-linear-attention` | c898686 |
| sgl-project/sglang | `upstream_repos/sglang` | 28bf1376 |
| linkedin/Liger-Kernel | `upstream_repos/Liger-Kernel` | b8acbbe |
| volcengine/verl | `upstream_repos/verl` | 0e2a5c6 |
| XPU-Forces/mojo_opset | `upstream_repos/mojo_opset`（主分支） | fb0ff78 |
| mojo_opset PR 快照 | `upstream_repos/mojo_opset_prs`（`pr<PR号>_...` 文件） | 各 PR head |

分配 JSON 中的 `local_source` 已给出目标 kernel 所在文件的绝对路径；若需要同 repo 的其他 helper 文件，可在本地 repo 中查找。

## 4. 测试文件结构（必须遵循）

```python
# SPDX-License-Identifier: Apache-2.0
"""<kernel_name> 的泛化性精度测试。

Source: <表格中的 GitHub 链接>
Local source: upstream_repos/<repo>/<path>#L<line> (commit <sha>)
Semantics: <算子数学语义/输入输出布局/约束>
Generalization: <覆盖哪些 shape/dtype/config 变化与边界>
Device: <npu|cuda|any>（无设备时 skip；禁止 CPU 假通过）
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
def _select_device():
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    return None


DEVICE = _select_device()

# 需要 CUDA-only 时：DEVICE = "cuda" if torch.cuda.is_available() else None
# 需要 NPU-only 时：DEVICE = "npu" if (torch_npu and torch.npu.is_available()) else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ... 必要时复制同文件 helper kernel/常量
# ... host launcher函数


# ===== PyTorch golden reference =====
def _golden(...):
    ...


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(..., id="tail_non_pow2"),
        pytest.param(..., id="..."),
    ],
)
def test_<kernel_name_without_leading_underscore>(case):
    ...
```

### 4.1 设备规则

- 分配 JSON 的 `device` 字段：
  - `cuda`：仅 CUDA；无 CUDA 则 `skipif`（适用于 vLLM nvidia、SGLang CUDA 专用、verl lce_cuda 等）。
  - `npu`：仅 Ascend NPU；无 NPU 则 `skipif`（vllm-ascend、mojo_opset PR、Liger Ascend、verl lce_asc 等）。
  - `any`：优先 `npu`（若 `torch_npu` 可用且 `torch.npu.is_available()`），否则 `cuda`；两者都无则 skip。
- 不要为了让测试在 CPU 通过而把加速器用例改成 CPU 用例。
- 源 kernel 使用 `tl.extra.cuda` / `triton.tools.tensor_descriptor` / `compile_hint` 等后端特性时，按源码要求适配或设为对应设备，并在文件 docstring 说明。

### 4.2 算子提取规则

- 复制目标 kernel 的完整函数体（含 `@triton.jit` / `@triton.autotune` / `@triton.heuristics` 装饰器）。
- 若目标 kernel 调用同文件中的 `@triton.jit` helper（如 `_pooled_blocked`、`_rms_norm`）或常量，一并复制。
- 上游 `@triton.autotune` 的搜索空间可能很大，精度测试可保留该装饰器但把 `configs` 缩小为 1–3 个合法配置（保持 `key` 不变），或者直接使用 `@triton.jit` 固定启动配置；**必须保证不改变数学语义**，并在 docstring 的 `Notes` 中说明。
- 若源码通过 `from xxx import helper` 引用同 repo 其他文件里的 Triton helper，也可以将该 helper 复制进测试文件（保持逐行逻辑），不要留下上游 import。
- 若 kernel 依赖特殊的输入元数据（paged table、cu_seqlens、metadata tensor、`tl.constexpr` 开关），按源文件契约在测试里构造最小的合法输入；golden reference 必须按同一契约计算。

### 4.3 泛化性参数设计

每个测试函数必须用 `@pytest.mark.parametrize` 覆盖 **2–4 个泛化变体**（建议至少 3 个），并包含下表中适用的维度：

- shape：非 2 的幂/尾部（tail）、不同 batch/seq/head/block/page 配置、至少一个极小规模和一个含尾块的规模；
- dtype：源码支持范围内切换（如 fp32/fp16/bf16；量化路径覆盖其合法打包 dtype/scale）；
- 配置/分支：constexpr 开关、varlen/mask/边界值、多段 batch、strided input（若 kernel 支持）；
- 不要构造非法/越界组合；对某些源码明确不支持的变体不要硬凑。

**运行时控制**：
- 测试张量必须很小（典型：batch≤4、seq/tokens≤128、heads≤4、hidden/dim≤256、page≤16、vocab≤512；源约束必须更大时取最小合法值），保证每个变体单次执行很快。
- 避免大规模 autotune 搜索；避免生成 1000+ case 的 CSV 驱动测试（本任务只要求每函数 2–4 个变体）。
- 每个测试文件应在 import/collection 阶段不做设备分配或计算；设备与输入在测试函数内创建并 `synchronize` 后比较。

### 4.4 精度判定与容差

- 浮点输出用 `torch.testing.assert_close`；默认容差：
  - `float32`: `rtol=1e-4, atol=1e-4`（严格算子可收紧到 `1e-5`；reduction 类可放宽到 `1e-3` 并说明）
  - `float16`: `rtol=2e-2, atol=2e-2`（或 `1e-3`，视 kernel 计算/中间精度）
  - `bfloat16`: `rtol=3e-2, atol=3e-2`（Q4 常用 `5e-3`，若输出 BF16 量化主导可用 `5e-3`）
  - 量化/fp8/fp4/int8 路径：比较反量化结果或打包位模式，使用源码语义允许的误差；整数/索引/元数据输出必须精确相等或满足明确不变量。
- 不能不加分析地全局放宽容差；放宽时必须在 docstring 说明原因。
- `assert_close` 前检查 shape、dtype；浮点输出额外检查 `torch.isfinite(actual).all()`（若 kernel 语义允许 NaN/Inf 除外）。

### 4.5 测试函数与文件命名

- 文件路径与测试函数名、覆盖 kernel、设备、预算以分配的 `<group>.json` 为准，**严格按分配生成，不要自行改名、合并或拆分**（除非分配中明确列为同一文件多测试函数）。
- 文件头/测试函数名按分配；每个测试函数必须有 `@pytest.mark.functiontest`、`@pytest.mark.generalization`、`@pytest.mark.budget(seconds=<N>)` 与 `@pytest.mark.parametrize`。
- 每个测试文件的 `if __name__ == "__main__":` 可选：`sys.exit(pytest.main([__file__, "-v", "-s"]))`，方便单独运行。

## 5. Manifest 片段

每个测试函数写一条 JSON 记录到 `generalization_tests/assignments/fragments/<group>.json`（数组）：

```json
[
  {
    "test_function": "generalization_tests/tests/vllm/01_test__qsa_mqa_paged_uniform_kernel.py::test_qsa_mqa_paged_uniform_kernel",
    "file": "generalization_tests/tests/vllm/01_test__qsa_mqa_paged_uniform_kernel.py",
    "kernels": ["_qsa_mqa_paged_uniform_kernel"],
    "source_urls": ["https://github.com/..."],
    "local_source": "upstream_repos/vllm/.../qsa_indexer.py#L20",
    "variants": 3,
    "device": "cuda",
    "estimated_seconds": 15,
    "notes": "关键假设/限制/容差原因"
  }
]
```

- `variants` 填 parametrize 变体数量；`estimated_seconds` 为该测试函数（含全部变体与首次 JIT）的保守上限估计；每组的估计总和不得超过分配中的 `budget_seconds`。
- 所有分配文件里的测试函数都必须有且仅有一条对应 manifest 记录。

## 6. 自检（完成前必须做）

1. 语法：`wsl bash -lc "python3 -m py_compile /mnt/c/Users/li183/Documents/Trae-CN/temp_20261224_01/Q1TritonKernel/<file> ..."`；
2. 用正则/AST 确认每个文件 `def test_` 数量、名称与分配一致；
3. 确认 manifest 片段是合法 JSON、条数等于分配测试函数数、`kernels`/`source_urls` 与分配一致、`estimated_seconds` 总和在预算内；
4. 确认文件内没有 `import vllm`、`vllm_ascend`、`fla`、`sglang`、`liger_kernel`、`verl`、`mojo_opset` 等上游 import（字符串/docstring 除外），没有网络调用 / sleep / 写文件；
5. 本机无加速器与 triton 时无法实跑，只需在最终反馈中说明“未实跑”。

## 7. 输出约束（减少主 agent 上下文）

- 写文件用 Write/Edit 工具直接落盘，不要在回复中粘贴测试代码。
- 最终回复给主 agent 不超过 10 行：完成文件数、测试函数数、manifest 条数、预计总秒数、未完成/风险点。
