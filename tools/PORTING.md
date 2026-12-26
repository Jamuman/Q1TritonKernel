# 上游测试移植规范（q1kernels）

## 目标

`pytest test_npu/` 在只安装 torch、torch_npu、triton（triton-ascend）、numpy、pytest、pyyaml 的 NPU 环境下，
无需安装 vllm / vllm-ascend / fla / verl / mojo_opset 等上游包即可收集并运行。
移植进来的 kernel 源码在本仓 `q1kernels/` 下，可直接修改做性能调优。

## 目录与工具

- `q1kernels/<上游包路径>`：移植的 kernel 源码，目录结构与上游一致（例如
  `q1kernels/vllm_ascend/ops/triton/step5/summary_update.py` 对应上游 `vllm_ascend/ops/triton/step5/summary_update.py`）。
  上游公共工具（`vllm.triton_utils`、`vllm.logger`、`vllm.utils.torch_utils`、`packaging` 等）的 import 已改写为
  `q1kernels._support.*` 下的本地精简实现。
- `test_npu/upstream/`：移植的上游测试及辅助文件（import 已改写为 `q1kernels.*`）。
- `tools/port_upstream.py`：按 import 闭包自动搬运 kernel 源码并改写测试 import，可重复运行。
  只有 `AUTO_PREFIX` 白名单内的上游模块会被自动搬运（清单见 `q1kernels/PORT_MANIFEST.json` 的 `modules`）。
- `tools/port_file.py <上游模块名> ...`：按同样规则只搬运指定模块（人工裁剪前先落盘）。
- `tools/patches/<任务名>.json`：对自动搬运文件的定点改写规则，格式：
  `{"module": "<上游模块名>", "drop_lines_starting_with": ["<行前缀>", ...], "replace": [["<原文>", "<替换>"], ...]}`
- `tools/check_port_deps.py`：静态依赖门禁；`--why <模块名片段>` 打印某模块是从哪个测试经哪些 import 被引用的。
- 上游原始源码在 `../upstream_repos/<仓>/`（只读，不要修改）。

## 哪些文件可以改

- **自动搬运文件**（在 `AUTO_PREFIX` 内）：不要手改。需要调整时写 patch 规则（JSON），每个任务使用自己独立的 JSON 文件。
- **人工裁剪模块**：`AUTO_PREFIX` 之外的模块（`vllm_ascend.models.*`、`vllm_ascend.attention.*`、`vllm_ascend.core.*`、
  `vllm_ascend.quantization.*`、`vllm_ascend.worker.*`、`verl.*` 等）。先用 `tools/port_file.py` 落盘到
  `q1kernels/` 下同路径，再手工裁剪；主脚本不会覆盖这些文件。
- **测试与辅助文件**（`test_npu/upstream/`）：可以直接修改。文件名保持不变。
  修改过的测试文件必须登记到 `q1kernels/PORT_MANIFEST.json` 的 `manual_files`，否则重跑 `port_upstream.py`
  会报“人工修改但未登记”并以退出码 2 结束（不会覆盖）。
- 不要修改 `tools/port_upstream.py` 与 `tools/patches/base.json`、`fla.json`（由主 agent 维护）。

## 依赖规则（门禁标准）

1. 导入阶段不允许出现白名单以外的三方包。白名单 = `torch`、`torch_npu`、`numpy`、`triton`、`pytest`、`yaml` + 标准库 + 仓内模块。
2. `from X import a, b` 中的名字必须在 X 的模块级真实存在。
3. 不允许 import vllm / vllm_ascend / fla / verl / sglang / megatron / mojo_opset 原包。
4. 只在 `try/except`、`if xxx.is_available()` 分支内出现的可选依赖可以保留（门禁记为可选，不算违规）。
   函数体内的 import（门禁记为延迟）只有在用例执行不到时才可以保留；用例会执行到的，必须换成等价的本地实现，
   或者给该用例加 `skipif`（缺包时跳过并写明原因），不能让用例以 ImportError 失败。
5. 语义保持：kernel 的计算逻辑不得改动；裁剪只删除“本测试用不到的类/函数/分支”，不得改变被测函数的行为。
6. 测试里的参考实现若依赖上游运行时，改为等价的本地实现或纯 torch 参考，并在文件头 docstring 追加“移植说明”。

## 自检命令

门禁（输出中只关注与自己任务相关的文件）：

    wsl python3 /mnt/c/Users/li183/Documents/Trae-CN/temp_20261224_01/Q1TritonKernel/tools/check_port_deps.py

import 链：

    wsl python3 /mnt/c/Users/li183/Documents/Trae-CN/temp_20261224_01/Q1TritonKernel/tools/check_port_deps.py --why <模块名片段>

语法检查（把文件路径换成 /mnt/c/ 形式）：

    wsl python3 -c "import ast,sys;[ast.parse(open(f,encoding='utf-8').read()) for f in sys.argv[1:]]" <文件...>

本机没有 torch / NPU，无法实跑；以“门禁中与自己任务相关的条目为 0 + 语法通过”为交付标准。

## 反馈格式（不超过 15 行，不要粘贴代码）

- 新增 / 修改的文件路径
- 仍需主 agent 处理的事项
- 门禁中与本任务相关的剩余条目（应为 0）
