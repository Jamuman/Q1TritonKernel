---
name: triton-perf-case
description: Adds pytest performance cases to Triton kernel test scripts by reusing test_common.profiling_test on NPU and CUDA. Use when the user asks to add 性能用例 or 性能测试 to a kernel test script. Do not use for writing accuracy tests or standalone micro-benchmarks.
---

# Triton 算子性能用例补充

适用于 Q1TritonKernel 下已有的 pytest 精度测试脚本。目标：在不动精度用例的前提下追加性能用例，统一调用 `test_common.profiling_test`，同一份代码在 NPU 与 CUDA 上都能执行。

## 1. 先确认现状

- `grep -n "profiling_test\|def test_.*performance"` 检查该脚本是否已有性能用例；已有则跳过，不要重复追加。
- 找到四样东西：kernel 定义、launcher（host wrapper 的 Python 函数名与参数）、精度用例的 `TEST_CASES`、脚本里已有的设备获取方式。

## 2. 追加位置与结构

所有性能代码追加在 `if __name__ == "__main__":` 之前；顶部补 `import os`。结构固定为五段：

1. **路径与导入**：父目录（`Q1TritonKernel`）加入 `sys.path`，`from test_common import profiling_test as _profiling_test`，用 `try/except` 兜底置 `None`。`test_common` 顶层 `import pandas`，缺依赖时不能让精度用例一起挂掉。
2. **用例表** `PERF_CASES`：**必须与精度用例的 `TEST_CASES` 完全一致**（同 shape、同数量、同顺序），直接复用同一份列表，不要新增、裁剪、缩放或改写任何一组用例。
3. **输入构造** `_make_perf_inputs(...)`：固定 `torch.manual_seed`，张量直接用 `device=` 建在目标设备上，dtype 与数值范围与精度用例保持一致。
4. **执行包装** `run_perf_case(...)`：把 launcher 调用包成无参闭包 `fn_triton`；`_profiling_test(fn_triton, device.type, device)`。
5. **pytest 用例**：`parametrize` + 两个 `skipif`（`device.type == "cpu"`、`_profiling_test is None`）。

脚本可能在没有 pytest 的环境下被 import，保持仓库既有写法：`try: import pytest` 后统一用 `if pytest is not None:` 包住用例定义。

完整骨架见 `assets/perf_case_template.py`，复制后替换 kernel 名、launcher 与输入构造。

## 3. 必须遵守的细节

- **用例不得自行构造**：性能用例的 shape 只能来自精度用例，精度用例有几组就采集几组。不要因为显存、耗时等原因自行加小 case 或删 case；如果确实需要新增规模，先改精度用例的 `TEST_CASES`，再让性能用例同步复用。
- **autotune 先热身**：kernel 带 `@triton.autotune` 时，先调一次 `fn_triton()` 再进 profiler，否则调优的 benchmark kernel 会混进采集结果。同一 config key 在进程内只调优一次，后续 case 自动复用。
- **循环次数与 schedule 匹配**：`profiling_test` 的 CUDA 分支固定 13 次、NPU 分支固定 35 次，不要改这两处；也不要在性能用例里自己写计时/`torch.profiler`。
- **NPU 产出**：`torch_npu profiler` 写到 `./result_dir/<caseid>_<时间戳>/kernel_details.csv`，要求 cwd 可写；`caseid` 取自 `PYTEST_CURRENT_TEST`，所以必须用 pytest 运行，`python xxx.py` 不会采集。
- **CUDA 产出**：`torch.profiler` 打印 `self_cuda_time_total` 时间表，同时在 `./result_dir` 生成 trace，不产生 `kernel_details.csv`。
- **只支持 npu/cuda**：`profiling_test` 只判断 `'npu'` 与 `'cuda'`，其他设备类型只打印警告不采集。设备探测顺序固定为 `torch.npu.is_available()` → `torch.cuda.is_available()` → `"cpu"`。遇到 PPU 等独立后端，先确认其是否走 `torch.cuda`，否则需要改 `test_common`。
- **显存要算账**：写用例前按 `元素数 × dtype 字节数` 估算，原始大 shape 常达 15–20 GiB；同时注意 launcher 内部每次调用新分配的张量（如中间结果）也计入采集时间与峰值显存。
- **不改算子**：不复制 kernel 实现、不改 launcher、不动精度用例；性能用例只采集，不断言耗时。

## 4. 验证

1. `py -m py_compile <脚本>` 语法检查。
2. `grep -c "def test_.*performance" <脚本>` 确认每个文件恰好一个性能用例。
3. 核对 `PERF_CASES` 与精度用例 `TEST_CASES` 逐项相同（数量、每项数值、顺序都对得上）。
3. 目标机器上 `pytest <脚本> -k performance -s`；本机无 triton 时只能做到前两步，必须向用户说明未实跑。
