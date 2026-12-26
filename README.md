# Q1TritonKernel

2027 Q1 高优 Triton 算子测试仓，目录结构、测试文件格式与性能采集配置对齐 `Q4TritonKernel`。

每个 kernel 一个测试文件，放在 `customer_shape_autotune/` 下（文件名 `test_<kernel>.py`）。每个文件同时包含：

- `@pytest.mark.functiontest` 精度/功能用例（优先使用表格链接上游算子仓已有测试用例）
- `@pytest.mark.perftest` 性能用例（复用 `test_common.profiling_test`，NPU/CUDA 通用）

## 目录结构

```
Q1TritonKernel/
├── customer_shape_autotune/      # 每个 kernel 一个测试文件（test_<kernel>.py），批量执行与性能采集入口
├── test_common.py                # profiling_test / 精度比较等公共工具
├── run_all_test.sh               # 批量逐个执行 customer_shape_autotune/test_*.py 并汇总
├── parse_perf_npu.py             # NPU 性能汇总：result_dir/**/kernel_details.csv -> npu_performance_summary.csv
├── parse_perf_gpu.py             # GPU 性能汇总
├── kernels.txt                   # 表格 41 个 kernel 名单（parse_perf_gpu.py 的 --kernels 输入）
├── pytest.ini / conftest.py      # pytest 配置（markers / testpaths）与仓库根 sys.path
├── .trae/skills/                 # triton-perf-case（追加性能用例）等技能说明
├── test_npu/upstream/            # 移植的上游链接测试（多 kernel 的上游原文件与参考）
├── q1kernels/                    # 从上游移植的 kernel 源码（import 改写为 q1kernels.*，无上游包依赖）
├── test_bak/                     # 历史归档（泛化测试原件、CUDA 专用上游测试）
├── tools/                        # 测试整理/移植脚本与规范（port_upstream.py、Q4_FORMAT.md 等）
└── 2027Q1高优算子.xlsx            # 算子清单与链接
```

## 运行方式

### NPU

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 实际路径以目标机为准
source /usr/local/Ascend/nnal/atb/set_env.sh
export TRITON_BENCH_METHOD="npu"
export ASCEND_RT_VISIBLE_DEVICES=0

# 批量执行 customer_shape_autotune 下全部测试文件（每个文件单独日志，输出 log/）
bash run_all_test.sh

# 生成 NPU 性能汇总表 ROUND=0 npu_performance_summary.csv
pytest -sv parse_perf_npu.py

# 只跑某个 kernel
pytest customer_shape_autotune/test__score_paged_pool.py -sv -k performance
```

### GPU

```bash
bash run_all_test.sh
python parse_perf_gpu.py --kernels kernels.txt --logs-dir log
```

## 测试约定

- 单文件自包含：每个 `test_<kernel>.py` 只测一个 kernel；`test_npu/upstream/` 中多 kernel 的上游文件不直接作为批量入口。
- 精度用例优先来自 `2027Q1高优算子.xlsx` 中链接的上游算子仓测试（已移植到 `test_npu/upstream/`，依赖源码在 `q1kernels/`）；没有可直接拆分单 kernel 的上游用例时，使用 `test_bak/generalization_tests/` 中同 kernel 的泛化用例。
- 性能用例定义在精度用例之后，复用同一组用例，通过 `test_common.profiling_test` 采集；详细规范见 `.trae/skills/triton-perf-case/SKILL.md` 与 `tools/Q4_FORMAT.md`。
- 依赖门禁：`wsl python3 tools/check_port_deps.py` 检查 `test_npu/upstream` 与 `q1kernels/` 不引入上游包（vllm / vllm-ascend / fla / verl / mojo_opset 等）。
