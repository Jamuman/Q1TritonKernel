"""从上游仓库移植进来的 kernel 源码（供 test_npu/ 下的测试直接 import）。

目录结构与上游包路径一致，例如 q1kernels/vllm_ascend/ops/triton/step5/summary_update.py
对应上游 vllm-ascend 的 vllm_ascend/ops/triton/step5/summary_update.py。
q1kernels/_support/ 下是对上游公共工具（vllm.triton_utils 等）的本地精简实现。
"""
