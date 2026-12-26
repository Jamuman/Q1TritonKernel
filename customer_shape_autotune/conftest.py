"""customer_shape_autotune 的公共收集/夹具配置（单文件自包含测试之外的最小共享）。

- 辅助模块（_*.py、*_test_utils.py）不收集为测试；
- 仓库根目录加入 sys.path，便于 import test_common 与 q1kernels；
- 提供上游 mojo_opset 测试使用的 accuracy_backend 夹具（本地版：固定 implementation="triton"）。
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

collect_ignore_glob = ["_*.py", "*_test_utils.py"]


def pytest_configure(config):
    config.addinivalue_line("markers", "functiontest: 精度/功能测试用例")
    config.addinivalue_line("markers", "perftest: 性能测试用例")


@pytest.fixture(autouse=True)
def _deterministic_algorithms():
    import torch

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture(scope="session")
def accuracy_backend():
    """返回 (implementation, target, device_type)，对齐 mojo_opset 上游 accuracy_backend 夹具。

    本仓只跑 triton 实现（torch 参考由用例显式传 implementation="torch"）。
    """
    import torch

    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        device = "npu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("accuracy tests require an accelerator target")
    try:
        from q1kernels.mojo_opset.utils.target import detect_target

        target = detect_target().key
    except Exception:
        target = "npu.a2" if device == "npu" else "cuda"
    return "triton", target, device
