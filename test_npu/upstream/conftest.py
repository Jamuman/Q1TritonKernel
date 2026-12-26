"""test_npu/upstream 的收集配置与上游 mojo 测试所需夹具。

- 辅助文件（*_test_utils.py）不是测试模块，不收集；
- 提供 accuracy_backend 夹具（本地版：固定 implementation="triton"），
  以及上游 mojo_opset 测试依赖的确定性算法夹具。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

collect_ignore_glob = ["*_test_utils.py"]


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
