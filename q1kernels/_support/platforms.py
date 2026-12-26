"""vllm.platforms 的本地精简实现：只提供 current_platform.device_type。

探测口径与 vllm 侧一致：torch_npu 可导入且 torch.npu.is_available() 为真时视为 "npu"，
否则为 "cpu"。上游测试用它做 `current_platform.device_type != "npu"` 的跳过判断。
"""
import torch


def _detect_device_type() -> str:
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return "npu"
    except ImportError:
        pass
    return "cpu"


class _CurrentPlatform:
    """占位对象：仅带测试用到的 device_type 属性。"""

    device_type = _detect_device_type()


current_platform = _CurrentPlatform()
