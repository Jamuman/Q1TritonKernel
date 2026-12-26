"""vllm.triton_utils 的本地精简实现：统一导出 triton / tl / HAS_TRITON。

NPU 环境由 triton-ascend 提供 triton 包；HAS_TRITON 为 False 时导出占位对象，
保证模块可被 import（对应 kernel 在调用时才报错）。
"""
from typing import Any

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - 仅在未安装 triton 的环境触发
    HAS_TRITON = False

    class _Placeholder:
        def __getattr__(self, name: str) -> Any:
            raise RuntimeError(
                f"triton is required for `{name}` but is not installed. "
                "Install triton (or triton-ascend) to run these kernels."
            )

    triton = _Placeholder()
    tl = _Placeholder()

LOG2E = 1.4426950408889634
LOGE2 = 0.6931471805599453
