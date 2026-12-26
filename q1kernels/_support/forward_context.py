"""vllm.forward_context 的本地精简实现。

只保留移植 kernel 用到的 get_forward_context / is_forward_context_available：本仓不运行 vLLM 引擎，
默认不设置 forward context（is_forward_context_available() 返回 False），kernel 走与上游
“未设置 forward context”时相同的路径。需要该上下文的测试可用 override_forward_context 临时设置。
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from q1kernels._support.config import CUDAGraphMode


@dataclass
class ForwardContext:
    """上游 vllm.forward_context.ForwardContext 的字段子集（移植 kernel 只读这两项）。"""

    # determine the cudagraph style at runtime to be FULL, PIECEWISE, or NONE.
    # by default NONE, no cudagraph is used.
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE
    additional_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        assert self.cudagraph_runtime_mode.is_valid_runtime_mode(), (
            f"Invalid cudagraph runtime mode: {self.cudagraph_runtime_mode}"
        )


_forward_context: ForwardContext | None = None


def get_forward_context() -> ForwardContext:
    """Get the current forward context."""
    assert _forward_context is not None, (
        "Forward context is not set. "
        "Please use `override_forward_context` to set the forward context."
    )
    return _forward_context


def is_forward_context_available() -> bool:
    return _forward_context is not None


@contextmanager
def override_forward_context(forward_context: ForwardContext | None):
    """Temporarily set the forward context, restoring the previous one on exit."""
    global _forward_context
    prev_context = _forward_context
    _forward_context = forward_context
    try:
        yield
    finally:
        _forward_context = prev_context
