"""vllm.utils.torch_utils 中被移植 kernel 用到的工具函数的本地精简实现。"""
from collections.abc import Callable
from typing import Any

import torch
from torch.library import Library, infer_schema

# 与上游一致，注册到 "vllm" 命名空间，测试可通过 torch.ops.vllm.<op_name> 调用。
vllm_lib = Library("vllm", "FRAGMENT")


def direct_register_custom_op(
    op_name: str,
    op_func: Callable,
    mutates_args: list[str] | None = None,
    fake_impl: Callable | None = None,
    target_lib: Library | None = None,
    dispatch_key: str | None = None,
    tags: tuple[torch.Tag, ...] = (),
) -> None:
    """直接注册 custom op（同上游实现）；默认 dispatch key 为 NPU 的 PrivateUse1。"""
    if mutates_args is None:
        mutates_args = []
    if dispatch_key is None:
        dispatch_key = "PrivateUse1"

    schema_str = infer_schema(op_func, mutates_args=mutates_args)
    my_lib = target_lib or vllm_lib
    my_lib.define(op_name + schema_str, tags=tags)
    my_lib.impl(op_name, op_func, dispatch_key=dispatch_key)
    if fake_impl is not None:
        my_lib._register_fake(op_name, fake_impl)


def async_tensor_h2d(
    data: Any,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """同上游 vllm.utils.torch_utils.async_tensor_h2d：host 数据拷到 device。

    差异：不做 pinned memory 暂存（不依赖 vllm.envs），语义仍是得到指定 dtype 的 device 张量；
    给出 out 时改为写入 out。
    """
    if isinstance(data, torch.Tensor):
        t = data if dtype is None or data.dtype == dtype else data.to(dtype)
    else:
        t = torch.tensor(data, dtype=dtype, device="cpu")
    if out is not None:
        return out.copy_(t, non_blocking=True)
    return t.to(device, non_blocking=True)
