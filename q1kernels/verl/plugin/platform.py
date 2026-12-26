# Copyright (c) 2026 BAAI. All rights reserved.
"""
Ascend NPU platform backend (q1kernels: trimmed port of ``verl.plugin.platform``).

移植说明：上游是带插件注册表的多后端包（CUDA / ROCm / NPU，注册时还会导入 Ray、rollout、p2p 等）。
这里只保留 ``verl.utils.distributed.device`` 与 ``verl.workers.kernel.linear_cross_entropy`` 实际调用的
NPU 后端成员，``get_platform()`` 固定返回 NPU 后端（本仓只面向 NPU）；被删除的 device_count / set_device /
synchronize / empty_cache / is_platform_available / Ray / rollout / p2p / profiler / cudart / CUDA / ROCm
分支，在本仓的测试与 kernel 执行路径上均不会被调用。保留的成员函数体逐行取自上游。
"""

import subprocess
import os
import logging
from contextlib import contextmanager
from types import ModuleType
from typing import Optional
import torch

logger = logging.getLogger(__name__)


def _ensure_torch_npu() -> bool:
    """Try to import torch_npu so that torch.npu becomes available.

    Returns True if torch.npu is usable after the attempt.
    """
    if hasattr(torch, "npu"):
        return True
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu")
    except Exception as e:
        logger.debug("The current machine has no torch.npu, because: %s", e)
    return False


class PlatformNPU:
    """Ascend NPU platform."""

    @property
    def device_name(self) -> str:
        return "npu"

    @property
    def vendor_name(self) -> str:
        return "huawei"

    @property
    def device_module(self) -> ModuleType:
        return torch.npu

    def is_available(self) -> bool:
        return torch.npu.is_available()

    def current_device(self) -> int:
        return torch.npu.current_device()

    def manual_seed(self, seed: int) -> None:
        torch.npu.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.npu.manual_seed_all(seed)

    def set_allocator_settings(self, settings: str) -> None:
        try:
            torch.npu.memory._set_allocator_settings(settings)
        except Exception:
            logger.warning(
                "Current version of torch-npu does not support `_set_allocator_settings`, "
                "please upgrade torch-npu to 2.9.0 or later"
            )

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        if hasattr(torch.npu, "get_device_capability"):
            result = torch.npu.get_device_capability(device_index)
            # torch.npu.get_device_capability may return None instead of a tuple
            if result is None:
                return (None, None)
            return result
        return (None, None)

    def communication_backend_name(self) -> str:
        return "flagcx" if os.getenv("USE_FLAGCX", "0").lower() in ["1", "true"] else "hccl"

    def visible_devices_envvar(self) -> str:
        return "ASCEND_RT_VISIBLE_DEVICES"

    def ray_resource_name(self) -> str:
        return "NPU"

    def is_ipc_supported(self) -> bool:
        import subprocess

        from q1kernels.verl.utils.distributed.device import AscendHardwareVersion, check_ipc_version_support, get_npu_versions

        try:
            hardware_version, software_version, cann_version = get_npu_versions()
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to execute npu-smi command: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Error checking IPC support: {e}") from e

        if hardware_version == AscendHardwareVersion.A5:
            return True
        return check_ipc_version_support(software_version, cann_version)

    @contextmanager
    def nvtx_range(self, msg: str):
        # NPU does not have an NVTX equivalent, but we log for debugging
        logger.debug("NVTX range (no-op on NPU): %s", msg)
        yield


_current_platform = None


def get_platform() -> PlatformNPU:
    """Return the (cached) Ascend NPU platform backend."""
    global _current_platform
    if _current_platform is None:
        _current_platform = PlatformNPU()
    return _current_platform
