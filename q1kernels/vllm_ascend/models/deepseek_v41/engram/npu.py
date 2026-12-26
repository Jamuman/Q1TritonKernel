# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""q1kernels 移植包：vllm_ascend.models.deepseek_v41.engram.npu（人工裁剪）。

上游简介：NPU-side Engram storage, routing and lookup.

移植说明：只保留 HY4 Engram 查表测试用到的宿主内存映射缓冲区 ``HostUvaBuffer`` /
``SharedUvaBuffer`` 及其依赖，构造、注册、释放逻辑与上游一致；量化与反量化的 kernel 封装
（``quantize_engram_rows`` 等）未移植。上游用 ``DeviceOperator.host_register_flags()`` 取注册标志，
该接口对所有 Ascend 型号都返回 ``ACL_HOST_REG_MAPPED``，这里以内联常量替代，不再依赖 ``device_op``。
"""

import ctypes
import logging
import mmap
from functools import cache
from multiprocessing import shared_memory
from time import monotonic
from typing import cast
from unittest.mock import patch

import torch
import torch.distributed as dist
from q1kernels._support.logger import logger

# A 384M row table overflows the 32 bit offset arithmetic a single Triton tile
# can express, so the device address of every group of rows is published
# separately.
CHUNK_ROWS = 1 << 22
# Same value as ``DeviceOperator.host_register_flags()`` in upstream
# vllm_ascend.device.device_op: ACL_HOST_REG_MAPPED for every Ascend family.
ACL_HOST_REG_MAPPED = 0x2


def _madvise_hugepage(shm: shared_memory.SharedMemory, size: int) -> None:
    """Ask the kernel to back a shared Engram mapping with shmem THPs."""
    try:
        cast(mmap.mmap, shm.buf.obj).madvise(mmap.MADV_HUGEPAGE, 0, size)
    except (AttributeError, OSError) as exc:
        logger.warning("madvise(MADV_HUGEPAGE) failed for shared Engram: %s", exc)


@cache
def _host_library() -> ctypes.CDLL:
    """The CANN runtime entry points that publish host memory to the device."""

    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32]
    lib.aclrtMallocHost.restype = ctypes.c_int
    lib.aclrtFreeHost.argtypes = [ctypes.c_void_p]
    lib.aclrtFreeHost.restype = ctypes.c_int
    lib.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.aclrtHostRegisterV2.restype = ctypes.c_int
    lib.aclrtHostGetDevicePointer.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
    lib.aclrtHostGetDevicePointer.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int
    return lib


class HostUvaBufferCleanupError(RuntimeError):
    """Keep a partially constructed host buffer available for cleanup retry."""

    def __init__(self, host_buffer, initialization_error, cleanup_error):
        super().__init__(
            f"Host buffer initialization failed: {initialization_error}; "
            f"cleanup failed: {cleanup_error}. Retry host_buffer.close()."
        )
        self.host_buffer = host_buffer


class HostUvaBuffer:
    """Host memory the device gathers from directly."""

    def __init__(self, shape, dtype, device, buffer_name, module):
        self.lib = _host_library()
        self._registered = False
        self.ptrs = None
        self.tensor = None
        self.buffer = None
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        # Align the payload to avoid incorrect device reads observed on A3/CANN 9.2;
        # retain the original allocation for free.
        alignment = 64 * 1024
        self._allocation_pointer = ctypes.c_void_p()
        rc = self.lib.aclrtMallocHost(ctypes.byref(self._allocation_pointer), size + alignment - 1, 0)
        if rc:
            raise RuntimeError(f"aclrtMallocHost failed: rc={rc} size={size}")
        allocation_address = self._allocation_pointer.value
        if allocation_address is None:
            raise RuntimeError("aclrtMallocHost returned a NULL pointer")
        self.pointer = ctypes.c_void_p((allocation_address + alignment - 1) // alignment * alignment)
        try:
            self.buffer = (ctypes.c_char * size).from_address(self.pointer.value)
            self.tensor = torch.frombuffer(self.buffer, dtype=dtype).reshape(shape)
            rc = self.lib.aclrtHostRegisterV2(self.pointer, size, ACL_HOST_REG_MAPPED)
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={size}")
            self._registered = True
            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(self.pointer, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")
            self.ptrs = torch.tensor(
                [address.value + start * self.row_bytes for start in range(0, rows, CHUNK_ROWS)],
                dtype=torch.int64,
                device=device,
            )
            # Own the address table on the owning module: it is a device tensor
            # built while the sleep-mode weights mem-pool is active, and
            # level-2 sleep backs up nothing while restoring only
            # ``named_buffers()``, so an unregistered table comes back empty and
            # the gather kernel then dereferences garbage.  Registering here
            # rather than at the call site keeps every construction covered.
            module.register_buffer(f"{buffer_name}_ptrs", self.ptrs, persistent=False)
        except Exception as initialization_error:
            try:
                self.close()
            except Exception as cleanup_error:
                # Assignment to the caller's owner has not completed. Retain
                # this allocation on the exception rather than lose the only
                # handle capable of retrying unregister/free.
                raise HostUvaBufferCleanupError(self, initialization_error, cleanup_error) from cleanup_error
            raise
            raise

    def close(self):
        """Unregister and release the host range; safe to call more than once.

        The NPU gathers out of this range through the device address the
        registration published, so the mapping must not go away while work that
        reads it is still in flight.
        """
        if self.pointer is None or not self.pointer.value:
            return
        if self.ptrs is not None and self.ptrs.device.type == "npu":
            torch.npu.synchronize()
        if self._registered:
            rc = self.lib.aclrtHostUnregister(self.pointer)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed: rc={rc}")
            self._registered = False
        # A failed free must remain retryable without unregistering twice.
        rc = self.lib.aclrtFreeHost(self._allocation_pointer)
        if rc:
            raise RuntimeError(f"aclrtFreeHost failed: rc={rc}")
        self.tensor = None
        self.buffer = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()


class SharedUvaBuffer:
    """One host range mapped and registered by every rank of a local group.

    The leader creates the SharedMemory segment; every rank registers its own
    mapping with CANN. The leader unlinks it after all ranks have attached.
    """

    def __init__(self, shape, dtype, device, group, buffer_name, module, *, checkpoint_layer_id: int | None = None):
        self.lib = _host_library()
        self.group = group
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        self.shm = None
        self.tensor = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()

        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            try:
                self.shm = shared_memory.SharedMemory(create=True, size=size)
                payload = [self.shm.name]
            except Exception as exc:  # noqa: BLE001 - reported to the group
                if self.shm is not None:
                    self.shm.unlink()
                    self.shm.close()
                    self.shm = None
                payload = [f"ERROR: {type(exc).__name__}: {exc}"]
        try:
            dist.broadcast_object_list(payload, src=leader, group=cpu_group)
            name = payload[0]
            if name is None or name.startswith("ERROR:"):
                raise RuntimeError(f"Engram shared backing creation failed: {name}")
        except BaseException as initialization_error:
            self._rollback_initialization(initialization_error)
            raise

        error = None
        try:
            if self.shm is None:
                # Python 3.12 tracks attachments as owners. Match vLLM's
                # SharedMemory attach path so only the creator unlinks it.
                with patch("multiprocessing.resource_tracker.register", lambda *args, **kwargs: None):
                    self.shm = shared_memory.SharedMemory(name=name)
            assert self.shm.size >= size
            address_of_mapping = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf)))
            _madvise_hugepage(self.shm, size)
            flags = ACL_HOST_REG_MAPPED
            reporting_error = ""
            log_registration = checkpoint_layer_id is not None and logger.isEnabledFor(logging.INFO)
            if log_registration:
                rank = dist.get_global_rank(cpu_group, group.rank_in_group)
                table = buffer_name.removeprefix("_").removesuffix("_uva")
                registration = f"rank={rank} layer={checkpoint_layer_id} table={table} bytes={size} shm={name}"
                logger.info("Shared Engram registration start %s", registration)
                started = monotonic()
            rc = self.lib.aclrtHostRegisterV2(address_of_mapping, size, flags)
            if not rc:
                # Let close() unregister the range even if the end clock or logger raises.
                self.pointer = address_of_mapping
            if log_registration:
                try:
                    elapsed = monotonic() - started
                    logger.info("Shared Engram registration end %s elapsed=%.6fs rc=%d", registration, elapsed, rc)
                except Exception as exc:
                    if not rc:
                        raise
                    reporting_error = f"; completion reporting failed: {type(exc).__name__}: {exc}"
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={size}{reporting_error}")
            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(self.pointer, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")
            self.tensor = torch.frombuffer(self.shm.buf, dtype=dtype, count=rows * row_elements).reshape(shape)
            self.ptrs = torch.tensor(
                [address.value + start * self.row_bytes for start in range(0, rows, CHUNK_ROWS)],
                dtype=torch.int64,
                device=device,
            )
            # Registered here for the same reason as in HostUvaBuffer.__init__:
            # a level-2 wake restores ``named_buffers()`` only.
            module.register_buffer(f"{buffer_name}_ptrs", self.ptrs, persistent=False)
        except Exception as exc:  # noqa: BLE001 - aggregated below
            error = f"{type(exc).__name__}: {exc}"

        try:
            errors: list[str | None] = [None] * group.world_size
            dist.all_gather_object(errors, error, group=cpu_group)
            failures = "; ".join(
                f"rank {dist.get_global_rank(cpu_group, index)}: {failure}"
                for index, failure in enumerate(errors)
                if failure is not None
            )
            # Fence every mapping (or every failure) before the leader unlinks.
            dist.barrier(group=cpu_group)
            if failures:
                raise RuntimeError(f"Engram shared-memory initialization failed: {failures}")
        except BaseException as initialization_error:
            ptrs_name = f"{buffer_name}_ptrs"
            if self.ptrs is not None and getattr(module, ptrs_name, None) is self.ptrs:
                delattr(module, ptrs_name)
            self._rollback_initialization(initialization_error)
            raise
        if group.rank_in_group == 0:
            self._unlink()

    def _rollback_initialization(self, initialization_error: BaseException) -> None:
        # Unlink before close() clears the leader's handle. When a collective
        # fails, there is no working group to coordinate further cleanup.
        if self.group.rank_in_group == 0:
            self._unlink()
        try:
            self.close()
        except Exception as cleanup_error:
            # Construction never returned the owner. Preserve it for retry.
            raise HostUvaBufferCleanupError(self, initialization_error, cleanup_error) from cleanup_error

    def _unlink(self) -> None:
        try:
            shm = self.shm
            if shm is not None:
                shm.unlink()
        except OSError as exc:
            logger.warning("Engram shared backing unlink failed: %s", exc)

    def close(self) -> None:
        """Unregister and close the mapping; shared memory is never aclrtFreeHost.

        Safe to call more than once.  A failed unregister raises and keeps the
        pointer, the CPU views and the device address table, so the caller can
        retry: the backing stays owned until CANN has really let go of it, the
        same contract as the private ``HostUvaBuffer``.  The
        mapping is only closed after the unregister succeeded -- or when
        there is nothing registered to begin with, e.g. after a failed
        ``aclrtHostRegisterV2``.
        """
        if self.pointer is not None and self.pointer.value:
            if self.ptrs is not None and self.ptrs.device.type == "npu":
                torch.npu.synchronize()
            rc = self.lib.aclrtHostUnregister(self.pointer)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed for shared Engram: rc={rc}")
        self.pointer = ctypes.c_void_p()
        self.tensor = None
        self.ptrs = None
        if self.shm is not None:
            self.shm.close()
            self.shm = None
