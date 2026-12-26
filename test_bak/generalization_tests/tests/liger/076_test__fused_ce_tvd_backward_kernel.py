# SPDX-License-Identifier: Apache-2.0
"""_fused_ce_tvd_backward_kernel 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_ce_tvd.py#L152
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_ce_tvd.py#L152 (commit b8acbbe)
Semantics: One program per token row: rebuilds p=softmax(student), q=softmax(teacher) from the saved log-sum-exps and sigma, then writes grad_student = (p - onehot(target)) * grad_ce + grad_tvd * 0.5 * p * (sign(p-q) - sigma) with the target term given by 1-p_target = -expm1(-ce). Rows with target==ignore_index write zeros. grad_student has the student dtype and (BT,V) shape; grad_ce/grad_tvd/ce/lse/sigma are fp32 (BT,).
Generalization: 3 variants: V=300 tail block fp32 with one ignored row; V=128 power-of-2 fp16; V=77 tiny bf16 with custom ignore_index=-1 and two ignored rows.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Saved intermediates (ce, student_lse, teacher_lse, sigma) are provided directly, recomputed in pure torch fp32 with the same target_nll softplus form instead of running the autograd Function. Tolerance fp32 1e-4/1e-4; fp16 1e-2/1e-3 and bf16 3e-2/5e-3 because the gradient is stored in the input dtype.
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
import contextlib

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else ("cuda" if torch.cuda.is_available() else None)

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_ce_tvd.py#L28-L42 -----
# Vocabularies are streamed in tiles, so this bounds the tile rather than the
# row. Matching ops/tvd.py keeps register pressure comparable.
MAX_FUSED_SIZE = 65536 // 4


def get_num_warps(BLOCK_SIZE: int) -> int:
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8

    return num_warps


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/utils.py#L167-L173 -----
@triton.jit
def expm1(x):
    u = tl.exp(x)
    um1 = u - 1.0
    big = u == float("inf")  # past exp overflow the formula below is inf * 0
    safe_u = tl.where((u == 1.0) | big, 2.0, u)
    return tl.where(big, u, tl.where(u == 1.0, x, tl.where(um1 == -1.0, -1.0, um1 * (x / tl.log(safe_u)))))


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_ce_tvd.py#L151-L217 -----
@triton.jit
def _fused_ce_tvd_backward_kernel(
    student_ptr,
    student_stride,
    teacher_ptr,
    teacher_stride,
    target_ptr,
    ce_ptr,
    grad_ce_ptr,
    grad_tvd_ptr,
    student_lse_ptr,
    teacher_lse_ptr,
    sigma_ptr,
    grad_student_ptr,
    grad_student_stride,
    n_cols,
    ignore_index: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Rebuild both distributions and emit the student-logit gradient.

    With ``p = softmax(student)`` and ``s_v = sign(p_v - q_v)``::

        d(ce)/d(student_v)  = p_v - 1[v == target]
        d(tvd)/d(student_v) = 0.5 * p_v * (s_v - sum_u p_u * s_u)

    The second line is the softmax Jacobian applied to ``0.5 * s``; the summed
    term is the ``sigma`` scalar the forward pass already reduced.
    """
    pid = tl.program_id(0).to(tl.int64)
    student_ptr += pid * student_stride
    teacher_ptr += pid * teacher_stride
    grad_student_ptr += pid * grad_student_stride

    base_offsets = tl.arange(0, BLOCK_SIZE)

    target = tl.load(target_ptr + pid)
    if target == ignore_index:
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + base_offsets
            tl.store(grad_student_ptr + offsets, 0.0, mask=offsets < n_cols)
        return

    grad_ce = tl.load(grad_ce_ptr + pid).to(tl.float32)
    grad_tvd = tl.load(grad_tvd_ptr + pid).to(tl.float32)
    student_lse = tl.load(student_lse_ptr + pid)
    teacher_lse = tl.load(teacher_lse_ptr + pid)
    sigma = tl.load(sigma_ptr + pid)
    # 1 - p_target from the CE, since p - 1 cancels to 0 once p_target rounds to 1
    one_minus_p_target = -expm1(-tl.load(ce_ptr + pid))

    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + base_offsets
        mask = offsets < n_cols

        student = tl.load(student_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        teacher = tl.load(teacher_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)

        p = tl.exp(student - student_lse)
        q = tl.exp(teacher - teacher_lse)

        diff = p - q
        sign = tl.where(diff > 0, 1.0, tl.where(diff < 0, -1.0, 0.0))

        grad = tl.where(offsets == target, -one_minus_p_target, p) * grad_ce + grad_tvd * 0.5 * p * (sign - sigma)

        tl.store(grad_student_ptr + offsets, grad, mask=mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _device_context(device):
    # Minimal stand-in for liger's device_context: eager launches only.
    backend = getattr(torch, torch.device(device).type, None)
    if backend is not None and hasattr(backend, "device"):
        return backend.device(device)
    return contextlib.nullcontext()


def _sync():
    getattr(torch, DEVICE).synchronize()


def _launch_backward(grad_ce, grad_tvd, student, teacher, target, ce, student_lse, teacher_lse, sigma, ignore_index):
    """Upstream fused_ce_tvd_backward launch logic (grid, BLOCK_SIZE, num_warps, strides)."""
    BT, V = student.shape
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = get_num_warps(BLOCK_SIZE)
    grad_student = torch.empty_like(student)
    with _device_context(student.device):
        _fused_ce_tvd_backward_kernel[(BT,)](
            student,
            student.stride(0),
            teacher,
            teacher.stride(0),
            target,
            ce,
            grad_ce,
            grad_tvd,
            student_lse,
            teacher_lse,
            sigma,
            grad_student,
            grad_student.stride(0),
            V,
            ignore_index=ignore_index,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
    return grad_student


def _saved_state(student, teacher, target):
    """Intermediates the upstream forward pass saves for backward (ce, lse, lse, sigma)."""
    BT, V = student.shape
    s = student.float()
    m = s.amax(dim=-1)
    rows = torch.arange(BT, device=s.device)
    x_t = s[rows, target.clamp(0, V - 1)]
    sum_others = torch.exp(s - m[:, None]).sum(-1) - torch.exp(x_t - m)
    r = torch.log(sum_others) + m - x_t
    ce = r.clamp_min(0.0) + torch.log1p(torch.exp(-r.abs()))
    p = torch.softmax(s, dim=-1)
    q = torch.softmax(teacher.float(), dim=-1)
    sigma = (p * torch.sign(p - q)).sum(-1)
    return ce, torch.logsumexp(s, dim=-1), torch.logsumexp(teacher.float(), dim=-1), sigma


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden(student, teacher, target, sigma, grad_ce, grad_tvd, ignore_index):
    """d(ce)/ds = p - onehot(target); d(tvd)/ds = 0.5 * p * (sign(p-q) - sigma)."""
    V = student.shape[1]
    p = torch.softmax(student.float(), dim=-1)
    q = torch.softmax(teacher.float(), dim=-1)
    sign = torch.sign(p - q)
    onehot = (torch.arange(V, device=p.device)[None, :] == target.clamp(0, V - 1)[:, None]).to(p.dtype)
    grad = (p - onehot) * grad_ce[:, None] + grad_tvd[:, None] * 0.5 * p * (sign - sigma[:, None])
    grad = torch.where((target == ignore_index)[:, None], torch.zeros((), device=grad.device), grad)
    return grad.to(student.dtype)


# ===== 泛化性测试 =====
_TOL = {"float32": (1e-4, 1e-4), "float16": (1e-2, 1e-3), "bfloat16": (3e-2, 5e-3)}


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((4, 300, "float32", -100, 1), id="fp32_tail_one_ignored"),
        pytest.param((3, 128, "float16", -100, 0), id="fp16_pow2"),
        pytest.param((5, 77, "bfloat16", -1, 2), id="bf16_tiny_custom_ignore_index"),
    ],
)
def test_fused_ce_tvd_backward_kernel(case):
    BT, V, dtype, ignore_index, n_ignored = case
    dev = torch.device(DEVICE)
    dt = getattr(torch, dtype)
    torch.manual_seed(1076)
    student = torch.randn(BT, V, device=dev).to(dt)
    teacher = torch.randn(BT, V, device=dev).to(dt)
    target = torch.randint(0, V, (BT,), device=dev, dtype=torch.long)
    target[:n_ignored] = ignore_index
    grad_ce = torch.randn(BT, device=dev)
    grad_tvd = torch.randn(BT, device=dev)
    ce, student_lse, teacher_lse, sigma = _saved_state(student, teacher, target)
    ref = _golden(student, teacher, target, sigma, grad_ce, grad_tvd, ignore_index)
    act = _launch_backward(
        grad_ce, grad_tvd, student, teacher, target, ce, student_lse, teacher_lse, sigma, ignore_index
    )
    _sync()
    assert act.shape == student.shape and act.dtype == dt
    assert torch.isfinite(act).all()
    rtol, atol = _TOL[dtype]
    torch.testing.assert_close(act, ref, rtol=rtol, atol=atol)
