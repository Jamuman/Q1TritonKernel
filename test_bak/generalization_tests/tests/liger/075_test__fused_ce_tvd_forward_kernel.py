# SPDX-License-Identifier: Apache-2.0
"""_fused_ce_tvd_forward_kernel 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_ce_tvd.py#L46
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_ce_tvd.py#L46 (commit b8acbbe)
Semantics: One program per token row: p=softmax(student), q=softmax(teacher); writes per-token CE=-log p[target] (softplus form via target_nll), TVD=0.5*sum|p-q|, student/teacher log-sum-exp and sigma=sum p*sign(p-q) (all fp32, shape (BT,)); rows with target==ignore_index write zeros. Input logits (BT,V) fp32/fp16/bf16, row stride passed explicitly, target int64 (BT,).
Generalization: 3 variants: V=300 tail block fp32 with one ignored row; V=128 power-of-2 fp16 with row-strided student view; V=77 tiny bf16 with custom ignore_index=-1 and two ignored rows.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Launcher copies upstream fused_ce_tvd_forward; device_context replaced by a minimal torch backend device guard. Tolerance fp32 1e-4/1e-4 (outputs are fp32 regardless of input dtype).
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


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/utils.py#L161-L164 -----
@triton.jit
def log1p(x):
    u = 1.0 + x
    return tl.where(u == 1.0, x, tl.log(u) * (x / tl.where(u == 1.0, 1.0, u - 1.0)))


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/utils.py#L185-L194 -----
@triton.jit
def target_nll(x_target, m, sum_exp_others):
    """-log softmax(x)[target] from the row max m and sum_{j != target} exp(x_j - m).

    lse - x_target rounds to 0 once the target dominates the row (margin > ~16.6 in fp32), taking 1 - p_target
    with it. Writing it as softplus(log(sum_exp_others) + m - x_target) keeps both (arXiv 2610.31642), with
    1 - p_target = -expm1(-nll).
    """
    r = tl.log(sum_exp_others) + m - x_target
    return tl.maximum(r, 0.0) + log1p(tl.exp(-tl.abs(r)))


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_ce_tvd.py#L45-L148 -----
@triton.jit
def _fused_ce_tvd_forward_kernel(
    student_ptr,
    student_stride,
    teacher_ptr,
    teacher_stride,
    target_ptr,
    ce_ptr,
    tvd_ptr,
    student_lse_ptr,
    teacher_lse_ptr,
    sigma_ptr,
    n_cols,
    ignore_index: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """One program per token row.

    Writes the per-token CE and TVD alongside the three scalars the backward
    pass needs to rebuild both distributions: the two log-sum-exps and
    ``sigma = sum_v p_v * sign(p_v - q_v)``, the softmax-Jacobian correction.
    """
    pid = tl.program_id(0).to(tl.int64)
    student_ptr += pid * student_stride
    teacher_ptr += pid * teacher_stride

    target = tl.load(target_ptr + pid)
    if target == ignore_index:
        tl.store(ce_ptr + pid, 0.0)
        tl.store(tvd_ptr + pid, 0.0)
        # Sentinel log-sum-exps are never consumed: backward returns early on
        # the same predicate.
        tl.store(student_lse_ptr + pid, 0.0)
        tl.store(teacher_lse_ptr + pid, 0.0)
        tl.store(sigma_ptr + pid, 0.0)
        return

    base_offsets = tl.arange(0, BLOCK_SIZE)

    # Pass 1: online max / sum-exp for both rows at once.
    student_max = -float("inf")
    student_sumexp = 0.0
    # Without the target term, so the CE survives once p_target rounds to 1.
    student_sumexp_others = 0.0
    teacher_max = -float("inf")
    teacher_sumexp = 0.0

    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + base_offsets
        mask = offsets < n_cols

        student = tl.load(student_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        teacher = tl.load(teacher_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)

        student_block_max = tl.max(student, axis=0)
        new_student_max = tl.maximum(student_max, student_block_max)
        student_scale = tl.exp(student_max - new_student_max)
        student_exp = tl.exp(student - new_student_max)
        student_sumexp = student_sumexp * student_scale + tl.sum(student_exp, axis=0)
        student_sumexp_others = student_sumexp_others * student_scale + tl.sum(
            tl.where(offsets != target, student_exp, 0.0), axis=0
        )
        student_max = new_student_max

        teacher_block_max = tl.max(teacher, axis=0)
        new_teacher_max = tl.maximum(teacher_max, teacher_block_max)
        teacher_sumexp = teacher_sumexp * tl.exp(teacher_max - new_teacher_max) + tl.sum(
            tl.exp(teacher - new_teacher_max), axis=0
        )
        teacher_max = new_teacher_max

    student_lse = student_max + tl.log(student_sumexp)
    teacher_lse = teacher_max + tl.log(teacher_sumexp)

    # Pass 2: total variation and the Jacobian correction scalar.
    abs_diff_sum = 0.0
    sigma = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + base_offsets
        mask = offsets < n_cols

        student = tl.load(student_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        teacher = tl.load(teacher_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)

        # Masked lanes carry -inf, so both probabilities vanish and contribute
        # nothing to either accumulator.
        p = tl.exp(student - student_lse)
        q = tl.exp(teacher - teacher_lse)

        diff = p - q
        # sign() with a zero subgradient at ties, matching torch.abs backward so
        # the eager reference and this kernel agree exactly.
        sign = tl.where(diff > 0, 1.0, tl.where(diff < 0, -1.0, 0.0))

        abs_diff_sum += tl.sum(tl.abs(diff), axis=0)
        sigma += tl.sum(p * sign, axis=0)

    student_at_target = tl.load(student_ptr + target).to(tl.float32)

    tl.store(ce_ptr + pid, target_nll(student_at_target, student_max, student_sumexp_others))
    tl.store(tvd_ptr + pid, 0.5 * abs_diff_sum)
    tl.store(student_lse_ptr + pid, student_lse)
    tl.store(teacher_lse_ptr + pid, teacher_lse)
    tl.store(sigma_ptr + pid, sigma)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _device_context(device):
    # Minimal stand-in for liger's device_context: eager launches only.
    backend = getattr(torch, torch.device(device).type, None)
    if backend is not None and hasattr(backend, "device"):
        return backend.device(device)
    return contextlib.nullcontext()


def _sync():
    getattr(torch, DEVICE).synchronize()


def _launch_forward(student_logits, teacher_logits, target, ignore_index):
    """Upstream fused_ce_tvd_forward launch logic (grid, BLOCK_SIZE, num_warps, outputs)."""
    BT, V = student_logits.shape
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = get_num_warps(BLOCK_SIZE)
    f32 = {"device": student_logits.device, "dtype": torch.float32}
    ce = torch.empty(BT, **f32)
    tvd = torch.empty(BT, **f32)
    student_lse = torch.empty(BT, **f32)
    teacher_lse = torch.empty(BT, **f32)
    sigma = torch.empty(BT, **f32)
    with _device_context(student_logits.device):
        _fused_ce_tvd_forward_kernel[(BT,)](
            student_logits,
            student_logits.stride(0),
            teacher_logits,
            teacher_logits.stride(0),
            target,
            ce,
            tvd,
            student_lse,
            teacher_lse,
            sigma,
            V,
            ignore_index=ignore_index,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
    return ce, tvd, student_lse, teacher_lse, sigma


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden(student, teacher, target, ignore_index):
    """Pure-torch contract: per-token CE (target_nll form), TVD, both LSEs and sigma."""
    BT, V = student.shape
    s = student.float()
    t = teacher.float()
    p = torch.softmax(s, dim=-1)
    q = torch.softmax(t, dim=-1)
    rows = torch.arange(BT, device=s.device)
    x_t = s[rows, target.clamp(0, V - 1)]
    m = s.amax(dim=-1)
    sum_others = torch.exp(s - m[:, None]).sum(-1) - torch.exp(x_t - m)
    r = torch.log(sum_others) + m - x_t
    ce = r.clamp_min(0.0) + torch.log1p(torch.exp(-r.abs()))
    diff = p - q
    sigma = (p * torch.sign(diff)).sum(-1)
    keep = (target != ignore_index).to(torch.float32)
    tvd = 0.5 * diff.abs().sum(-1)
    vals = (ce, tvd, torch.logsumexp(s, dim=-1), torch.logsumexp(t, dim=-1), sigma)
    return tuple(keep * v for v in vals)


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((4, 300, "float32", -100, 1, False), id="fp32_tail_one_ignored"),
        pytest.param((3, 128, "float16", -100, 0, True), id="fp16_pow2_strided_rows"),
        pytest.param((5, 77, "bfloat16", -1, 2, False), id="bf16_tiny_custom_ignore_index"),
    ],
)
def test_fused_ce_tvd_forward_kernel(case):
    BT, V, dtype, ignore_index, n_ignored, strided = case
    dev = torch.device(DEVICE)
    dt = getattr(torch, dtype)
    torch.manual_seed(1075)
    student = torch.randn(2 * BT if strided else BT, V, device=dev).to(dt)
    teacher = torch.randn(BT, V, device=dev).to(dt)
    if strided:
        student = student[::2]
    target = torch.randint(0, V, (BT,), device=dev, dtype=torch.long)
    target[:n_ignored] = ignore_index
    ref = _golden(student, teacher, target, ignore_index)
    out = _launch_forward(student, teacher, target, ignore_index)
    _sync()
    names = ("ce", "tvd", "student_lse", "teacher_lse", "sigma")
    for name, act, exp in zip(names, out, ref):
        assert act.shape == (BT,) and act.dtype == torch.float32, name
        assert torch.isfinite(act).all(), name
        torch.testing.assert_close(act, exp, rtol=1e-4, atol=1e-4, msg=lambda m, name=name: f"{name}: {m}")
