# SPDX-License-Identifier: Apache-2.0
"""_swiglu_kernel_forward 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/mlp.py#L81
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/mlp.py#L81 (commit b8acbbe)
Semantics: input [B,S,dim], gate/up weights [hidden_dim,dim]; each program computes G = (input @ Wg^T) * gate_multiplier and U = input @ Wu^T with fp32 accumulation and writes G, U (pre-activation, rounded to input dtype) and A = silu(G) * U into one merged [B,S,3*hidden_dim] buffer. L2-swizzled grid over (ceil(S/BLOCK_M)*ceil(hidden_dim/BLOCK_N), B); TMA tensor descriptors with zero padding handle tails.
Generalization: 3 variants: fp16 base shape; bf16 with tails in S (40 vs BLOCK_M=64), dim (72 vs BLOCK_K=64) and hidden_dim (200 vs BLOCK_N=128); fp16 with gate_multiplier=0.5 (non-default constexpr branch) and two M-blocks.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Upstream 32-config autotune reduced to 2 configs (BLOCK_M=64, BLOCK_K=64, GROUP_SIZE_M in 1,8; key unchanged, math unchanged). Requires triton.tools.tensor_descriptor (TMA): skipped when unavailable; the path is CUDA-centric and may not compile on other backends. fp32 not covered (tl.dot fp32 path runs as TF32 on CUDA). Tolerance fp16 1e-2, bf16 5e-3 (outputs are rounded to the input dtype).
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl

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
# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/mlp.py#L25-L29 -----
# Optional: not all Triton builds ship triton.tools.tensor_descriptor.
try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ModuleNotFoundError:
    TensorDescriptor = None


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/mlp.py#L32-L43 -----
@triton.jit
def _l2_swizzle(pid, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    base_pid_m = group_id * GROUP_SIZE_M
    effective_group_size_m = tl.minimum(num_pid_m - base_pid_m, GROUP_SIZE_M)
    pid_in_group = pid % num_pid_in_group
    pid_m = pid_in_group % effective_group_size_m + base_pid_m
    pid_n = pid_in_group // effective_group_size_m
    return pid_m, pid_n


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/mlp.py#L49-L59 -----
def _host_descriptor_pre_hook_fwd(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    BLOCK_K = nargs["BLOCK_K"]

    nargs["desc_input"].block_shape = [1, BLOCK_M, BLOCK_K]
    nargs["desc_Wg"].block_shape = [BLOCK_N, BLOCK_K]
    nargs["desc_Wu"].block_shape = [BLOCK_N, BLOCK_K]
    nargs["desc_A"].block_shape = [1, BLOCK_M, BLOCK_N]
    nargs["desc_G"].block_shape = [1, BLOCK_M, BLOCK_N]
    nargs["desc_U"].block_shape = [1, BLOCK_M, BLOCK_N]


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/mlp.py#L79-L136 -----
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": BM, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": GS},
            num_warps=4,
            num_stages=2,
            pre_hook=_host_descriptor_pre_hook_fwd,
        )
        for BM in [64]
        for GS in [1, 8]  # GROUP_SIZE_M = 1 equal to no L2 swizzle.
    ],
    key=["dim", "hidden_dim", "bucket_M"],
)
# grid = [ceil(S/Block_M) * ceil(hidden_dim/Block_N), B]
@triton.jit
def _swiglu_kernel_forward(
    # ======= TensorDescriptor =======
    desc_input,
    desc_Wg,
    desc_Wu,
    desc_A,
    desc_G,
    desc_U,
    # ============ shape ============
    S,
    dim,
    hidden_dim,
    bucket_M,
    # =========== meta data ===========
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    gate_multiplier: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    # L2 swizzle
    pid_m, pid_n = _l2_swizzle(pid, S, hidden_dim, BLOCK_M, BLOCK_N, GROUP_SIZE_M)

    # Compute the starting positions for input, gate and up
    M_start = pid_m * BLOCK_M
    N_start = pid_n * BLOCK_N

    # Compute input @ gate^T and input @ up^T
    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, dim, BLOCK_K):
        input_block = desc_input.load([b, M_start, k])  # [1, BLOCK_M, BLOCK_K]
        input_block = tl.reshape(input_block, [BLOCK_M, BLOCK_K])  # [BLOCK_M, BLOCK_K]
        gate_block = desc_Wg.load([N_start, k])  # [BLOCK_N, BLOCK_K]
        acc_gate = tl.dot(input_block, tl.trans(gate_block), acc=acc_gate)
        up_block = desc_Wu.load([N_start, k])  # [BLOCK_N, BLOCK_K]
        acc_up = tl.dot(input_block, tl.trans(up_block), acc=acc_up)

    # Compute A_block
    # Compile-time branch elimination, no runtime overhead.
    if gate_multiplier == 1.0:
        A_block = acc_gate * tl.sigmoid(acc_gate) * acc_up  # [BLOCK_M, BLOCK_N]
    else:
        acc_gate = acc_gate * gate_multiplier
        A_block = acc_gate * tl.sigmoid(acc_gate) * acc_up  # [BLOCK_M, BLOCK_N]

    # Write back
    dtype = desc_input.dtype
    A_block = tl.reshape(A_block, [1, BLOCK_M, BLOCK_N])
    desc_A.store([b, M_start, N_start], A_block.to(dtype))
    G_block = tl.reshape(acc_gate, [1, BLOCK_M, BLOCK_N])
    desc_G.store([b, M_start, N_start], G_block.to(dtype))
    U_block = tl.reshape(acc_up, [1, BLOCK_M, BLOCK_N])
    desc_U.store([b, M_start, N_start], U_block.to(dtype))


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/mlp.py#L398-L449 -----
def get_bucket_m(M, threshold=4096, bucket_size=128):
    """
    Returns the globally unique bucket index mapped to M = B * S.
    - [0, 256)        : Fine-grained bucketing with a granularity of 32, occupying buckets 0 to 7.
    - [256, threshold): Coarse-grained bucketing with a granularity of 128.
    - >= threshold    : All fall into the last fixed large bucket.
    """
    # The first 256 lengths are bucketed with a granularity of 32, consuming 256 // 32 = 8 buckets.
    offset = 256 // 32

    if M >= threshold:
        # All extra-long sequences are placed into the final bucket: 8 + 4096//128 = 40
        return offset + threshold // bucket_size
    elif M < 256:
        # Fine-grained range.
        return M // 32

    # Coarse-grained range, must add the previous offset to avoid index conflicts with the [0, 256) range.
    return offset + M // bucket_size


DTYPE_SUPPORT_LIST = (torch.float16, torch.bfloat16, torch.float32)


def _ensure_tma_compatible(t: torch.Tensor) -> torch.Tensor:
    """
    Check if tensor meets TMA descriptor requirements.
    If not, make it contiguous.
    1. Last dimension must be contiguous (stride[-1] == 1).
    2. All other dimensions must be 16-byte aligned.
    """
    strides = t.stride()
    elem_bytes = t.element_size()
    for s in strides[:-1]:
        if (s * elem_bytes) % 16 != 0:
            raise ValueError(
                f"Tensor does not meet TMA descriptor requirements:"
                f"last stride must be 1, and all stride*elem_size must be multiple of 16."
                f"Got strides={strides}, elem_size={elem_bytes}"
            )
    if strides[-1] != 1:
        t_contig = t.contiguous()
        # Must check again.
        new_strides = t_contig.stride()
        for s in new_strides[:-1]:
            if (s * elem_bytes) % 16 != 0:
                raise ValueError(
                    "Tensor after .contiguous() still not TMA-compatible: "
                    "last stride must be 1, and all stride*elem_size must be multiple of 16."
                )
        return t_contig
    return t



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _sync():
    getattr(torch, DEVICE).synchronize()


def _launch(input, gate_weight, up_weight, gate_multiplier):
    """Training forward launch: store_preact=True path of upstream gemm_swiglu."""
    B, S, dim = input.shape
    hidden_dim = gate_weight.shape[0]
    bucket_M = get_bucket_m(B * S)
    AGU = torch.empty(B, S, 3 * hidden_dim, device=input.device, dtype=input.dtype)
    A = AGU[..., :hidden_dim]
    G = AGU[..., hidden_dim : 2 * hidden_dim]
    U = AGU[..., 2 * hidden_dim :]
    dummy_block_3D = [1, 1, 1]
    dummy_block_2D = [1, 1]
    input, gate_weight, up_weight = (_ensure_tma_compatible(t) for t in (input, gate_weight, up_weight))
    desc_input = TensorDescriptor.from_tensor(tensor=input, block_shape=dummy_block_3D, padding="zero")
    desc_Wg = TensorDescriptor.from_tensor(tensor=gate_weight, block_shape=dummy_block_2D, padding="zero")
    desc_Wu = TensorDescriptor.from_tensor(tensor=up_weight, block_shape=dummy_block_2D, padding="zero")
    desc_A = TensorDescriptor.from_tensor(tensor=A, block_shape=dummy_block_3D, padding="zero")
    desc_G = TensorDescriptor.from_tensor(tensor=G, block_shape=dummy_block_3D, padding="zero")
    desc_U = TensorDescriptor.from_tensor(tensor=U, block_shape=dummy_block_3D, padding="zero")
    grid = lambda META: (
        triton.cdiv(S, META["BLOCK_M"]) * triton.cdiv(hidden_dim, META["BLOCK_N"]),
        B,
    )
    _swiglu_kernel_forward[grid](
        desc_input,
        desc_Wg,
        desc_Wu,
        desc_A,
        desc_G,
        desc_U,
        S,
        dim,
        hidden_dim,
        bucket_M,
        gate_multiplier=gate_multiplier,
    )
    return A, G, U


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden(input, gate_weight, up_weight, gate_multiplier):
    """G = (x @ Wg^T) * gm, U = x @ Wu^T (fp32), A = silu(G) * U, all rounded to the input dtype."""
    x = input.float()
    g = (x @ gate_weight.float().t()) * gate_multiplier
    u = x @ up_weight.float().t()
    return (g * torch.sigmoid(g) * u).to(input.dtype), g.to(input.dtype), u.to(input.dtype)


# ===== 泛化性测试 =====
_TOL = {"float16": (1e-2, 1e-2), "bfloat16": (5e-3, 5e-3)}


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((2, 64, 128, 256, "float16", 1.0), id="fp16_base"),
        pytest.param((1, 40, 72, 200, "bfloat16", 1.0), id="bf16_tail_S_dim_hidden"),
        pytest.param((2, 128, 64, 128, "float16", 0.5), id="fp16_gate_multiplier_0p5"),
    ],
)
def test_swiglu_kernel_forward(case):
    B, S, dim, hidden, dtype, gm = case
    if TensorDescriptor is None:
        pytest.skip("triton.tools.tensor_descriptor is not available in this Triton build")
    dev = torch.device(DEVICE)
    dt = getattr(torch, dtype)
    torch.manual_seed(1077)
    inp = torch.randn(B, S, dim, device=dev).to(dt)
    wg = (torch.randn(hidden, dim, device=dev) * dim ** -0.5).to(dt)
    wu = (torch.randn(hidden, dim, device=dev) * dim ** -0.5).to(dt)
    ref = _golden(inp, wg, wu, gm)
    act = _launch(inp, wg, wu, gm)
    _sync()
    rtol, atol = _TOL[dtype]
    for name, a, r in zip(("A", "G", "U"), act, ref):
        assert a.shape == (B, S, hidden) and a.dtype == dt, name
        assert torch.isfinite(a).all(), name
        torch.testing.assert_close(a, r, rtol=rtol, atol=atol, msg=lambda m, name=name: f"{name}: {m}")
