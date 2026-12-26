# SPDX-License-Identifier: Apache-2.0
"""chunk_scaled_dot_kkt_fwd_kernel_intra_sub_inter 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_kkt.py#L98
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L98 (commit c898686)
Semantics: KKT 前向的 chunk 内 sub-inter 分块（grid=(NT, NC*NC, B*H)，BC=min(16,BT)，只处理 i_i > i_j 的下三角子块对）。对行子块 i_i（首行 n）与列子块 i_j：A[r, c] = beta[r] * Σ_k k[r,k] e^{g[r,k]-g[n,k]} * k[c,k] e^{g[n,k]-g[c,k]}，其中门控差值在输入 dtype 下相减、exp 在 fp32 计算，K 按 BK 分块用 fp32 tl.dot 累加；A 布局 [B, T, H, BT]，需先清零。
Generalization: 3 个变体：bf16 双 batch + 尾块(T=80, K=48, BT=64 即 NC=4)；fp16(K=64, BT=32 即 NC=2)；bf16 varlen(cu=[0,35,96], K=32, BT=64)。autotune 缩为 BK=64/32 两个配置。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: A 为 fp32，且 kernel 对 fp32 输入做 tl.dot（NVIDIA 上默认 TF32 精度），因此容差取 rtol=1e-2/atol=2e-2（较 fp32 默认 1e-4 放宽，原因即 fp32 dot 的 TF32 舍入）。golden 在 fp32 中按同一分解复算，门控差值同样在输入 dtype 下相减。autotune 缩为 2 个合法配置（key 不变），去掉 autotune_cache_kwargs；数学逻辑与 signature 未改。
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
# ----- upstream_repos/flash-linear-attention/fla/ops/utils/op.py#L44-L45 -----
@triton.jit
def exp(x): return tl.exp(x.to(tl.float32))


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L84-L86 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L97-L164 -----
@triton.autotune(
    configs=[
        triton.Config({'BK': 64}, num_warps=4, num_stages=2),
        triton.Config({'BK': 32}, num_warps=2, num_stages=2),
    ],
    key=["BC"],
)
@triton.jit(do_not_specialize=['T'])
def chunk_scaled_dot_kkt_fwd_kernel_intra_sub_inter(
    k,
    g,
    beta,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_c, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_i, i_j = i_c // NC, i_c % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT + i_i * BC >= T:
        return
    if i_i <= i_j:
        return

    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    m_r = o_r < T
    p_b = beta + bos * H + i_h + o_r * H
    b_b = tl.load(p_b, mask=m_r, other=0.0)

    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_kj = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_rk = m_r[:, None] & m_k[None, :]
        m_kj = m_k[:, None] & (o_kj[None, :] < T)
        p_k = k + o_r[:, None] * (H*K) + o_k[None, :]
        p_g = g + o_r[:, None] * (H*K) + o_k[None, :]
        b_kt = k + o_k[:, None] + o_kj[None, :] * (H*K)
        p_gk = g + o_k[:, None] + o_kj[None, :] * (H*K)

        # [BK,]
        b_gn = tl.load(g + (i_t * BT + i_i * BC) * H*K + o_k, mask=m_k, other=0)
        # [BC, BK]
        b_g = tl.load(p_g, mask=m_rk, other=0.0)
        b_k = tl.load(p_k, mask=m_rk, other=0.0) * exp(b_g - b_gn[None, :])
        # [BK, BC]
        b_gk = tl.load(p_gk, mask=m_kj, other=0.0)
        b_kt = tl.load(b_kt, mask=m_kj, other=0.0) * exp(b_gn[:, None] - b_gk)
        # [BC, BC]
        b_A = tl.dot(b_k, b_kt, b_A)
    b_A *= b_b[:, None]

    o_Aj = i_j * BC + tl.arange(0, BC)
    p_A = A + o_r[:, None] * (H*BT) + o_Aj[None, :]
    tl.store(p_A, b_A.to(A.dtype.element_ty), mask=m_r[:, None] & (o_Aj[None, :] < BT))



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _chunk_meta(cu, BT):
    # 镜像上游 prepare_chunk_indices / prepare_chunk_offsets（chunk 级 (seq, intra) 索引与偏移）
    counts = ((cu[1:] - cu[:-1] + BT - 1) // BT).tolist()
    seq, intra = [], []
    for i, c in enumerate(counts):
        seq += [i] * c
        intra += list(range(c))
    idx = torch.tensor([seq, intra], dtype=cu.dtype, device=cu.device).t()
    offs = torch.tensor([0] + counts, dtype=cu.dtype, device=cu.device).cumsum(0)[:-1]
    return idx, offs


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


def _randn(shape, gen, dtype, scale=1.0):
    return (torch.randn(*shape, generator=gen) * scale).to(dtype).to(DEVICE)


def _run_kkt_inter(k, gk, beta, BT, cu):
    # 照搬 chunk_scaled_dot_kkt_fwd（gk 分支）的启动逻辑；k/gk: [B, T, H, K]，beta: [B, T, H]
    B, T, H, K = k.shape
    BC = min(16, BT)
    NC = triton.cdiv(BT, BC)
    if cu is None:
        NT, idx = triton.cdiv(T, BT), None
    else:
        idx, _ = _chunk_meta(cu, BT)
        NT = len(idx)
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=torch.float32)
    chunk_scaled_dot_kkt_fwd_kernel_intra_sub_inter[(NT, NC * NC, B * H)](
        k=k, g=gk, beta=beta, A=A, cu_seqlens=cu, chunk_indices=idx, T=T, H=H, K=K, BT=BT, BC=BC, NC=NC)
    return A


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_kkt_inter(k, gk, beta, BT, cu):
    # 同一 chunk 内子块 i_i > i_j：A[r, c] = beta[r] * Σ_k k[r,k]e^{g[r,k]-g[n,k]} * k[c,k]e^{g[n,k]-g[c,k]}，
    # n 为行子块首行，门控差值在输入 dtype 下相减；对角/上三角子块及无效行列为 0
    B, T, H, K = k.shape
    BC = min(16, BT)
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=torch.float32)
    lens = [T] * B if cu is None else (cu[1:] - cu[:-1]).tolist()
    starts = [b * T for b in range(B)] if cu is None else cu[:-1].tolist()
    for b, (bos, L) in enumerate(zip(starts, lens)):
        for i_t in range(triton.cdiv(L, BT)):
            for ii in range(triton.cdiv(min(L - i_t * BT, BT), BC)):
                for ij in range(ii):
                    r0, n = bos + i_t * BT + ii * BC, bos + i_t * BT + ii * BC
                    nr, nc = min(BC, L - i_t * BT - ii * BC), min(BC, L - i_t * BT - ij * BC)
                    c0 = bos + i_t * BT + ij * BC
                    for h in range(H):
                        kr = k[b, r0:r0 + nr, h].float()
                        tr = torch.exp((gk[b, r0:r0 + nr, h] - gk[b, n, h]).float())
                        kc = k[b, c0:c0 + nc, h].float()
                        tc = torch.exp((gk[b, n, h][None] - gk[b, c0:c0 + nc, h]).float())
                        A[b, r0:r0 + nr, h, ij * BC:ij * BC + nc] = beta[b, r0:r0 + nr, h, None].float() * ((kr * tr) @ (kc * tc).T)
    return A


# ===== launcher / PyTorch golden / 泛化性测试 =====
_TOL_FP32 = dict(rtol=1e-2, atol=2e-2)


def _check(act, ref, tol):
    assert act.shape == ref.shape and act.dtype == ref.dtype
    assert torch.isfinite(act).all()
    torch.testing.assert_close(act.float(), ref.float(), **tol)


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", [
    pytest.param(dict(cu=None, T=80, H=2, K=48, BT=64, dtype=torch.bfloat16), id="bf16_b2_tail_bt64"),
    pytest.param(dict(cu=None, T=40, H=1, K=64, BT=32, dtype=torch.float16), id="fp16_bt32"),
    pytest.param(dict(cu=[0, 35, 96], H=1, K=32, BT=64, dtype=torch.bfloat16), id="bf16_varlen_bt64"),
])
def test_chunk_scaled_dot_kkt_fwd_kernel_intra_sub_inter(case):
    dtype, H, K, BT, cu = case["dtype"], case["H"], case["K"], case["BT"], case["cu"]
    B, T = (2, case["T"]) if cu is None else (1, cu[-1])
    gen = torch.Generator().manual_seed(1030)
    k = _randn((B, T, H, K), gen, dtype)
    gk = (-torch.rand(B, T, H, K, generator=gen).cumsum(1) * 0.05).to(dtype).to(DEVICE)
    beta = (0.5 + torch.rand(B, T, H, generator=gen)).to(dtype).to(DEVICE)
    cu_t = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    A = _run_kkt_inter(k, gk, beta, BT, cu_t)
    _sync()
    A_ref = _golden_kkt_inter(k, gk, beta, BT, cu_t)
    _check(A, A_ref, _TOL_FP32)
