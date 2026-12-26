# SPDX-License-Identifier: Apache-2.0
"""chunk_scaled_dot_kkt_fwd_kernel_intra_sub_intra 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_kkt.py#L181
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L181 (commit c898686)
Semantics: KKT 前向的 chunk 内 sub-intra 分块（grid=(NT, NC, B*H)，BC=min(16,BT)）。对子块内严格下三角 r > c：A[r, c] = Σ_k (k[r,k]*beta[r]) * k[c,k] * e^{g[r,k]-g[c,k]}，其中 k*beta 在输入 dtype 下相乘，门控差值在 fp32 相减后取 exp，按行用 tl.sum(fp32) 归约；A 布局 [B, T, H, BT]，对角块位置及其余区域需保持为 0。
Generalization: 3 个变体：bf16 双 batch + 尾块(T=80, K=48, BT=64)；fp16(K=64, BT=32)；bf16 varlen(cu=[0,35,96], K=32, BT=64)。autotune 缩为 num_warps=4/1 两个配置。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: golden 在 fp32 中按同一公式复算，并在相同位置做 dtype 转换；全量比较 A（含未写入的对角/上三角区域应为 0，用于校验 o_i > j 的掩码）。autotune 缩为 2 个合法配置（key 不变），去掉 autotune_cache_kwargs；数学逻辑与 signature 未改。A 为 fp32 且仅含逐元素 fp32 运算，容差 1e-4。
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L167-L169 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L180-L233 -----
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=1),
    ],
    key=["BK", "BT"],
)
@triton.jit(do_not_specialize=['T'])
def chunk_scaled_dot_kkt_fwd_kernel_intra_sub_intra(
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
    IS_VARLEN: tl.constexpr,
):
    i_t, i_i, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT + i_i * BC >= T:
        return

    o_i = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_A = (i_t * BT + i_i * BC + o_i) < T
    o_A = (bos + i_t * BT + i_i * BC + o_i) * H*BT + i_h * BT + i_i * BC

    o_r = i_t * BT + i_i * BC + o_i
    m_rk = m_A[:, None] & m_k[None, :]
    p_k = k + (bos * H + i_h) * K + o_r[:, None] * (H*K) + o_k[None, :]
    p_g = g + (bos * H + i_h) * K + o_r[:, None] * (H*K) + o_k[None, :]
    p_b = beta + (bos + i_t * BT + i_i * BC + o_i) * H + i_h

    b_k = tl.load(p_k, mask=m_rk, other=0.0) * tl.load(p_b, mask=m_A, other=0)[:, None]
    b_g = tl.load(p_g, mask=m_rk, other=0.0)

    p_kt = k + (bos + i_t * BT + i_i * BC) * H*K + i_h * K + o_k
    p_gk = g + (bos + i_t * BT + i_i * BC) * H*K + i_h * K + o_k
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        b_kt = tl.load(p_kt, mask=m_k, other=0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=m_k, other=0).to(tl.float32)
        b_A = tl.sum(b_k * b_kt[None, :] * exp(b_g - b_gk[None, :]), 1)
        b_A = tl.where(o_i > j, b_A, 0.)

        tl.store(A + o_A + j, b_A, mask=m_A)
        p_kt += H*K
        p_gk += H*K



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


def _run_kkt_intra(k, gk, beta, BT, cu):
    # 照搬 chunk_scaled_dot_kkt_fwd（intra_sub_intra 分支）的启动逻辑；k/gk: [B, T, H, K]，beta: [B, T, H]
    B, T, H, K = k.shape
    BK = max(triton.next_power_of_2(K), 16)
    BC = min(16, BT)
    NC = triton.cdiv(BT, BC)
    if cu is None:
        NT, idx = triton.cdiv(T, BT), None
    else:
        idx, _ = _chunk_meta(cu, BT)
        NT = len(idx)
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=torch.float32)
    chunk_scaled_dot_kkt_fwd_kernel_intra_sub_intra[(NT, NC, B * H)](
        k=k, g=gk, beta=beta, A=A, cu_seqlens=cu, chunk_indices=idx, T=T, H=H, K=K, BT=BT, BC=BC, BK=BK)
    return A


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_kkt_intra(k, gk, beta, BT, cu):
    # 同一子块内严格下三角(r > c)：A[r, c] = Σ_k (k[r,k]*beta[r]) * k[c,k] * e^{g[r,k]-g[c,k]}，
    # 其中 k*beta 在输入 dtype 下相乘，门控差值在 fp32 相减；对角及其余位置保持 0
    B, T, H, K = k.shape
    BC = min(16, BT)
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=torch.float32)
    lens = [T] * B if cu is None else (cu[1:] - cu[:-1]).tolist()
    starts = [b * T for b in range(B)] if cu is None else cu[:-1].tolist()
    for b, (bos, L) in enumerate(zip(starts, lens)):
        for i_t in range(triton.cdiv(L, BT)):
            for ii in range(triton.cdiv(min(L - i_t * BT, BT), BC)):
                s0 = bos + i_t * BT + ii * BC
                n = min(BC, L - i_t * BT - ii * BC)
                for h in range(H):
                    kb = (k[b, s0:s0 + n, h] * beta[b, s0:s0 + n, h, None]).float()
                    g = gk[b, s0:s0 + n, h].float()
                    for j in range(n - 1):
                        A[b, s0 + j + 1:s0 + n, h, ii * BC + j] = (kb[j + 1:] * k[b, s0 + j, h].float()
                                                                   * torch.exp(g[j + 1:] - g[j])).sum(1)
    return A


# ===== launcher / PyTorch golden / 泛化性测试 =====
_TOL_FP32 = dict(rtol=1e-4, atol=1e-4)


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
def test_chunk_scaled_dot_kkt_fwd_kernel_intra_sub_intra(case):
    dtype, H, K, BT, cu = case["dtype"], case["H"], case["K"], case["BT"], case["cu"]
    B, T = (2, case["T"]) if cu is None else (1, cu[-1])
    gen = torch.Generator().manual_seed(1031)
    k = _randn((B, T, H, K), gen, dtype)
    gk = (-torch.rand(B, T, H, K, generator=gen).cumsum(1) * 0.05).to(dtype).to(DEVICE)
    beta = (0.5 + torch.rand(B, T, H, generator=gen)).to(dtype).to(DEVICE)
    cu_t = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    A = _run_kkt_intra(k, gk, beta, BT, cu_t)
    _sync()
    A_ref = _golden_kkt_intra(k, gk, beta, BT, cu_t)
    _check(A, A_ref, _TOL_FP32)
