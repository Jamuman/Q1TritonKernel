# SPDX-License-Identifier: Apache-2.0
"""chunk_scaled_dot_kkt_bwd_kernel_gk 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_kkt.py#L248
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L248 (commit c898686)
Semantics: KKT 反向的 gk 分支（grid=(NK*NT*NC, B*H)，K 块最快，BC=min(16,BT)）。以 chunk 内严格下三角的 dA[r,c] 为输入：行侧 dkr[r,k]=Σ_{c<r} dA[r,c]·k[c,k]·e^{g_r-g_c}（跨子块部分经子块首行门控 gn 分解），列侧 dkt[r,k]=Σ_{j>r} dA[j,r]·β[j]·k[j,k]·e^{g_j-g_r}；输出 dk=β[r]·dkr+dkt，dg=(β[r]·dkr-dkt)·k[r,k]，db[i_k]=Σ_{k∈块} dkr·k[r,k]（对 NK 求和后得到完整 db）。dk/dg/db 均为 fp32。
Generalization: 3 个变体：bf16 双 batch + 尾块(T=80, K=48, BT=64)；fp16(K=80 使 NK=2，验证 db 部分和, BT=32)；bf16 varlen(cu=[0,35,96], K=32, BT=64)。autotune 缩为 2 个配置。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 输出为 fp32 且 kernel 对 fp32 做部分 tl.dot（NVIDIA 上默认 TF32），门控差在子块分解处于输入 dtype 下相减，因此容差取 rtol=1e-2/atol=2e-2（较 fp32 默认 1e-4 放宽，原因即 TF32 与 bf16 差值舍入）。golden 在 fp32 中按未分解的公式复算；dA 构造为 chunk 内严格下三角，无效列置 0。autotune 缩为 2 个合法配置（key 不变），去掉 autotune_cache_kwargs；数学逻辑与 signature 未改。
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L236-L238 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_kkt.py#L247-L409 -----
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
    ],
    key=['BK', 'NC', 'BT'],
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_scaled_dot_kkt_bwd_kernel_gk(
    k,
    g,
    beta,
    dA,
    dk,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NK = tl.cdiv(K, BK)
    i_k, i_c, i_bh = tl.program_id(0).to(tl.int64) % NK, tl.program_id(0).to(tl.int64) // NK, tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_t, i_i = i_c // NC, i_c % NC

    all = B.to(tl.int64) * T
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos
    if i_t * BT + i_i * BC >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    beta += bos * H + i_h

    dA += (bos * H + i_h) * BT
    dk += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    db += (i_k * all + bos) * H + i_h

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    m_r = o_r < T
    m_rk = m_r[:, None] & m_k[None, :]
    p_g = g + o_r[:, None] * (H*K) + o_k[None, :]
    p_b = beta + o_r * H
    # [BC, BK]
    b_g = tl.load(p_g, mask=m_rk, other=0.0)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    # [BC]
    b_b = tl.load(p_b, mask=m_r, other=0.0)
    if i_i > 0:
        p_gn = g + (i_t * BT + i_i * BC) * H*K + o_k
        # [BK,]
        b_gn = tl.load(p_gn, mask=m_k, other=0)
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
            m_jk = (o_j[:, None] < T) & m_k[None, :]
            o_dAj = i_j * BC + tl.arange(0, BC)
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H*K) + o_k[None, :]
            p_dA = dA + o_r[:, None] * (H*BT) + o_dAj[None, :]
            # [BC, BK]
            b_k = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_k * exp(b_gn[None, :] - b_gk)
            # [BC, BC]
            b_dA = tl.load(p_dA, mask=m_r[:, None] & (o_dAj[None, :] < BT), other=0.0)
            # [BC, BK]
            b_dkb = tl.dot(b_dA, b_kg) * exp(b_g - b_gn[None, :])
            b_dk += b_dkb

    o_i = tl.arange(0, BC)
    m_dA = (i_t * BT + i_i * BC + o_i) < T
    o_dA = (i_t * BT + i_i * BC + o_i) * H*BT + i_i * BC
    p_kj = k + (i_t * BT + i_i * BC) * H*K + o_k
    p_gkj = g + (i_t * BT + i_i * BC) * H*K + o_k

    p_k = k + o_r[:, None] * (H*K) + o_k[None, :]
    b_k = tl.load(p_k, mask=m_rk, other=0.0)
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        # [BC]
        b_dA = tl.load(dA + o_dA + j, mask=m_dA, other=0)
        # [BK]
        b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
        # [BC, BK]
        m_i = o_i[:, None] >= j
        # [BC, BK]
        b_dkb = tl.where(m_i, b_dA[:, None] * b_kj[None, :] * exp(b_g - b_gkj[None, :]), 0.)
        b_dk += b_dkb

        p_kj += H*K
        p_gkj += H*K
    b_db = tl.sum(b_dk * b_k, 1)
    b_dk *= b_b[:, None]
    p_db = db + o_r * H
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_r)

    tl.debug_barrier()
    # [BC, BK]
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        p_gn = g + (min(i_t * BT + i_i * BC + BC, T) - 1) * H*K + o_k
        # [BK,]
        b_gn = tl.load(p_gn, mask=m_k, other=0)
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            o_dAi = i_i * BC + tl.arange(0, BC)
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H*K) + o_k[None, :]
            p_dA = dA + o_dAi[:, None] + o_j[None, :] * (H*BT)
            p_b = beta + o_j * H

            # [BC]
            b_b = tl.load(p_b, mask=m_j, other=0.0)
            # [BC, BK]
            b_kb = tl.load(p_k, mask=m_jk, other=0.0).to(tl.float32) * b_b[:, None]
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kbg = b_kb * tl.where(m_j[:, None], exp(b_gk - b_gn[None, :]), 0)
            # [BC, BC]
            b_dA = tl.load(p_dA, mask=(o_dAi[:, None] < BT) & m_j[None, :], other=0.0)
            # [BC, BK]
            # (SY 09/17) important to not use bf16 here to have a good precision.
            b_dkt = tl.dot(b_dA, b_kbg, b_dkt)
        b_dkt *= exp(b_gn[None, :] - b_g)
    o_dA = (i_t * BT + i_i * BC) * H*BT + i_i * BC + o_i
    p_kj = k + (i_t * BT + i_i * BC) * H*K + o_k
    p_gkj = g + (i_t * BT + i_i * BC) * H*K + o_k
    p_bj = beta + (i_t * BT + i_i * BC) * H

    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        # [BC,]
        b_dA = tl.load(dA + o_dA + j * H*BT)
        # [BK,]
        b_kbj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32) * tl.load(p_bj)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
        b_kbgj = b_kbj[None, :] * exp(b_gkj[None, :] - b_g)
        # [BC, BK]
        m_i = o_i[:, None] <= j
        b_dkt += tl.where(m_i, b_dA[:, None] * b_kbgj, 0.)

        p_kj += H*K
        p_gkj += H*K
        p_bj += H
    b_dg = (b_dk - b_dkt) * b_k
    b_dk += b_dkt

    p_dk = dk + o_r[:, None] * (H*K) + o_k[None, :]
    p_dg = dg + o_r[:, None] * (H*K) + o_k[None, :]
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_rk)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_rk)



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


def _local_idx(T, BT, cu):
    # 每个全局行在其所属序列的 chunk 内的局部行号（用于构造严格下三角的 dA）
    loc = torch.arange(T)
    bounds = [0, T] if cu is None else [0] + list(cu[1:])
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        seg = torch.arange(s0, s1)
        loc[seg] = seg - (s0 + (seg - s0) // BT * BT)
    return loc


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


def _randn(shape, gen, dtype, scale=1.0):
    return (torch.randn(*shape, generator=gen) * scale).to(dtype).to(DEVICE)


def _run_kkt_bwd_gk(k, g, beta, dA, BT, cu):
    # 照搬 chunk_scaled_dot_kkt_bwd_gk 的启动逻辑；k/g: [B, T, H, K]，beta: [B, T, H]，dA: [B, T, H, BT]
    B, T, H, K = k.shape
    BC = min(16, BT)
    BK = min(64, triton.next_power_of_2(K))
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)
    if cu is None:
        NT, idx = triton.cdiv(T, BT), None
    else:
        idx, _ = _chunk_meta(cu, BT)
        NT = len(idx)
    dk = torch.empty_like(k, dtype=torch.float)
    dg = torch.empty_like(g, dtype=torch.float)
    db = beta.new_empty((NK, *beta.shape), dtype=torch.float)
    chunk_scaled_dot_kkt_bwd_kernel_gk[(NK * NT * NC, B * H)](
        k=k, g=g, beta=beta, dA=dA, dk=dk, dg=dg, db=db, cu_seqlens=cu, chunk_indices=idx,
        B=B, T=T, H=H, K=K, BT=BT, BC=BC, BK=BK, NC=NC)
    return dk, dg, db.sum(0)


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_kkt_bwd_gk(k, g, beta, dA, BT, cu):
    # 行侧 dkr[r,k]=Σ_{c<r} dA[r,c] k[c,k] e^{g_r-g_c}；列侧 dkt[r,k]=Σ_{j>r} dA[j,r] β[j] k[j,k] e^{g_j-g_r}
    # dk[r,k]=β[r]*dkr+dkt；dg[r,k]=(β[r]*dkr-dkt)*k[r,k]；db[r]=Σ_k dkr[r,k]*k[r,k]
    B, T, H, K = k.shape
    dk_ref, dg_ref = torch.zeros_like(k, dtype=torch.float), torch.zeros_like(g, dtype=torch.float)
    db_ref = torch.zeros_like(beta, dtype=torch.float)
    lens = [T] * B if cu is None else (cu[1:] - cu[:-1]).tolist()
    starts = [b * T for b in range(B)] if cu is None else cu[:-1].tolist()
    for b, (bos, L) in enumerate(zip(starts, lens)):
        for i_t in range(triton.cdiv(L, BT)):
            bt = min(BT, L - i_t * BT)
            r = slice(bos + i_t * BT, bos + i_t * BT + bt)
            kf, gf = k[b][r].permute(1, 0, 2).float(), g[b][r].permute(1, 0, 2).float()   # [H, bt, K]
            bf, dA_ = beta[b][r].t().float(), dA[b][r].permute(1, 0, 2).float()[..., :bt]  # [H, bt], [H, bt, bt]
            ed = torch.exp(gf[:, :, None, :] - gf[:, None, :, :])                          # [H, r, c, k]
            dkr = (dA_[..., None] * (kf[:, None] * ed)).sum(2)
            dkt = (dA_[..., None] * ((bf * kf)[:, :, None] * ed)).sum(1)
            dk_ref[b][r] = (dkr * bf[:, :, None] + dkt).permute(1, 0, 2)
            dg_ref[b][r] = ((dkr * bf[:, :, None] - dkt) * kf).permute(1, 0, 2)
            db_ref[b][r] = (dkr * kf).sum(2).t()
    return dk_ref, dg_ref, db_ref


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
    pytest.param(dict(cu=None, T=40, H=1, K=80, BT=32, dtype=torch.float16), id="fp16_k80_bt32"),
    pytest.param(dict(cu=[0, 35, 96], H=1, K=32, BT=64, dtype=torch.bfloat16), id="bf16_varlen_bt64"),
])
def test_chunk_scaled_dot_kkt_bwd_kernel_gk(case):
    dtype, H, K, BT, cu = case["dtype"], case["H"], case["K"], case["BT"], case["cu"]
    B, T = (2, case["T"]) if cu is None else (1, cu[-1])
    gen = torch.Generator().manual_seed(1032)
    k = _randn((B, T, H, K), gen, dtype)
    g = (-torch.rand(B, T, H, K, generator=gen).cumsum(1) * 0.05).to(dtype).to(DEVICE)
    beta = (0.5 + torch.rand(B, T, H, generator=gen)).to(dtype).to(DEVICE)
    dA = torch.randn(B, T, H, BT, generator=gen)
    dA[torch.arange(BT)[None, None, None, :] >= _local_idx(T, BT, cu)[None, :, None, None]] = 0.
    dA = dA.to(DEVICE)
    cu_t = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    dk, dg, db = _run_kkt_bwd_gk(k, g, beta, dA, BT, cu_t)
    _sync()
    dk_ref, dg_ref, db_ref = _golden_kkt_bwd_gk(k, g, beta, dA, BT, cu_t)
    for act, ref in ((dk, dk_ref), (dg, dg_ref), (db, db_ref)):
        _check(act, ref, _TOL_FP32)
