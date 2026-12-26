# SPDX-License-Identifier: Apache-2.0
"""chunk_gsa_bwd_k_kernel_dqkvg 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_h.py#L557
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L557 (commit c898686)
Semantics: Gated Oja/GSA 反向中按 K 块并行的一步联合求导（grid=(NK, NT, B*HQ)，支持 GQA：h_group=hq//NG）。每个程序：1) 写 A[ i_k, t, hq, :BT ] = tril((scale*q)@k^T) 的 K 块部分和；2) 按 V 块累加 dq += (do*exp(g)*scale) @ h^T，dk += (v*exp(gn-g)) @ dh^T，dv[ i_k ] = (k@dh)*exp(gn-g)，dg = Σ_k h*dh*exp(gn) + Σ_t dv*v（i_k==0 时再加上输入 dg），写入 dgv[ i_k ]；3) dq += dA@k，dk += dA^T@q 后写回。gn 取块内最后一个有效行的 g。
Generalization: 3 个变体：bf16 GQA(HQ=2,H=1) + 尾块(T=48, K=48, BT=32)；fp16 MHA(HQ=H=2, K=64, V=80 触发 2 个 V 块, BT=64)；bf16 varlen(cu=[0,35,96])。autotune 缩为 2 个配置。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 上游该 kernel 没有同文件 Python wrapper，launcher 按其指针/布局契约拼装（B=1，BK/BV 取 min(max(next_pow2(K|V),16),64)，与上游 autotune 不含 BK/BV 一致）。dv/dgv 为每个 K 块的部分和（上游需对 NK 求和），这里直接与 golden 的部分和比较；dA 取输入 dtype 以满足 tl.dot 操作数同 dtype。autotune 缩为 2 个配置（key 不变），去掉 autotune_cache_kwargs；数学逻辑与 signature 未改。bf16/fp16 输出容差 2e-2，fp32 容差 1e-4。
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L544-L546 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L556-L685 -----
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=2, num_stages=3),
    ],
    key=['BT'],
)
@triton.jit(do_not_specialize=['T'])
def chunk_gsa_bwd_k_kernel_dqkvg(
    q,
    k,
    v,
    h,
    g,
    A,
    do,
    dh,
    dq,
    dk,
    dv,
    dg,
    dgv,
    dA,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    B: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // NG
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T
        all = B * T.to(tl.int64)

    o_i = tl.arange(0, BT)
    o_t = min(i_t * BT + BT, T)
    m_s = o_i[:, None] >= o_i[None, :]

    o_tt = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m_t = o_tt < T
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    o_A = tl.arange(0, BT)
    m_AT = m_t[:, None] & (o_A[None, :] < BT)
    p_q = q + (bos*HQ+i_hq) * K + o_tt[:, None] * (HQ*K) + o_k[None, :]
    p_k = k + (bos*H+i_h) * K + o_tt[:, None] * (H*K) + o_k[None, :]
    p_A = A + ((i_k*all+bos)*HQ+i_hq)*BT + o_tt[:, None] * (HQ*BT) + o_A[None, :]

    # [BT, BK]
    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    # [BT, BT]
    b_A = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k))
    b_A = tl.where(m_s, b_A, 0.)
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_AT)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_tv = m_t[:, None] & (o_v[None, :] < V)
        m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_v = v + (bos*H+i_h)*V + o_tt[:, None] * (H*V) + o_v[None, :]
        p_g = g + (bos*H+i_h)*V + o_tt[:, None] * (H*V) + o_v[None, :]
        p_gn = g + (bos + o_t - 1) * H*V + i_h * V + o_v
        p_do = do + (bos*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_dv = dv + ((i_k*all+bos)*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_dg = dg + (bos*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_dgv = dgv+((i_k*all+bos)*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_h = h + (i_tg * H + i_h) * K*V + o_v[:, None] + o_k[None, :] * V
        p_dh = dh + (i_tg * HQ + i_hq) * K*V + o_k[:, None] * V + o_v[None, :]
        m_v = o_v < V

        # [BV,]
        b_gn = tl.load(p_gn, mask=m_v, other=0)
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_g = tl.load(p_g, mask=m_tv, other=0.0)
        b_gv = exp(b_gn[None, :] - b_g)
        # [BV, BK]
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        # [BT, BV]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        b_do = (b_do * exp(b_g) * scale).to(b_do.dtype)
        # [BK, BV]
        b_dh = tl.load(p_dh, mask=m_kv, other=0.0)
        # [BV]
        b_dg = tl.sum(tl.trans(b_h) * b_dh, 0) * exp(b_gn)

        b_dh = b_dh.to(b_k.dtype)
        # [BT, BK]
        b_dq = tl.dot(b_do, b_h.to(b_k.dtype), b_dq)
        b_dk = tl.dot((b_v * b_gv).to(b_v.dtype), tl.trans(b_dh), b_dk)
        # [BT, BV]
        b_dv = tl.dot(b_k, b_dh) * b_gv
        # [BV]
        b_dg += tl.sum(b_dv * b_v, 0)

        if i_k == 0:
            b_dgv = tl.load(p_dg, mask=m_tv, other=0.0) + b_dg[None, :]
        else:
            b_dgv = tl.zeros([BT, BV], dtype=tl.float32) + b_dg[None, :]

        tl.store(p_dgv, b_dgv.to(p_dgv.dtype.element_ty), mask=m_tv)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
    p_dA = dA + (bos*HQ + i_hq) * BT + o_tt[:, None] * (HQ*BT) + o_A[None, :]
    p_dq = dq + (bos*HQ + i_hq) * K + o_tt[:, None] * (HQ*K) + o_k[None, :]
    p_dk = dk + (bos*HQ + i_hq) * K + o_tt[:, None] * (HQ*K) + o_k[None, :]
    # [BT, BT]
    b_dA = tl.load(p_dA, mask=m_AT, other=0.0)
    # [BT, BK]
    b_dq = tl.dot(b_dA, b_k, b_dq)
    b_dk = tl.dot(tl.trans(b_dA).to(b_k.dtype), b_q, b_dk)

    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)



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


def _local_idx(T, BT, cu):
    # 每个全局行在其所属序列的 chunk 内的局部行号（用于构造严格下三角的 dA）
    loc = torch.arange(T)
    bounds = [0, T] if cu is None else [0] + list(cu[1:])
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        seg = torch.arange(s0, s1)
        loc[seg] = seg - (s0 + (seg - s0) // BT * BT)
    return loc


def _run_bwd_dqkvg(q, k, v, h, g, do, dh, dA, dg_in, scale, BT, cu):
    # 上游无 Python wrapper：按 kernel 的指针/布局契约启动（B=1）
    # q/do/dg/dq: [T, HQ, K|V]；k/v/g: [T, H, K|V]；h: [NT, H, K, V]；dh: [NT, HQ, K, V]；dA: [T, HQ, BT]
    T, HQ, K = q.shape
    H, V = k.shape[1], v.shape[-1]
    BK = min(max(triton.next_power_of_2(K), 16), 64)
    BV = min(max(triton.next_power_of_2(V), 16), 64)
    NK = triton.cdiv(K, BK)
    if cu is None:
        NT, idx = triton.cdiv(T, BT), None
    else:
        idx, _ = _chunk_meta(cu, BT)
        NT = len(idx)
    z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=q.device)
    A, dv, dgv = z(NK, T, HQ, BT), z(NK, T, HQ, V), z(NK, T, HQ, V)
    dq, dk = torch.empty_like(q), torch.empty_like(k)
    chunk_gsa_bwd_k_kernel_dqkvg[(NK, NT, HQ)](
        q=q, k=k, v=v, h=h, g=g, A=A, do=do, dh=dh, dq=dq, dk=dk, dv=dv, dg=dg_in, dgv=dgv, dA=dA,
        cu_seqlens=cu, chunk_indices=idx, scale=scale, T=T, B=1, HQ=HQ, H=H, K=K, V=V, BT=BT,
        BK=BK, BV=BV, NG=HQ // H)
    return A, dq, dk, dv, dgv


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _pad(x, BT):
    # 把不足 BT 的尾块补零成 [BT, ...]
    out = torch.zeros(BT, *x.shape[1:], dtype=x.dtype, device=x.device)
    out[:x.shape[0]] = x
    return out


def _golden_dqkvg(q, k, v, h, g, do, dh, dA, dg_in, scale, BT, BK, BV, cu):
    # A=tril((scale*q)@k^T)（每个 K 块写部分和）；按 V 块累加 dq=do*exp(g)*scale@h^T、
    # dk=(v*exp(gn-g))@dh^T、dv=k@dh*exp(gn-g)、dg=Σ_k h*dh*exp(gn)+Σ_t dv*v(+dg_in，仅 i_k==0)；
    # 最后 dq+=dA@k，dk+=dA^T@q
    T, HQ, K = q.shape
    H, V, NG = k.shape[1], v.shape[-1], HQ // k.shape[1]
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=q.device)
    A_ref, dv_ref, dgv_ref = z(NK, T, HQ, BT), z(NK, T, HQ, V), z(NK, T, HQ, V)
    dq_ref, dk_ref = z(T, HQ, K), z(T, HQ, K)
    lens = [T] if cu is None else (cu[1:] - cu[:-1]).tolist()
    ntc = [triton.cdiv(L, BT) for L in lens]
    itg = 0
    for n, L in enumerate(lens):
        bos = 0 if cu is None else int(cu[n])
        for i_t in range(ntc[n]):
            bt = min(BT, L - i_t * BT)
            rows = slice(bos + i_t * BT, bos + i_t * BT + bt)
            pad = lambda x: _pad(x[rows], BT)
            qf, kf, vf, gf = pad(q), pad(k), pad(v), pad(g)
            dof, dAf, dgf = pad(do), pad(dA), pad(dg_in)
            gn = g[bos + i_t * BT + bt - 1]
            for hq in range(HQ):
                hh = hq // NG
                for ik in range(NK):
                    o_k = slice(ik * BK, (ik + 1) * BK)
                    qs = (qf[:, hq, o_k].float() * scale).to(q.dtype).float()
                    ks = kf[:, hh, o_k].float()
                    A_ref[ik, rows, hq, :bt] = torch.tril(qs @ ks.T)[:bt]
                    dqa, dka = z(BT, BK), z(BT, BK)
                    for iv in range(NV):
                        o_v = slice(iv * BV, (iv + 1) * BV)
                        g_t, v_t = gf[:, hh, o_v], vf[:, hh, o_v].float()
                        gvf = torch.exp((gn[None, :, o_v] - g_t).float())
                        hs = h[itg, hh][o_k, o_v].to(q.dtype).float()
                        dhs = dh[itg, hq][o_k, o_v].to(q.dtype).float()
                        dos = (dof[:, hq, o_v].float() * torch.exp(g_t.float()) * scale).to(q.dtype).float()
                        dgp = (h[itg, hh][o_k, o_v] * dh[itg, hq][o_k, o_v]).float().sum(0)
                        dgp = dgp * torch.exp(gn[:, o_v].float())
                        dqa += dos @ hs.T
                        dka += (v_t * gvf).to(q.dtype).float() @ dhs.T
                        dvp = (ks @ dhs) * gvf
                        dgp = dgp + (dvp * v_t).sum(0)
                        base = dgf[:, hq, o_v].float() if ik == 0 else 0.
                        dv_ref[ik, rows, hq, o_v] = dvp[:bt]
                        dgv_ref[ik, rows, hq, o_v] = (base + dgp[None])[:bt]
                    dAt = dAf[:, hq, :].float()
                    dqa += dAt @ ks
                    dka += dAt.T.to(q.dtype).float() @ qf[:, hq, o_k].float()
                    dq_ref[rows, hq, o_k] = dqa[:bt].to(q.dtype).float()
                    dk_ref[rows, hq, o_k] = dka[:bt].to(q.dtype).float()
            itg += 1
    return A_ref, dq_ref, dk_ref, dv_ref, dgv_ref


# ===== launcher / PyTorch golden / 泛化性测试 =====
_TOL_BF = dict(rtol=2e-2, atol=2e-2)
_TOL_FP32 = dict(rtol=1e-4, atol=1e-4)


def _check(act, ref, tol):
    assert act.shape == ref.shape and act.dtype == ref.dtype
    assert torch.isfinite(act).all()
    torch.testing.assert_close(act.float(), ref.float(), **tol)


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", [
    pytest.param(dict(cu=None, T=48, HQ=2, H=1, K=48, V=32, BT=32, dtype=torch.bfloat16), id="bf16_gqa2_tail"),
    pytest.param(dict(cu=None, T=64, HQ=2, H=2, K=64, V=80, BT=64, dtype=torch.float16), id="fp16_mha_v80"),
    pytest.param(dict(cu=[0, 35, 96], HQ=2, H=2, K=32, V=64, BT=32, dtype=torch.bfloat16), id="bf16_varlen"),
])
def test_chunk_gsa_bwd_k_kernel_dqkvg(case):
    dtype, HQ, H, K, V, BT, cu = (case[k] for k in ("dtype", "HQ", "H", "K", "V", "BT", "cu"))
    T = case.get("T", cu[-1])
    gen = torch.Generator().manual_seed(1028)
    q, do, dg_in = _randn((T, HQ, K), gen, dtype), _randn((T, HQ, V), gen, dtype), _randn((T, HQ, V), gen, dtype, 0.5)
    k, v = _randn((T, H, K), gen, dtype), _randn((T, H, V), gen, dtype)
    g = (-torch.rand(T, H, V, generator=gen).cumsum(0) * 0.05).to(dtype).to(DEVICE)
    NT = triton.cdiv(T, BT) if cu is None else sum(triton.cdiv(l, BT) for l in (cu[1:] - cu[:-1]))
    h, dh = _randn((NT, H, K, V), gen, dtype, 0.5), _randn((NT, HQ, K, V), gen, dtype, 0.5)
    dA = torch.randn(T, HQ, BT, generator=gen)
    dA[torch.arange(BT)[None, None, :] >= _local_idx(T, BT, cu)[:, None, None]] = 0.
    dA = dA.to(dtype).to(DEVICE)
    cu_t = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    scale = K ** -0.5
    A, dq, dk, dv, dgv = _run_bwd_dqkvg(q, k, v, h, g, do, dh, dA, dg_in, scale, BT, cu_t)
    _sync()
    BK, BV = min(max(triton.next_power_of_2(K), 16), 64), min(max(triton.next_power_of_2(V), 16), 64)
    A_ref, dq_ref, dk_ref, dv_ref, dgv_ref = _golden_dqkvg(q, k, v, h, g, do, dh, dA, dg_in, scale, BT, BK, BV, cu_t)
    _check(A, A_ref, _TOL_FP32)
    for act, ref in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref), (dgv, dgv_ref)):
        _check(act, ref.to(act.dtype) if act.dtype != torch.float32 else ref, _TOL_BF if act.dtype != torch.float32 else _TOL_FP32)
