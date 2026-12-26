# SPDX-License-Identifier: Apache-2.0
"""chunk_gdn2_bwd_kernel_wy_dqkg 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk_bwd_wy.py#L40
Local source: upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_bwd_wy.py#L40 (commit c898686)
上游参考: test_npu/upstream/flash_linear_attention__test_gdn2.py
  （fla GDN2 上游测试移植；该文件中与该算子相关的用例只通过整条 chunk_gdn2/chunk 算子链的
  wrapper 端到端验证，无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel
  泛化测试 test_npu/042_test_chunk_gdn2_bwd_kernel_wy_dqkg.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Fused GDN-2 WY backward (one program per chunk and bh). Inputs q, k, g, b [B,T,H,K], v, v_new, do, dv, w_gate [B,T,H,V], solved chunk inverse A [B,T,H,BT], chunk-level states h/dh [NC, H, K, V] (or [NC, H, V, K] when STATE_V_FIRST). Produces dq, dk, dg, db, dw, dA in fp32 and dv2 = (A^T dv) * w_gate in the v dtype; dA = strictly-lower(-(A^T ((A^T) round(M)))^T) with M = dv (w_gate*v)^T - round(dv h^T) (b*k*exp2(g))^T.
Generalization: bf16 partial chunk (T=100) with K-dim state layout; fp16 with STATE_V_FIRST=True (V-first layout) and K=48; bf16 varlen cu_seqlens=[0, 33, 100].
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: fla_cache_autotune (up to 48 configs) is replaced by triton.autotune with one config BK=BV=64, num_warps=4, num_stages=2 (same key). Tolerances follow the input dtype (bf16 3e-2, fp16 2e-2) for every output, including the fp32 outputs, because the kernel rounds several intermediates (h, dv@h, v*w_gate, k*exp2(g)*b, M, M@A^T) to the input dtype; the golden mirrors each rounding.
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_chunk_gdn2_bwd_kernel_wy_dqkg_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（seed=1042、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用 _launch_bwd_wy
  launcher（不含 golden/断言），热身一次后统一交给
  test_common.profiling_test(fn_triton, device_type, torch.device(device_type)) 采集，
  _profiling_test 不可用或无加速器时 skip。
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
# ----- upstream_repos/flash-linear-attention/fla/ops/utils/op.py#L46-L47 -----
@triton.jit
def exp2(x): return tl.math.exp2(x.to(tl.float32))


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_bwd_wy.py#L21-L23 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_bwd_wy.py#L39-L218 -----
@triton.autotune(configs=[triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=2)], key=['BT', 'K', 'V', 'STATE_V_FIRST'])
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_bwd_kernel_wy_dqkg(
    q,
    k,
    v,
    v_new,
    g,
    b,
    w_gate,
    A,
    h,
    do,
    dh,
    dq,
    dk,
    dv,
    dv2,
    dg,
    db,
    dw,
    dA,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_last = (o_t == min(T, i_t * BT + BT) - 1)
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    m_dA = m_t[:, None] & (o_A[None, :] < BT)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    v_new += (bos * H + i_h) * V
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K
    w_gate += (bos * H + i_h) * V
    A += (bos * H + i_h) * BT
    h += (i_tg * H + i_h) * K * V
    do += (bos * H + i_h) * V
    dh += (i_tg * H + i_h) * K * V
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V
    dv2 += (bos * H + i_h) * V
    dg += (bos * H + i_h) * K
    db += (bos * H + i_h) * K
    dw += (bos * H + i_h) * V
    dA += (bos * H + i_h) * BT

    p_A = A + o_A[:, None] + o_t[None, :] * (H * BT)
    b_A = tl.load(p_A, mask=m_AT, other=0.0)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K

        m_kk = m_t[:, None] & m_k[None, :]
        p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
        p_g = g + o_t[:, None] * (H * K) + o_k[None, :]
        p_b = b + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_kk, other=0.0)
        b_g = tl.load(p_g, mask=m_kk, other=0.0).to(tl.float32)
        b_b = tl.load(p_b, mask=m_kk, other=0.0)

        p_gn = g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * H * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)

        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)
        b_dw_flow = tl.zeros([BT, BK], dtype=tl.float32)
        b_dgk = tl.zeros([BK], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_vv = m_t[:, None] & (o_v[None, :] < V)
            m_hv = (o_v[:, None] < V) & m_k[None, :]
            p_v_new = v_new + o_t[:, None] * (H * V) + o_v[None, :]
            p_do = do + o_t[:, None] * (H * V) + o_v[None, :]
            if STATE_V_FIRST:
                p_h = h + o_v[:, None] * K + o_k[None, :]
                p_dh = dh + o_v[:, None] * K + o_k[None, :]
            else:
                p_h = h + o_v[:, None] + o_k[None, :] * V
                p_dh = dh + o_v[:, None] + o_k[None, :] * V
            p_dv = dv + o_t[:, None] * (H * V) + o_v[None, :]
            b_v_new = tl.load(p_v_new, mask=m_vv, other=0.0)
            b_do = tl.load(p_do, mask=m_vv, other=0.0)
            b_h = tl.load(p_h, mask=m_hv, other=0.0)
            b_dh = tl.load(p_dh, mask=m_hv, other=0.0)
            b_dv = tl.load(p_dv, mask=m_vv, other=0.0)

            b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
            b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dk)
            b_dw_flow = tl.dot(b_dv.to(b_v_new.dtype), b_h.to(b_v_new.dtype), b_dw_flow)
            tl.debug_barrier()

            if i_k == 0:
                p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
                p_dv2 = dv2 + o_t[:, None] * (H * V) + o_v[None, :]
                p_wg = w_gate + o_t[:, None] * (H * V) + o_v[None, :]
                p_dw_gate = dw + o_t[:, None] * (H * V) + o_v[None, :]

                b_v = tl.load(p_v, mask=m_vv, other=0.0)
                b_wg = tl.load(p_wg, mask=m_vv, other=0.0)
                # dA gets (w_gate * v) on the value side - the GDN-2 channel-wise twist.
                b_dA = tl.dot(b_dv, tl.trans(b_v * b_wg), b_dA)

                b_dvb = tl.dot(b_A, b_dv)
                b_dv2 = b_dvb * b_wg
                b_dw_gate = b_dvb * b_v

                tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_vv)
                tl.store(p_dw_gate, b_dw_gate.to(p_dw_gate.dtype.element_ty), mask=m_vv)

        b_gk_exp = exp2(b_g)
        b_gb = b_gk_exp * b_b
        b_dgk *= exp2(b_gn)
        b_dq = b_dq * b_gk_exp * scale
        b_dk = b_dk * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0)

        b_kg = b_k * b_gk_exp

        b_dw_flow = -b_dw_flow.to(b_A.dtype)
        # dA gets (b * exp(gk) * k) on the key side - the GDN-2 channel-wise twist.
        b_dA = tl.dot(b_dw_flow, tl.trans((b_kg * b_b).to(b_A.dtype)), b_dA)

        b_dkgb = tl.dot(b_A, b_dw_flow)
        p_db = db + o_t[:, None] * (H * K) + o_k[None, :]
        b_db_partial = b_dkgb * b_kg
        tl.store(p_db, b_db_partial.to(p_db.dtype.element_ty), mask=m_kk)

        p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
        b_q = tl.load(p_q, mask=m_kk, other=0.0)
        b_kdk = b_k * b_dk
        b_dgk += tl.sum(b_kdk, axis=0)
        b_dg = b_q * b_dq - b_kdk + m_last[:, None] * b_dgk + b_kg * b_dkgb * b_b
        b_dk = b_dk + b_dkgb * b_gb

        p_dq = dq + o_t[:, None] * (H * K) + o_k[None, :]
        p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
        p_dg = dg + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_kk)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_kk)
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_kk)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_dA = tl.where(m_A, b_dA, 0)
    b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
    b_dA = tl.where(m_A, -b_dA, 0)
    p_dA = dA + o_t[:, None] * (H * BT) + o_A[None, :]
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_dA)



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    else:
        torch.npu.synchronize()


def _chunk_indices(cu_seqlens, BT, device):
    # same layout as upstream prepare_chunk_indices: flat [i_n, i_c] pairs (x-fastest)
    lens = [int(cu_seqlens[i + 1] - cu_seqlens[i]) for i in range(len(cu_seqlens) - 1)]
    idx = [(n, c) for n, L in enumerate(lens) for c in range((L + BT - 1) // BT)]
    return torch.tensor(idx, dtype=torch.int32, device=device).reshape(-1)


def _launch_bwd_wy(q, k, v, v_new, g, b, w_gate, A, h, dh, do, dv, scale, cu_seqlens, v_first):
    # mirrors chunk_gdn2_bwd_wy_dqkg; BK/BV come from the autotune config (64/64)
    B, T, H, K = k.shape
    V, BT = v.shape[-1], A.shape[-1]
    chunk_indices, NT = None, triton.cdiv(T, BT)
    if cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT, k.device)
        NT = len(chunk_indices)
    dq = torch.empty_like(q, dtype=torch.float32)
    dk = torch.empty_like(k, dtype=torch.float32)
    dv2 = torch.empty_like(v)
    dg = torch.empty_like(g, dtype=torch.float32)
    db = torch.empty_like(b, dtype=torch.float32)
    dw = torch.empty_like(w_gate, dtype=torch.float32)
    dA = torch.empty_like(A, dtype=torch.float32)
    chunk_gdn2_bwd_kernel_wy_dqkg[(NT, B * H)](
        q=q, k=k, v=v, v_new=v_new, g=g, b=b, w_gate=w_gate, A=A, h=h, do=do, dh=dh,
        dv=dv, dv2=dv2, dq=dq, dk=dk, dg=dg, db=db, dw=dw, dA=dA,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, scale=scale, T=T, H=H, K=K, V=V,
        BT=BT, STATE_V_FIRST=v_first,
    )
    return dq, dk, dv2, db, dw, dg, dA


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_bwd_wy(q, k, v, v_new, g, b, w_gate, A, do, h, dh, dv, chunks, scale, dtype, v_first):
    # chunks: list of (chunk slot, batch idx, start, end); fp32 math on the dtype-valued inputs,
    # mirroring the kernel's roundings to the input dtype (h/do, v*w_gate, k*exp2(g)*b, -dv@h, M, M@A^T)
    BT = A.shape[-1]
    B, T, H, K = k.shape
    V = v.shape[-1]
    outs = [torch.zeros(*s) for s in [(B, T, H, K)] * 4 + [(B, T, H, V)] * 2 + [(B, T, H, BT)]]
    dq, dk, db, dg, dv2, dw, dA = outs
    lower = torch.tril(torch.ones(BT, BT, dtype=torch.bool), diagonal=-1)

    def pad(x, d):
        p = torch.zeros(BT, d)
        p[:len(x)] = x
        return p

    for slot, i, cs, ce in chunks:
        r = torch.arange(cs, ce)
        n = len(r)
        for hh in range(H):
            kf, gf = pad(k[i, r, :, hh].float(), K), pad(g[i, r, :, hh].float(), K)
            bf, qf = pad(b[i, r, :, hh].float(), K), pad(q[i, r, :, hh].float(), K)
            vf, vnf = pad(v[i, r, :, hh].float(), V), pad(v_new[i, r, :, hh].float(), V)
            wgf, dof, dvf = (pad(w_gate[i, r, :, hh].float(), V), pad(do[i, r, :, hh].float(), V),
                             pad(dv[i, r, :, hh].float(), V))
            h_f, dh_f = h[slot, hh].float(), dh[slot, hh].float()
            if not v_first:
                h_f, dh_f = h_f.t(), dh_f.t()             # -> [V, K]
            h_d, dh_d = h_f.to(dtype).float(), dh_f.to(dtype).float()
            gn = gf[n - 1]
            eg = torch.exp2(gf)                             # [BT, K]
            dqb = (dof @ h_d) * eg * scale
            valid = torch.zeros(BT, dtype=torch.bool)
            valid[:n] = True
            dkb = (vnf @ dh_d) * torch.where(valid[:, None], torch.exp2(gn[None] - gf), 0.0)
            dwr = -(dvf @ h_d).to(dtype).float()
            M = dvf @ (vf * wgf).to(dtype).float().t() + dwr @ ((kf * eg) * bf).to(dtype).float().t()
            ap = torch.zeros(BT, BT)
            ap[:n, :n] = A[i, r, hh, :n].float()
            x1 = torch.where(lower, M, 0.0).to(dtype).float() @ ap.t()
            dA[i, :, hh, :][r] = torch.where(lower, -(ap.t() @ x1.to(dtype).float()).t(), 0.0)[:n]
            dkgb = ap.t() @ dwr                             # [BT, K] = A^T @ (-dv@h)
            kg = kf * eg
            db[i, r, :, hh] = (dkgb * kg)[:n]
            last = torch.zeros(BT)
            last[n - 1] = 1.0
            dgk = (h_f * dh_f).sum(0) * torch.exp2(gn)
            dg[i, r, :, hh] = (qf * dqb - kf * dkb + last[:, None] * dgk[None] + kg * dkgb * bf)[:n]
            dk[i, r, :, hh] = (dkb + dkgb * (eg * bf))[:n]
            dq[i, r, :, hh] = dqb[:n]
            adv = ap.t() @ dvf                             # A^T @ dv
            dv2[i, r, :, hh] = (adv * wgf).to(dtype)[:n]
            dw[i, r, :, hh] = (adv * vf)[:n]
    return dq, dk, dv2, db, dw, dg, dA


# ===== launcher / PyTorch golden / 泛化性测试 =====
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_TOL = {"bf16": (3e-2, 3e-2), "fp16": (2e-2, 2e-2), "fp32": (1e-4, 1e-4)}


def _compare(out, ref, dtype, name):
    rtol, atol = _TOL[dtype]
    out = out.float().cpu()
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} vs {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol,
                               msg=lambda m: f"{name}: {m}")


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, V=48, cu=None, vf=False), id="bf16_partial_chunk"),
        pytest.param(dict(dtype="fp16", B=2, T=40, H=1, K=48, V=64, cu=None, vf=True), id="fp16_state_v_first"),
        pytest.param(dict(dtype="bf16", B=1, T=100, H=1, K=64, V=64, cu=[0, 33, 100], vf=False), id="bf16_varlen"),
    ],
)
def test_chunk_gdn2_bwd_kernel_wy_dqkg(case):
    dt, B, T, H, K, V = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"], case["V"]
    gen = torch.Generator().manual_seed(1042)
    BT, vf = 64, case["vf"]
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=DEVICE)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]

    def rnd(*shape, scale=0.5):
        return (torch.randn(*shape, generator=gen) * scale).to(DEVICE, dt)

    q, k, g = rnd(B, T, H, K), rnd(B, T, H, K), (-torch.rand(B, T, H, K, generator=gen)).to(DEVICE, dt)
    v, v_new, do, dv = rnd(B, T, H, V), rnd(B, T, H, V), rnd(B, T, H, V), rnd(B, T, H, V)
    b = torch.rand(B, T, H, K, generator=gen).to(DEVICE, dt)
    w_gate = torch.rand(B, T, H, V, generator=gen).to(DEVICE, dt)
    xinv = torch.eye(BT) + torch.tril(torch.randn(BT, BT, generator=gen) * 0.2, diagonal=-1)
    A = torch.zeros(B, T, H, BT)
    chunks = []
    for i, s, e in (seqs if cu is not None else [(i, 0, T) for i in range(B)]):
        for c in range((e - s + BT - 1) // BT):
            r = torch.arange(s + c * BT, min(e, s + (c + 1) * BT))
            A[i, r] = xinv[:len(r), None, :].expand(len(r), H, BT)
            chunks.append((len(chunks), i, int(r[0]), int(r[-1]) + 1))
    A = A.contiguous().to(DEVICE, dt)
    state_shape = (len(chunks), H, V, K) if vf else (len(chunks), H, K, V)
    h = (torch.randn(*state_shape, generator=gen) * 0.3).to(DEVICE)
    dh = (torch.randn(*state_shape, generator=gen) * 0.3).to(DEVICE)

    outs = _launch_bwd_wy(q, k, v, v_new, g, b, w_gate, A, h, dh, do, dv, K ** -0.5, cu, vf)
    _sync()
    names = ["dq", "dk", "dv", "db", "dw", "dg", "dA"]
    refs = _golden_bwd_wy(q.cpu(), k.cpu(), v.cpu(), v_new.cpu(), g.cpu(), b.cpu(), w_gate.cpu(), A.cpu(),
                          do.cpu(), h.cpu(), dh.cpu(), dv.cpu(), chunks, K ** -0.5, dt, vf)
    assert outs[2].dtype == dt and all(o.dtype == torch.float32 for o in outs[:2] + outs[3:])
    for name, out, ref in zip(names, outs, refs):
        _compare(out, ref, case["dtype"], name)


# ---------------------------------------------------------------------------
# 性能用例：复用 Q1TritonKernel/test_common.py 的 profiling_test（Q4 格式）
#   NPU  -> torch_npu.profiler，产出 ./result_dir/.../kernel_details.csv
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# 必须与精度用例的 parametrize 完全一致：同 shape、同数量、同顺序
_CASES = [
    pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, V=48, cu=None, vf=False), id="bf16_partial_chunk"),
    pytest.param(dict(dtype="fp16", B=2, T=40, H=1, K=48, V=64, cu=None, vf=True), id="fp16_state_v_first"),
    pytest.param(dict(dtype="bf16", B=1, T=100, H=1, K=64, V=64, cu=[0, 33, 100], vf=False), id="bf16_varlen"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=1042、同 dtype/数值范围）直接建在目标设备上。"""
    dt, B, T, H, K, V = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"], case["V"]
    BT, vf = 64, case["vf"]
    torch.manual_seed(1042)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=device)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]

    def rnd(*shape, scale=0.5):
        return (torch.randn(*shape, device=device) * scale).to(dt)

    q, k, g = rnd(B, T, H, K), rnd(B, T, H, K), (-torch.rand(B, T, H, K, device=device)).to(dt)
    v, v_new, do, dv = rnd(B, T, H, V), rnd(B, T, H, V), rnd(B, T, H, V), rnd(B, T, H, V)
    b = torch.rand(B, T, H, K, device=device).to(dt)
    w_gate = torch.rand(B, T, H, V, device=device).to(dt)
    xinv = torch.eye(BT, device=device) + torch.tril(torch.randn(BT, BT, device=device) * 0.2, diagonal=-1)
    A = torch.zeros(B, T, H, BT, device=device)
    n_chunks = 0
    for i, s, e in seqs:
        for c in range((e - s + BT - 1) // BT):
            r = torch.arange(s + c * BT, min(e, s + (c + 1) * BT), device=device)
            A[i, r] = xinv[:len(r), None, :].expand(len(r), H, BT)
            n_chunks += 1
    A = A.contiguous().to(dt)
    state_shape = (n_chunks, H, V, K) if vf else (n_chunks, H, K, V)
    h = torch.randn(*state_shape, device=device) * 0.3
    dh = torch.randn(*state_shape, device=device) * 0.3
    return q, k, v, v_new, g, b, w_gate, A, h, dh, do, dv, cu, vf


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_chunk_gdn2_bwd_kernel_wy_dqkg_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_bwd_wy。"""
    device = torch.device(DEVICE)
    device_type = device.type
    inputs = _make_perf_inputs(case, device)

    def fn_triton():
        _launch_bwd_wy(*inputs[:12], case["K"] ** -0.5, inputs[12], inputs[13])

    fn_triton()  # 预热一次（触发编译/autotune 缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
