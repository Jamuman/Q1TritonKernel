# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_fwd_intra 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_o.py#L120
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L120 (commit c898686)
Semantics: gated_oja_rule chunk 前向的 intra 部分：在 inter kernel 写出的 o 上原地累加 chunk 内（BT=64 等分块，子块 BC=16）的注意力输出。o[r] += sum_{后续子块 c} A[r, c] * v[c] * exp(gn - gv[c]) 再乘 exp(gv[r] - gn)，加上子块内 sum_{j <= r} A[r, j] * v[j] * exp(gv[r] - gv[j])，其中 gn 为子块首行的 gv，A 为 [B, T, H, BT] 的下三角注意力分数（q.dtype），v/gv 为 [B, T, H, V]，o 为 [B, T, H, V]（读取后累加再写回）。支持 varlen。
Generalization: bf16 两个 chunk 且含尾块（T=100）、V=100（V 维尾块）+ chunk_size=32（BT=32, NC=2）、fp32 + chunk_size=16（BC=BT=16, NC=1，仅子块内路径）、fp16 varlen（cu=[0, 50, 93]）。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: kernel 无 autotune，启动配置沿用上游（num_warps=4, num_stages=2）。exp 为上游 fla/ops/utils/op.py 的逐行切片。输入 A 与 o 的 inter 部分由 torch 按上游 inter kernel 的契约构造（A 为 scale*q@k^T 的下三角并舍入到 q.dtype）。fp32 容差 1e-3（fp32 reduction/TF32），bf16 3e-2，fp16 2e-2。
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
# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L116-L200 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})
@triton.jit(do_not_specialize=['T'])
def chunk_oja_fwd_intra(
    v,
    gv,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NV = tl.cdiv(V, BV)
    i_v, i_c, i_bh = tl.program_id(0).to(tl.int64) % NV, tl.program_id(0).to(tl.int64) // NV, tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // NG
    i_t, i_i = i_c // NC, i_c % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    if i_t * BT + i_i * BC >= T:
        return

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    m_rv = (o_r[:, None] < T) & (o_v[None, :] < V)
    p_g = gv + (bos * H + i_h) * V + o_r[:, None] * (H*V) + o_v[None, :]
    p_gn = gv + (bos + min(i_t * BT + i_i * BC, T)) * H*V + i_h * V + o_v
    # [BV,]
    b_gn = tl.load(p_gn, mask=m_v, other=0)
    # [BC, BV]
    b_o = tl.zeros([BC, BV], dtype=tl.float32)
    for i_j in range(0, i_i):
        o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_Aj = i_j * BC + tl.arange(0, BC)
        m_jv = (o_j[:, None] < T) & (o_v[None, :] < V)
        m_A = (o_r[:, None] < T) & (o_Aj[None, :] < BT)
        p_A = A + (bos*HQ+i_hq) * BT + o_r[:, None] * (HQ*BT) + o_Aj[None, :]
        p_v = v + (bos*H+i_h) * V + o_j[:, None] * (H*V) + o_v[None, :]
        p_gv = gv + (bos*H+i_h) * V + o_j[:, None] * (H*V) + o_v[None, :]
        # [BC, BV]
        b_v = tl.load(p_v, mask=m_jv, other=0.0)
        b_gv = tl.load(p_gv, mask=m_jv, other=0.0)
        b_vg = (b_v * exp(b_gn[None, :] - b_gv)).to(b_v.dtype)
        # [BC, BC]
        b_A = tl.load(p_A, mask=m_A, other=0.0)
        b_o = tl.dot(b_A, b_vg.to(b_A.dtype), b_o)
    # [BC, BV]
    b_g = tl.load(p_g, mask=m_rv, other=0.0)
    b_o *= exp(b_g - b_gn[None, :])

    o_i = tl.arange(0, BC)
    o_A = (bos + i_t * BT + i_i * BC + tl.arange(0, BC)) * HQ*BT + i_hq * BT + i_i * BC
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        p_vj = v + (bos + i_t * BT + i_i * BC + j) * H*V + i_h * V + o_v
        p_gvj = gv + (bos + i_t * BT + i_i * BC + j) * H*V + i_h * V + o_v
        # [BC,]
        b_A = tl.load(A + o_A + j, mask=m_A, other=0)
        # [BV,]
        b_v = tl.load(p_vj, mask=m_v, other=0).to(tl.float32)
        b_gv = tl.load(p_gvj, mask=m_v, other=0).to(tl.float32)
        # [BC, BV]
        b_vg = b_v[None, :] * exp(b_g - b_gv[None, :])
        # avoid 0 * inf = inf
        b_o += tl.where(o_i[:, None] >= j, b_A[:, None] * b_vg, 0.)
    p_o = o + (bos*HQ + i_hq) * V + o_r[:, None] * (HQ*V) + o_v[None, :]
    b_o += tl.load(p_o, mask=m_rv, other=0.0)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_rv)


# ----- upstream_repos/flash-linear-attention/fla/ops/utils/op.py#L44-L45 -----
    @triton.jit
    def exp(x): return tl.exp(x.to(tl.float32))



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host helpers（上游 launcher 的分块参数 / chunk 索引表 / 序列切分）=====
def _meta(T, V, chunk_size):
    # BT/BC/BV 与上游各 launcher 的取法一致
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    return BT, min(16, BT), min(64, triton.next_power_of_2(V))


def _chunk_indices(cu_seqlens, BT):
    # 等价于上游 prepare_chunk_indices：每个 chunk 的 (序列号, 块内序号)
    lens = torch.diff(cu_seqlens)
    counts = (lens + (BT - 1)) // BT
    seg = torch.repeat_interleave(torch.arange(counts.numel(), device=cu_seqlens.device), counts)
    start = torch.cumsum(counts, 0) - counts
    intra = torch.arange(seg.numel(), device=cu_seqlens.device) - start[seg]
    return torch.stack([seg, intra], 1).to(cu_seqlens)


def _segments(cu, B, T, BT):
    # 每个序列的 (bos, eos, 该序列首个 chunk 在 h 中的下标)；非 varlen 时各 batch 元素视为独立序列
    bounds = [(b * T, (b + 1) * T) for b in range(B)] if cu is None else list(zip(cu[:-1], cu[1:]))
    segs, base = [], 0
    for bos, eos in bounds:
        segs.append((bos, eos, base))
        base += (eos - bos + BT - 1) // BT
    return segs


def _gate(g, segs, BT):
    # chunk 内累加的 non-positive gate（与上游 chunk_local_cumsum 的输出布局一致），g: [Tt, H, V]
    H, V = g.shape[1], g.shape[2]
    gv = torch.empty_like(g)
    for bos, eos, _ in segs:
        x, pad = g[bos:eos], (-(eos - bos)) % BT
        if pad:
            x = torch.cat([x, torch.zeros(pad, H, V, dtype=g.dtype)])
        gv[bos:eos] = x.view(-1, BT, H, V).cumsum(1).reshape(-1, H, V)[:eos - bos]
    return gv


def _sync():
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _tol(dt):
    # fp32: 1e-3（fp32 的 tl.dot 在 CUDA 上可能走 TF32，且为 K/V 维 reduction）；
    # bf16/fp16 输入：低精度中间量舍入主导误差，即使输出为 fp32 也按输入精度给容差
    if dt == torch.float32:
        return 1e-3, 1e-3
    if dt == torch.bfloat16:
        return 3e-2, 3e-2
    return 2e-2, 2e-2


# ===== launcher / PyTorch golden / 泛化性测试 =====

def _launch_intra(v, gv, o, A, cu_seqlens=None, chunk_size=64):
    # 上游 chunk_oja_fwd_o 的 intra 启动逻辑：在 inter 写出的 o 上原地累加 chunk 内注意力部分
    B, T, H, V = v.shape
    HQ = o.shape[2]
    BT, BC, BV = _meta(T, V, chunk_size)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)

    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT * NC, B * HQ)
    chunk_oja_fwd_intra[grid](
        v, gv, o, A,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        T=T, HQ=HQ, H=H, V=V, BT=BT, BC=BC, BV=BV, NC=NC, NG=HQ // H,
        num_warps=4, num_stages=2
    )
    return o


def _inter_ref(q, k, h, gv, segs, BT, scale):
    # inter 部分的 fp32 参考（A 与 o_inter 均按上游 dtype 舍入），用于构造 intra kernel 的输入 A / o
    Tt, H, K = q.shape
    V = gv.shape[-1]
    o = torch.zeros(Tt, H, V)
    A = torch.zeros(Tt, H, BT)
    for bos, eos, cb in segs:
        for t in range((eos - bos + BT - 1) // BT):
            s, e = bos + t * BT, min(bos + (t + 1) * BT, eos)
            qs, ks = (q[s:e].float() * scale).to(q.dtype).float().transpose(0, 1), k[s:e].float().transpose(0, 1)
            o[s:e] = ((qs @ h[cb + t].float()) * gv[s:e].exp()).transpose(0, 1)
            A[s:e, :, :e - s] = torch.tril(qs @ ks.transpose(1, 2)).transpose(0, 1)
    return o, A


def _golden_intra(v, gv, A, segs, BT, BC, vd):
    # CPU float64 复算 chunk 内注意力增量；v/gv: [Tt, H, V]，A: [Tt, H, BT]（A.dtype 的取值）
    Tt, H, V = v.shape
    out = torch.zeros(Tt, H, V, dtype=torch.float64)
    NC = BT // BC
    for bos, eos, cb in segs:
        for t in range((eos - bos + BT - 1) // BT):
            for i in range(NC):
                s, e = bos + t * BT + i * BC, min(bos + t * BT + (i + 1) * BC, eos)
                if s >= eos:
                    continue
                n, gn, gr = e - s, gv[s], gv[s:e]
                acc = torch.zeros(n, H, V, dtype=torch.float64)
                for j in range(i):
                    r0, r1 = bos + t * BT + j * BC, min(bos + t * BT + (j + 1) * BC, eos)
                    vg = (v[r0:r1] * (gn[None] - gv[r0:r1]).exp()).to(vd).double()
                    Aj = A[s:e, :, t * BT + j * BC:t * BT + j * BC + r1 - r0].transpose(0, 1)
                    acc += (Aj @ vg.transpose(0, 1)).transpose(0, 1)
                acc *= (gr - gn[None]).exp()
                Ar = A[s:e, :, t * BT + i * BC:t * BT + i * BC + n]
                for j in range(n):
                    acc += (torch.arange(n) >= j)[:, None, None] * Ar[:, :, j][:, :, None] * (v[s + j] * (gr - gv[s + j]).exp())[None]
                out[s:e] = acc
    return out


# ===== launcher / PyTorch golden / 泛化性测试 =====


_CASES = [
    dict(id="bf16_b1_t100_h2_v64_cs64", B=1, T=100, H=2, V=64, dt=torch.bfloat16, cs=64, cu=None),
    dict(id="bf16_b1_t70_h2_v100_cs32", B=1, T=70, H=2, V=100, dt=torch.bfloat16, cs=32, cu=None),
    dict(id="fp32_b2_t48_h1_v40_cs16", B=2, T=48, H=1, V=40, dt=torch.float32, cs=16, cu=None),
    dict(id="fp16_varlen_cu0_50_93", B=1, T=93, H=2, V=64, dt=torch.float16, cs=64, cu=[0, 50, 93]),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in _CASES])
def test_chunk_oja_fwd_intra(case):
    B, T, H, V = (case[k] for k in ("B", "T", "H", "V"))
    dt, cs, cu = case["dt"], case["cs"], case["cu"]
    K, scale = 32, 0.5
    BT, BC, _ = _meta(T, V, cs)
    segs = _segments(cu, B, T, BT)
    gen = torch.Generator().manual_seed(2026)
    Tt = B * T
    q = torch.randn(Tt, H, K, generator=gen).to(dt)
    k = torch.randn(Tt, H, K, generator=gen).to(dt)
    NT = segs[-1][2] + (segs[-1][1] - segs[-1][0] + BT - 1) // BT
    h = (torch.randn(NT, H, K, V, generator=gen) * 0.5).to(dt)
    v = (torch.randn(Tt, H, V, generator=gen) * 0.5).to(dt)
    gv = _gate(-torch.rand(Tt, H, V, generator=gen) * 0.5, segs, BT)
    # 与上游一致：A / o 的 inter 部分由 inter kernel 写出（A 为 q.dtype 的下三角注意力分数），再由本 kernel 累加
    o_in, A = _inter_ref(q, k, h, gv, segs, BT, scale)
    o_in, A = o_in.to(dt), A.to(dt)
    o_ref = (o_in.double() + _golden_intra(v.double(), gv.double(), A.double(), segs, BT, BC, dt)).to(dt)

    cu_d = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    o = _launch_intra(v.view(B, T, H, V).to(DEVICE), gv.view(B, T, H, V).to(DEVICE), o_in.view(B, T, H, V).to(DEVICE).clone(),
                      A.view(B, T, H, BT).to(DEVICE), cu_d, cs)
    _sync()
    assert o.shape == (B, T, H, V) and o.dtype == dt
    assert torch.isfinite(o.float()).all()
    rtol, atol = _tol(dt)
    torch.testing.assert_close(o.float().cpu().view(Tt, H, V), o_ref.float(), rtol=rtol, atol=atol)
