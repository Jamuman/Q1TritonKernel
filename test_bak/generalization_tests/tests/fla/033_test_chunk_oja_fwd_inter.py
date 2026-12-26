# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_fwd_inter 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_o.py#L35
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L35 (commit c898686)
Semantics: gated_oja_rule chunk 前向的 inter 部分：每个 chunk 内 o[t, v] = ((scale*q[t]) @ h[chunk]) * exp(gv[t, v])，A[t, s] = scale*q[t].k[s]（同 chunk 内 s <= t 的下三角，含对角）。q/k 为 [B, T, H, K]，h 为 [NT, H, K, V] 的 chunk 状态，gv 为 [B, T, H, V] 的 chunk 内累加门控（fp32，<= 0），o 为 [B, T, H, V]，A 为 [B, T, H, BT]。上游 chunk_oja_fwd_o 先调用本 kernel 写出 o 与 A，再由 intra kernel 累加 chunk 内注意力部分。支持 varlen（cu_seqlens + chunk_indices）。GQA 在公开接口中被禁止（HQ == H == HV，NG = 1），用例沿用该约束。
Generalization: bf16 尾块（T=50 < BT=64）、K=80/V=100 的 K/V 尾部与非默认 scale、fp16 + chunk_size=32（T=20 时 BT 收缩为 32）、bf16 varlen（cu=[0, 50, 93]）。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 autotune（BK/BV/num_warps/num_stages 共 72 个配置）缩小为 8 个合法配置（BK/BV in {32, 64}，num_warps in {2, 4}，num_stages=2），key=['BT'] 不变，数学语义不变；装饰器顺序（heuristics -> autotune -> jit）与上游一致。exp / unflatten_program_id 为上游 fla/ops/utils/op.py 的逐行切片。fp32 容差 1e-3：fp32 的 tl.dot 在 CUDA 上可能走 TF32 且为 K 维 reduction；bf16 3e-2、fp16 2e-2。gv 为按 chunk 累加的 non-positive 门控（取值 >= -0.5*BT），避免 exp 溢出。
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
# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L20-L22 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L34-L113 -----
@triton.autotune(configs=[triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages) for BK in [32, 64] for BV in [32, 64] for num_warps in [2, 4] for num_stages in [2]], key=['BT'])
@triton.jit(do_not_specialize=['T'])
def chunk_oja_fwd_inter(
    q,
    k,
    h,
    gv,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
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
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // NG
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_kt = (o_k[:, None] < K) & m_t[None, :]
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_q = q + (bos * HQ + i_hq) * K + o_t[:, None] * (HQ*K) + o_k[None, :]
        p_k = k + (bos * H + i_h) * K + o_k[:, None] + o_t[None, :] * (H*K)
        p_h = h + (i_tg * H + i_h) * K*V + o_k[:, None] * V + o_v[None, :]

        # [BT, BK]
        b_q = tl.load(p_q, mask=m_tk, other=0.0)
        b_q = (b_q * scale).to(b_q.dtype)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_kt, other=0.0)
        # [BK, BV]
        b_h = tl.load(p_h, mask=m_kv, other=0.0)
        # [BT, BV]
        b_o = tl.dot(b_q.to(b_h.dtype), b_h, b_o)
        # [BT, BT]
        b_A = tl.dot(b_q, b_k.to(b_q.dtype), b_A)
    p_g = gv + (bos * H + i_h) * V + o_t[:, None] * (H*V) + o_v[None, :]
    p_o = o + (bos * HQ + i_hq) * V + o_t[:, None] * (HQ*V) + o_v[None, :]
    o_A = tl.arange(0, BT)
    m_AT = m_t[:, None] & (o_A[None, :] < BT)
    p_A = A + (bos * HQ + i_hq) * BT + o_t[:, None] * (HQ*BT) + o_A[None, :]
    # [BT, BV]
    b_g = tl.load(p_g, mask=m_tv, other=0.0)
    b_o = b_o * exp(b_g)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)

    # [BT, BT]
    b_A = tl.where(m_s, b_A, 0.)
    if i_v == 0:
        tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_AT)


# ----- upstream_repos/flash-linear-attention/fla/ops/utils/op.py#L22-L29 -----
@triton.jit
def unflatten_program_id(X: tl.constexpr, Y: tl.constexpr = None):
    """Recover int64 x-fastest 2D/3D indices without using CUDA's limited y/z grid dimensions."""
    pid = tl.program_id(0).to(tl.int64)
    if Y is None:
        return pid % X, pid // X
    else:
        return pid % X, (pid // X) % Y, pid // (X * Y)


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


def _launch_inter(q, k, h, gv, scale, cu_seqlens=None, chunk_size=64):
    # 上游 chunk_oja_fwd_o 的 inter 启动逻辑（o 的 dtype 取 q.dtype，与 v.dtype 相同时一致）
    B, T, H, K = k.shape
    V, HQ = gv.shape[-1], q.shape[2]
    BT, _, _ = _meta(T, V, chunk_size)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = gv.new_empty(B, T, HQ, V, dtype=q.dtype)
    A = q.new_empty(B, T, HQ, BT)

    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT, B * HQ)
    chunk_oja_fwd_inter[grid](
        q, k, h, gv, o, A,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, scale=scale,
        T=T, HQ=HQ, H=H, K=K, V=V, BT=BT, NG=HQ // H
    )
    return o, A


def _golden_inter(q, k, h, gv, segs, BT):
    # CPU float64 复算：o[t, v] = (scale * q[t] @ h[chunk]) * exp(gv[t, v])，A[t, s] = scale * q[t] . k[s] (s <= t 同 chunk)
    # q: [Tt, H, K]（已按 q.dtype 舍入），k: [Tt, H, K]，h: [NT, H, K, V]，gv: [Tt, H, V]
    Tt, H, K = q.shape
    V, NT = gv.shape[-1], h.shape[0]
    o = torch.zeros(Tt, H, V, dtype=torch.float64)
    A = torch.zeros(Tt, H, BT, dtype=torch.float64)
    for bos, eos, cb in segs:
        for t in range((eos - bos + BT - 1) // BT):
            s, e = bos + t * BT, min(bos + (t + 1) * BT, eos)
            qs, ks = q[s:e].transpose(0, 1), k[s:e].transpose(0, 1)
            o[s:e] = ((qs @ h[cb + t]) * gv[s:e].exp()).transpose(0, 1)
            a = torch.tril(qs @ ks.transpose(1, 2))
            A[s:e, :, :e - s] = a.transpose(0, 1)
    return o, A


# ===== launcher / PyTorch golden / 泛化性测试 =====


_CASES = [
    dict(id="bf16_b1_t50_tail_h2_k64_v32_cs64", B=1, T=50, H=2, K=64, V=32, dt=torch.bfloat16, cs=64, scale=None, cu=None),
    dict(id="bf16_b2_t96_h1_k80_v100_kvtail_scale1", B=2, T=96, H=1, K=80, V=100, dt=torch.bfloat16, cs=64, scale=1.0, cu=None),
    dict(id="fp16_b1_t20_h3_k32_v48_cs32_scale0.1", B=1, T=20, H=3, K=32, V=48, dt=torch.float16, cs=32, scale=0.1, cu=None),
    dict(id="bf16_varlen_cu0_50_93", B=1, T=93, H=2, K=64, V=64, dt=torch.bfloat16, cs=64, scale=None, cu=[0, 50, 93]),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in _CASES])
def test_chunk_oja_fwd_inter(case):
    B, T, H, K, V = (case[k] for k in ("B", "T", "H", "K", "V"))
    dt, cs, cu = case["dt"], case["cs"], case["cu"]
    scale = case["scale"] if case["scale"] is not None else K ** -0.5
    BT, _, _ = _meta(T, V, cs)
    segs = _segments(cu, B, T, BT)
    gen = torch.Generator().manual_seed(2026)
    Tt = B * T
    q = torch.randn(Tt, H, K, generator=gen).to(dt)
    k = torch.randn(Tt, H, K, generator=gen).to(dt)
    NT = segs[-1][2] + (segs[-1][1] - segs[-1][0] + BT - 1) // BT
    h = (torch.randn(NT, H, K, V, generator=gen) * 0.5).to(dt)
    gv = _gate(-torch.rand(Tt, H, V, generator=gen) * 0.5, segs, BT)
    # kernel 先把 scale * q 舍入回 q.dtype，golden 采用同样的舍入
    o_ref, A_ref = _golden_inter((q.double() * scale).to(dt).double(), k.double(), h.double(), gv.double(), segs, BT)

    cu_d = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    o, A = _launch_inter(
        q.view(B, T, H, K).to(DEVICE), k.view(B, T, H, K).to(DEVICE), h.to(DEVICE),
        gv.view(B, T, H, V).to(DEVICE), scale, cu_d, cs
    )
    _sync()
    assert o.shape == (B, T, H, V) and o.dtype == dt
    assert A.shape == (B, T, H, BT) and A.dtype == dt
    assert torch.isfinite(o.float()).all()
    rtol, atol = _tol(dt)
    torch.testing.assert_close(o.float().cpu().view(Tt, H, V), o_ref.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(A.float().cpu().view(Tt, H, BT), A_ref.float(), rtol=rtol, atol=atol)
