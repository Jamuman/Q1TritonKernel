# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_bwd_kernel_dqk 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_o.py#L435
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L435 (commit c898686)
Semantics: gated_oja_rule 反向的 dq/dk 与注意力分数重算：A[t, s] = tril(scale * q[t] . k_new[s])（同 chunk 下三角含对角）；dq[t] = sum_v (do[t] * exp(gv[t]) * scale) . h[chunk][., v] + sum_s dA[t, s] * k_new[s]；dk[s] = sum_t dA[t, s] * q[t]（q 未乘 scale）。输入 q/k_new 为 [B, T, H, K]，h 为 [B*NT, H, K, V]，gv/do 为 [B, T, H, V]（gv 为 fp32 门控），dA 为 [B, T, H, BT]（chunk_oja_bwd_dA 的输出，v.dtype）；输出 A 为 [NK, B, T, H, BT]（上游对 NK 求和后作为 chunk_oja_bwd_dv_o 的 Aqk），dq/dk 与 q/k 同形状同 dtype。支持 varlen。
Generalization: bf16 尾块（T=50）、K=100（K 维尾块，NK=2 部分和）/V=96（两个 V 块）+ 非默认 scale、fp32 + chunk_size=32、fp16 varlen（cu=[0, 50, 93]）。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 autotune（num_warps x num_stages 共 6 个配置）缩小为 2 个合法配置（num_warps in {2, 4}，num_stages=2），key=['BT'] 不变，装饰器顺序与上游一致。exp / unflatten_program_id 为上游 fla/ops/utils/op.py 的逐行切片。dA 输入按 chunk_oja_bwd_kernel_dA 输出的稀疏结构（子块严格下方 + 子块内下三角）随机构造。fp32 容差 1e-3（fp32 reduction/TF32），bf16 3e-2，fp16 2e-2。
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
# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L422-L424 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L434-L521 -----
@triton.autotune(configs=[triton.Config({}, num_warps=num_warps, num_stages=num_stages) for num_warps in [2, 4] for num_stages in [2]], key=['BT'])
@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dqk(
    q,
    k,
    h,
    gv,
    A,
    dq,
    dk,
    dA,
    do,
    scale,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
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
    m_s = o_i[:, None] >= o_i[None, :]

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m_t = o_t < T
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    o_A = tl.arange(0, BT)
    m_AT = m_t[:, None] & (o_A[None, :] < BT)
    # [B, T, H, BT]
    p_q = q + (bos*H+i_h) * K + o_t[:, None] * (H*K) + o_k[None, :]
    p_k = k + (bos*H+i_h) * K + o_t[:, None] * (H*K) + o_k[None, :]
    p_A = A + ((i_k*all+bos)*H+i_h)*BT + o_t[:, None] * (H*BT) + o_A[None, :]
    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)

    b_A = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k))
    b_A = tl.where(m_s, b_A, 0.)
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_AT)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)

    # compute dq from do
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
        m_tv = m_t[:, None] & (o_v[None, :] < V)
        p_h = h + (i_tg * H + i_h) * K*V + o_v[:, None] + o_k[None, :] * V
        p_do = do + (bos*H+i_h)*V + o_t[:, None] * (H*V) + o_v[None, :]
        p_gv = gv + (bos*H+i_h)*V + o_t[:, None] * (H*V) + o_v[None, :]
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        b_gv = tl.load(p_gv, mask=m_tv, other=0.0)
        b_do = (b_do * exp(b_gv) * scale).to(b_do.dtype)
        b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)

    # compute dq and dk from dA
    p_dA = dA + (bos*H + i_h) * BT + o_t[:, None] * (H*BT) + o_A[None, :]
    p_dq = dq + (bos*H + i_h) * K + o_t[:, None] * (H*K) + o_k[None, :]
    p_dk = dk + (bos*H + i_h) * K + o_t[:, None] * (H*K) + o_k[None, :]
    # [BT, BT]
    b_dA = tl.load(p_dA, mask=m_AT, other=0.0)
    # [BT, BK]
    b_dq = tl.dot(b_dA.to(b_q.dtype), b_k, b_dq)
    b_dk = tl.dot(tl.trans(b_dA).to(b_q.dtype), b_q)

    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)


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

def _launch_dqk(q, k, h, gv, dA, do, scale, cu_seqlens=None, chunk_size=64):
    # 上游 chunk_oja_bwd_dqk 的启动逻辑；返回 (A[NK, B, T, H, BT], dq, dk)，上游再对 NK 求和得到 Aqk
    B, T, H, K = q.shape
    V = gv.shape[-1]
    BT, _, BV = _meta(T, V, chunk_size)
    BK = min(64, triton.next_power_of_2(K))
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NK = triton.cdiv(K, BK)
    dq, dk = torch.empty_like(q), torch.empty_like(k)
    A = dA.new_empty(NK, B, T, H, BT)
    grid = (NK * NT, B * H)
    chunk_oja_bwd_kernel_dqk[grid](
        q, k, h, gv, A, dq, dk, dA, do, scale,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        B=B, T=T, H=H, K=K, V=V, BT=BT, BK=BK, BV=BV
    )
    return A, dq, dk


def _rand_dA(segs, BT, BC, H, Tt, gen):
    # 与 chunk_oja_bwd_kernel_dA 输出同稀疏结构的 dA：仅子块严格下方与子块内下三角（含对角）非零
    dA = torch.zeros(Tt, H, BT)
    for bos, eos, _ in segs:
        for t in range((eos - bos + BT - 1) // BT):
            for i in range(BT // BC):
                r0, r1 = bos + t * BT + i * BC, min(bos + t * BT + (i + 1) * BC, eos)
                for j in range(i + 1):
                    blk = torch.randn(r1 - r0, H, BC, generator=gen) * (0.5 if j < i else 0.25)
                    if j == i:
                        blk = blk * (torch.arange(r1 - r0)[:, None] >= torch.arange(BC)[None, :])[:, :, None]
                    dA[r0:r1, :, j * BC:(j + 1) * BC] = blk
    return dA


def _golden_dqk(q, k, h, gv, dA, do, scale, segs, BT, dt):
    # CPU float64 复算（q/k/dq/dk 为 [Tt, H, K]，h 为 [NT, H, K, V]，gv/do 为 [Tt, H, V]，dA 为 [Tt, H, BT]）
    # A[t, s] = tril(scale * q[t] . k[s])；dq[t] = sum_v do[t] * exp(gv[t]) * scale * h[chunk][k, v] + sum_s dA[t, s] * k[s]
    # dk[s] = sum_t dA[t, s] * q[t]（q 未乘 scale）；scale*q 与 do*exp(gv)*scale 按 kernel 舍入回输入 dtype
    Tt, H, K = q.shape
    V = gv.shape[-1]
    dq, dk = torch.zeros(Tt, H, K, dtype=torch.float64), torch.zeros(Tt, H, K, dtype=torch.float64)
    A = torch.zeros(Tt, H, BT, dtype=torch.float64)
    for bos, eos, cb in segs:
        for t in range((eos - bos + BT - 1) // BT):
            s, e = bos + t * BT, min(bos + (t + 1) * BT, eos)
            qs = (q[s:e] * scale).to(dt).double().transpose(0, 1)
            ks = k[s:e].transpose(0, 1)
            d = dA[s:e].transpose(0, 1)
            A[s:e, :, :e - s] = torch.tril(qs @ ks.transpose(1, 2)).transpose(0, 1)
            ddo = (do[s:e] * gv[s:e].exp() * scale).to(dt).double().transpose(0, 1)
            dq[s:e] = (ddo @ h[cb + t].transpose(1, 2) + d @ ks).transpose(0, 1)
            dk[s:e] = (d.transpose(1, 2) @ qs).transpose(0, 1)
    return A, dq, dk


# ===== launcher / PyTorch golden / 泛化性测试 =====


_CASES = [
    dict(id="bf16_b1_t50_tail_h2_k64_v32_cs64", B=1, T=50, H=2, K=64, V=32, dt=torch.bfloat16, cs=64, scale=None, cu=None),
    dict(id="bf16_b2_t96_h1_k100_v96_ktail_scale1", B=2, T=96, H=1, K=100, V=96, dt=torch.bfloat16, cs=64, scale=1.0, cu=None),
    dict(id="fp32_b1_t20_h3_k48_v40_cs32", B=1, T=20, H=3, K=48, V=40, dt=torch.float32, cs=32, scale=0.1, cu=None),
    dict(id="fp16_varlen_cu0_50_93", B=1, T=93, H=2, K=64, V=64, dt=torch.float16, cs=64, scale=None, cu=[0, 50, 93]),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in _CASES])
def test_chunk_oja_bwd_kernel_dqk(case):
    B, T, H, K, V = (case[k] for k in ("B", "T", "H", "K", "V"))
    dt, cs, cu = case["dt"], case["cs"], case["cu"]
    scale = case["scale"] if case["scale"] is not None else K ** -0.5
    BT, BC, _ = _meta(T, V, cs)
    segs = _segments(cu, B, T, BT)
    gen = torch.Generator().manual_seed(2026)
    Tt = B * T
    q = torch.randn(Tt, H, K, generator=gen).to(dt)
    k = torch.randn(Tt, H, K, generator=gen).to(dt)
    NT = segs[-1][2] + (segs[-1][1] - segs[-1][0] + BT - 1) // BT
    h = (torch.randn(NT, H, K, V, generator=gen) * 0.5).to(dt)
    gv = _gate(-torch.rand(Tt, H, V, generator=gen) * 0.5, segs, BT)
    do = (torch.randn(Tt, H, V, generator=gen) * 0.5).to(dt)
    dA = _rand_dA(segs, BT, BC, H, Tt, gen).to(dt)
    A_ref, dq_ref, dk_ref = _golden_dqk(q.double(), k.double(), h.double(), gv.double(), dA.double(), do.double(),
                                        scale, segs, BT, dt)

    cu_d = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    A, dq, dk = _launch_dqk(q.view(B, T, H, K).to(DEVICE), k.view(B, T, H, K).to(DEVICE), h.to(DEVICE),
                            gv.view(B, T, H, V).to(DEVICE), dA.view(B, T, H, BT).to(DEVICE),
                            do.view(B, T, H, V).to(DEVICE), scale, cu_d, cs)
    _sync()
    assert A.shape[-4:] == (B, T, H, BT) and A.dtype == dt
    assert dq.shape == (B, T, H, K) and dk.shape == (B, T, H, K) and dq.dtype == dt and dk.dtype == dt
    A = A.float().sum(0)
    assert torch.isfinite(A).all() and torch.isfinite(dq.float()).all() and torch.isfinite(dk.float()).all()
    rtol, atol = _tol(dt)
    for act, ref in zip((A.cpu(), dq.float().cpu(), dk.float().cpu()), (A_ref, dq_ref, dk_ref)):
        torch.testing.assert_close(act.view(Tt, H, -1), ref.float().view(Tt, H, -1), rtol=rtol, atol=atol)
