# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_bwd_kernel_dv_o 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_o.py#L583
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L583 (commit c898686)
Semantics: gated_oja_rule 反向的 dv / 门控梯度：对子块（BC=16）内行 r（gn 为子块末行的 gv），dv[r] += sum_{后续子块 c} Aqk[c, r] * do[c] * exp(gv[c] - gn) * exp(gn - gv[r])，以及子块内 sum_{j >= r} Aqk[j, r] * do[j] * exp(gv[j] - gv[r])；输出 dv2 = dv + 增量（fp32），dg = o * do - v * dv2（gv.dtype）。输入 v/o/do 为 [B, T, H, V]，gv 为 [B, T, H, V]（fp32 门控），Aqk 为 [B, T, H, BT] 的 chunk 内下三角注意力分数（v.dtype），dv 为 [B, T, H, V] 的 fp32 中间梯度（chunk_oja_bwd_dvwg_h 的输出）。支持 varlen。
Generalization: bf16 尾块（T=50）、V=100（V 维尾块）、fp32 + chunk_size=32（BT=32, NC=2）、fp16 varlen（cu=[0, 50, 93]）。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: kernel 无 autotune，启动配置沿用上游（num_warps=4, num_stages=2）。exp 为上游 fla/ops/utils/op.py 的逐行切片。Aqk 按 chunk 内下三角结构随机构造（与 chunk_oja_bwd_dqk 输出同形状/dtype/稀疏性）。输出为 fp32，但 do * exp(gv - gn) 等中间量按 kernel 舍入到 A.dtype，故容差按输入精度：fp32 1e-3（fp32 reduction/TF32），bf16 3e-2，fp16 2e-2。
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
# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L579-L679 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})
@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dv_o(
    v,
    g,
    o,
    A,
    do,
    dv,
    dv2,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NV = tl.cdiv(V, BV)
    i_v, i_c, i_bh = tl.program_id(0).to(tl.int64) % NV, tl.program_id(0).to(tl.int64) // NV, tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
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
    p_gv = g + (bos*H+i_h)*V + o_r[:, None] * (H*V) + o_v[None, :]
    p_gn = g + (bos + min(i_t * BT + i_i * BC + BC, T)-1)*H*V + i_h*V + o_v
    # [BV,]
    b_gn = tl.load(p_gn, mask=m_v, other=0)
    # [BC, BV]
    b_gv = tl.load(p_gv, mask=m_rv, other=0.0)
    b_dvg = tl.zeros([BC, BV], dtype=tl.float32)
    for i_j in range(i_i + 1, NC):
        o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_Ai = i_i * BC + tl.arange(0, BC)
        m_jv = (o_j[:, None] < T) & (o_v[None, :] < V)
        m_A = (o_Ai[:, None] < BT) & (o_j[None, :] < T)
        p_g = g + (bos*H+i_h) * V + o_j[:, None] * (H*V) + o_v[None, :]
        p_A = A + (bos*H+i_h) * BT + o_Ai[:, None] + o_j[None, :] * (H*BT)
        p_do = do + (bos*H+i_h) * V + o_j[:, None] * (H*V) + o_v[None, :]
        # [BC, BV]
        b_g = tl.load(p_g, mask=m_jv, other=0.0)
        # padded rows load g=0, so mask their decay before it can produce 0 * inf
        b_do = tl.load(p_do, mask=m_jv, other=0.0) * tl.where(m_jv, exp(b_g - b_gn[None, :]), 0.0)
        # [BC, BC]
        b_A = tl.load(p_A, mask=m_A, other=0.0)
        # [BC, BV]
        b_dvg = tl.dot(b_A, b_do.to(b_A.dtype), b_dvg)
    b_dv = b_dvg * exp(b_gn[None, :] - b_gv)

    o_i = tl.arange(0, BC)
    o_c = i_i * BC + tl.arange(0, BC)

    p_g = g + (bos + i_t * BT + i_i * BC) * H*V + i_h * V + o_v
    p_A = A + (bos + i_t*BT + i_i*BC) * H*BT + i_h * BT + o_c
    p_do = do + (bos + i_t*BT + i_i*BC) * H*V + i_h * V + o_v
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        # [BC,]
        b_A = tl.load(p_A)
        # [BV,]
        b_g = tl.load(p_g, mask=m_v, other=0)
        b_do = tl.load(p_do, mask=m_v, other=0)
        # [BC, BV]
        m_i = o_i[:, None] <= j
        b_dv += tl.where(m_i, exp(b_g[None, :] - b_gv) * b_A[:, None] * b_do[None, :], 0.)

        p_g += H * V
        p_A += H * BT
        p_do += H * V
    p_o = o + (bos*H+i_h)*V + o_r[:, None] * (H*V) + o_v[None, :]
    p_v = v + (bos*H+i_h)*V + o_r[:, None] * (H*V) + o_v[None, :]
    p_do = do + (bos*H+i_h)*V + o_r[:, None] * (H*V) + o_v[None, :]
    p_dv = dv + (bos*H+i_h)*V + o_r[:, None] * (H*V) + o_v[None, :]
    p_dv2 = dv2 + (bos*H+i_h)*V + o_r[:, None] * (H*V) + o_v[None, :]
    p_dg = dg + (bos*H+i_h)*V + o_r[:, None] * (H*V) + o_v[None, :]

    b_o = tl.load(p_o, mask=m_rv, other=0.0).to(tl.float32)
    b_v = tl.load(p_v, mask=m_rv, other=0.0).to(tl.float32)
    b_do = tl.load(p_do, mask=m_rv, other=0.0).to(tl.float32)
    b_dv = b_dv + tl.load(p_dv, mask=m_rv, other=0.0).to(tl.float32)
    b_dg = b_o * b_do - b_v * b_dv
    tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), mask=m_rv)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_rv)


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

def _launch_dv_o(v, gv, o, A, dv, do, cu_seqlens=None, chunk_size=64):
    # 上游 chunk_oja_bwd_dv_o 的启动逻辑；返回 (dv2: fp32, dgv: gv.dtype)
    B, T, H, V = v.shape
    BT, BC, BV = _meta(T, V, chunk_size)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    dv2 = torch.empty_like(v, dtype=torch.float)
    dgv = torch.empty_like(gv)

    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT * NC, B * H)
    chunk_oja_bwd_kernel_dv_o[grid](
        v=v, g=gv, o=o, A=A, do=do, dv=dv, dv2=dv2, dg=dgv,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        T=T, H=H, V=V, BT=BT, BC=BC, BV=BV, NC=NC,
        num_warps=4, num_stages=2
    )
    return dv2, dgv


def _rand_Aqk(segs, BT, H, Tt, gen):
    # 与 Aqk 同稀疏结构的 A：同 chunk 内下三角（含对角）非零
    A = torch.zeros(Tt, H, BT)
    for bos, eos, _ in segs:
        for t in range((eos - bos + BT - 1) // BT):
            s, e = bos + t * BT, min(bos + (t + 1) * BT, eos)
            l = e - s
            A[s:e, :, :l] = torch.randn(l, H, l, generator=gen) * torch.tril(torch.ones(l, l))[None]
    return A


def _golden_dv_o(v, gv, o, A, do, dv_in, segs, BT, BC, Adt):
    # CPU float64 复算。对子块 i 的行 r（gn 为子块末行的 gv）：
    #   跨子块：dv[r] += sum_{后续子块 c} A[c, r] * (do[c] * exp(gv[c] - gn)) * exp(gn - gv[r])
    #   子块内：dv[r] += sum_{j >= r} A[j, r] * do[j] * exp(gv[j] - gv[r])
    # dv2 = dv + 上述增量；dg = o * do - v * dv2。do * exp(gv - gn) 按 kernel 舍入到 A.dtype
    Tt, H, V = v.shape
    dv = dv_in.double().clone()
    NC = BT // BC
    for bos, eos, cb in segs:
        for t in range((eos - bos + BT - 1) // BT):
            for i in range(NC):
                s, e = bos + t * BT + i * BC, min(bos + t * BT + (i + 1) * BC, eos)
                if s >= eos:
                    continue
                n, gn = e - s, gv[min(s + BC, eos) - 1]
                acc = torch.zeros(n, H, V, dtype=torch.float64)
                for j in range(i + 1, NC):
                    r0, r1 = bos + t * BT + j * BC, min(bos + t * BT + (j + 1) * BC, eos)
                    if r0 >= eos:
                        continue
                    ddo = (do[r0:r1] * (gv[r0:r1] - gn[None]).exp()).to(Adt).double()
                    Aj = A[r0:r1, :, t * BT + i * BC:t * BT + i * BC + n]
                    acc += (Aj.transpose(0, 1).transpose(1, 2) @ ddo.transpose(0, 1)).transpose(0, 1)
                acc *= (gn[None] - gv[s:e]).exp()
                for j in range(n):
                    acc += (torch.arange(n) <= j)[:, None, None] * (gv[s + j] - gv[s:e]).exp() \
                        * A[s + j, :, i * BC:i * BC + n][:, None] * do[s + j][None]
                dv[s:e] += acc
    return dv, o * do - v * dv


# ===== launcher / PyTorch golden / 泛化性测试 =====


_CASES = [
    dict(id="bf16_b1_t50_tail_h2_v32_cs64", B=1, T=50, H=2, V=32, dt=torch.bfloat16, cs=64, cu=None),
    dict(id="bf16_b2_t64_h1_v100_vtail", B=2, T=64, H=1, V=100, dt=torch.bfloat16, cs=64, cu=None),
    dict(id="fp32_b1_t20_h3_v48_cs32", B=1, T=20, H=3, V=48, dt=torch.float32, cs=32, cu=None),
    dict(id="fp16_varlen_cu0_50_93", B=1, T=93, H=2, V=64, dt=torch.float16, cs=64, cu=[0, 50, 93]),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in _CASES])
def test_chunk_oja_bwd_kernel_dv_o(case):
    B, T, H, V = (case[k] for k in ("B", "T", "H", "V"))
    dt, cs, cu = case["dt"], case["cs"], case["cu"]
    BT, BC, _ = _meta(T, V, cs)
    segs = _segments(cu, B, T, BT)
    gen = torch.Generator().manual_seed(2026)
    Tt = B * T
    v = (torch.randn(Tt, H, V, generator=gen) * 0.5).to(dt)
    o = (torch.randn(Tt, H, V, generator=gen) * 0.5).to(dt)
    do = (torch.randn(Tt, H, V, generator=gen) * 0.25).to(dt)
    gv = _gate(-torch.rand(Tt, H, V, generator=gen) * 0.5, segs, BT)
    A = _rand_Aqk(segs, BT, H, Tt, gen).to(dt)
    dv_in = torch.randn(Tt, H, V, generator=gen) * 0.1
    dv_ref, dg_ref = _golden_dv_o(v.double(), gv.double(), o.double(), A.double(), do.double(), dv_in.double(),
                                  segs, BT, BC, dt)

    cu_d = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    dv2, dg = _launch_dv_o(v.view(B, T, H, V).to(DEVICE), gv.view(B, T, H, V).to(DEVICE), o.view(B, T, H, V).to(DEVICE),
                           A.view(B, T, H, BT).to(DEVICE), dv_in.view(B, T, H, V).to(DEVICE),
                           do.view(B, T, H, V).to(DEVICE), cu_d, cs)
    _sync()
    assert dv2.shape == (B, T, H, V) and dv2.dtype == torch.float32
    assert dg.shape == (B, T, H, V) and dg.dtype == torch.float32
    assert torch.isfinite(dv2).all() and torch.isfinite(dg).all()
    rtol, atol = _tol(dt)
    torch.testing.assert_close(dv2.cpu().view(Tt, H, V), dv_ref.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(dg.cpu().view(Tt, H, V), dg_ref.float(), rtol=rtol, atol=atol)
