# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_bwd_kernel_dA 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_o.py#L283
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L283 (commit c898686)
Semantics: gated_oja_rule 反向的 chunk 内注意力分数梯度：dA[r, s]（同 chunk 子块 BC 内 s <= r）= scale * sum_v do'[r, v] * v'[s, v]。同子块：do' = do，v' = v[s] * exp(gv[r] - gv[s])；跨子块（r 所在子块晚于 s 所在子块）：do' = do * exp(gv[r] - gn)，v' = v[s] * exp(gn - gv[s])，gn 为 r 所在子块首行的 gv。输入 v/do 为 [B, T, H, V]，gv 为 [B, T, H, V]（fp32 门控），输出 dA 为 [NV, B, T, H, BT]（v.dtype，上游对 NV 求和后作为 chunk_oja_bwd_dqk 的 dA 输入）。支持 varlen。
Generalization: bf16 尾块（T=50）、V=100（V 维尾块，NV=2 部分和）+ 非默认 scale、fp32 + chunk_size=32（BT=32, NC=2）、fp16 varlen（cu=[0, 50, 93]）。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 autotune（num_warps in {2,4,8}）缩小为 2 个合法配置（num_warps in {2, 4}），key=['BT'] 不变，装饰器顺序与上游一致。exp 为上游 fla/ops/utils/op.py 的逐行切片。golden 按 kernel 的 cast 复现 do'/v' 到输入 dtype 的舍入。fp32 容差 1e-3（fp32 reduction/TF32），bf16 3e-2，fp16 2e-2。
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
# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L271-L273 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_o.py#L282-L374 -----
@triton.autotune(configs=[triton.Config({}, num_warps=num_warps) for num_warps in [2, 4]], key=['BT'])
@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dA(
    v,
    gv,
    do,
    dA,
    chunk_indices,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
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
    i_t, i_i, i_j = i_c // (NC * NC), (i_c % (NC * NC)) // NC, (i_c % (NC * NC)) % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
        all = B * T

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    if i_t * BT + i_i * BC >= T:
        return

    # [BC, BC]
    b_dA = tl.zeros([BC, BC], dtype=tl.float32)
    if i_i > i_j:
        o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
        o_kj = i_t * BT + i_j * BC + tl.arange(0, BC)
        m_rv = (o_r[:, None] < T) & (o_v[None, :] < V)
        m_vj = (o_v[:, None] < V) & (o_kj[None, :] < T)
        p_v = v + (bos*H+i_h) * V + o_v[:, None] + o_kj[None, :] * (H*V)
        p_gv = gv + (bos*H+i_h) * V + o_v[:, None] + o_kj[None, :] * (H*V)
        p_gn = gv + (bos + i_t*BT + i_i*BC) * H*V + i_h * V + o_v
        p_g = gv + (bos*H+i_h) * V + o_r[:, None] * (H*V) + o_v[None, :]
        p_do = do + (bos*H+i_h) * V + o_r[:, None] * (H*V) + o_v[None, :]
        # [BV,]
        b_gn = tl.load(p_gn, mask=m_v, other=0.)
        # [BC, BV]
        b_g = tl.load(p_g, mask=m_rv, other=0.0)
        b_do = tl.load(p_do, mask=m_rv, other=0.0)
        b_do = (b_do * exp(b_g - b_gn[None, :]) * scale).to(b_do.dtype)
        # [BV, BC]
        b_v = tl.load(p_v, mask=m_vj, other=0.0)
        b_gv = tl.load(p_gv, mask=m_vj, other=0.0)
        b_vg = (b_v * exp(b_gn[:, None] - b_gv)).to(b_v.dtype)
        # [BC, BC]
        b_dA = tl.dot(b_do, b_vg.to(b_do.dtype))
    elif i_i == i_j:
        o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
        m_rv = (o_r[:, None] < T) & (o_v[None, :] < V)
        p_g = gv + (bos*H + i_h) * V + o_r[:, None] * (H*V) + o_v[None, :]
        p_do = do + (bos*H + i_h) * V + o_r[:, None] * (H*V) + o_v[None, :]
        p_vj = v + (bos + i_t*BT + i_j*BC) * H*V + i_h * V + o_v
        p_gvj = gv + (bos + i_t*BT + i_j*BC) * H*V + i_h * V + o_v
        # [BC, BV]
        b_g = tl.load(p_g, mask=m_rv, other=0.0)
        b_do = tl.load(p_do, mask=m_rv, other=0.0) * scale
        m_v = o_v < V

        o_i = tl.arange(0, BC)
        # [BC, BC]
        m_dA = o_i[:, None] >= o_i[None, :]
        for j in range(0, min(BC, T - i_t * BT - i_j * BC)):
            # [BV,]
            b_v = tl.load(p_vj, mask=m_v, other=0).to(tl.float32)
            b_gv = tl.load(p_gvj, mask=m_v, other=0).to(tl.float32)
            # [BC,]
            b_dAj = tl.sum(b_do * b_v[None, :] * exp(b_g - b_gv[None, :]), 1)
            b_dA = tl.where((o_i == j)[None, :], b_dAj[:, None], b_dA)

            p_vj += H*V
            p_gvj += H*V
        b_dA = tl.where(m_dA, b_dA, 0.)

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_Aj = i_j * BC + tl.arange(0, BC)
    p_dA = dA+((i_v*all+bos)*H+i_h)*BT + o_r[:, None] * (H*BT) + o_Aj[None, :]
    tl.store(p_dA, b_dA.to(dA.dtype.element_ty), mask=(o_r[:, None] < T) & (o_Aj[None, :] < BT))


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

def _launch_dA(v, gv, do, scale, cu_seqlens=None, chunk_size=64):
    # 上游 chunk_oja_bwd_dA 的启动逻辑；返回 [NV, B, T, H, BT]（上游再对 NV 求和）
    B, T, H, V = v.shape
    BT, BC, BV = _meta(T, V, chunk_size)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC, NV = triton.cdiv(BT, BC), triton.cdiv(V, BV)
    dA = v.new_empty(NV, B, T, H, BT)
    grid = (NV * NT * NC * NC, B * H)
    chunk_oja_bwd_kernel_dA[grid](
        v, gv, do, dA,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, scale=scale,
        T=T, B=B, H=H, V=V, BT=BT, BC=BC, BV=BV, NC=NC
    )
    return dA


def _golden_dA(v, gv, do, scale, segs, BT, BC, vd):
    # CPU float64 复算：dA[r, s]（同 chunk 子块内 s <= r）= scale * sum_v do'[r, v] * v'[s, v]
    # 同子块：do' = do * exp(gv[r] - gv[s])；跨子块（r 所在子块晚于 s）：do' = do * exp(gv[r] - gn)，v' = v * exp(gn - gv[s])，gn 为 r 所在子块首行的 gv
    # 低精度中间量按 kernel 的 cast（do' / v' 舍入回输入 dtype）复现
    Tt, H, V = v.shape
    out = torch.zeros(Tt, H, BT, dtype=torch.float64)
    NC = BT // BC
    for bos, eos, cb in segs:
        for t in range((eos - bos + BT - 1) // BT):
            for i in range(NC):
                s, e = bos + t * BT + i * BC, min(bos + t * BT + (i + 1) * BC, eos)
                if s >= eos:
                    continue
                gn = gv[s]
                for j in range(i + 1):
                    r0 = bos + t * BT + j * BC
                    if j < i:
                        r1 = min(r0 + BC, eos)
                        ddo = (do[s:e] * (gv[s:e] - gn[None]).exp() * scale).to(vd).double()
                        vg = (v[r0:r1] * (gn[None] - gv[r0:r1]).exp()).to(vd).double()
                        blk = (ddo.transpose(0, 1) @ vg.transpose(0, 1).transpose(1, 2)).transpose(0, 1)
                        out[s:e, :, r0 - bos:r0 - bos + r1 - r0] = blk
                    else:
                        for jj in range(e - s):
                            col = (do[s:e] * scale * v[s + jj] * (gv[s:e] - gv[s + jj]).exp()).sum(-1)
                            col[:jj] = 0
                            out[s:e, :, r0 - bos + jj] = col
    return out


# ===== launcher / PyTorch golden / 泛化性测试 =====


_CASES = [
    dict(id="bf16_b1_t50_tail_h2_v32_cs64", B=1, T=50, H=2, V=32, dt=torch.bfloat16, cs=64, scale=None, cu=None),
    dict(id="bf16_b2_t64_h1_v100_vtail_scale0.1", B=2, T=64, H=1, V=100, dt=torch.bfloat16, cs=64, scale=0.1, cu=None),
    dict(id="fp32_b1_t20_h3_v48_cs32", B=1, T=20, H=3, V=48, dt=torch.float32, cs=32, scale=1.0, cu=None),
    dict(id="fp16_varlen_cu0_50_93", B=1, T=93, H=2, V=64, dt=torch.float16, cs=64, scale=None, cu=[0, 50, 93]),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in _CASES])
def test_chunk_oja_bwd_kernel_dA(case):
    B, T, H, V = (case[k] for k in ("B", "T", "H", "V"))
    dt, cs, cu = case["dt"], case["cs"], case["cu"]
    scale = case["scale"] if case["scale"] is not None else 64 ** -0.5
    BT, BC, _ = _meta(T, V, cs)
    segs = _segments(cu, B, T, BT)
    gen = torch.Generator().manual_seed(2026)
    Tt = B * T
    v = (torch.randn(Tt, H, V, generator=gen) * 0.5).to(dt)
    do = (torch.randn(Tt, H, V, generator=gen) * 0.25).to(dt)
    gv = _gate(-torch.rand(Tt, H, V, generator=gen) * 0.5, segs, BT)
    dA_ref = _golden_dA(v.double(), gv.double(), do.double(), scale, segs, BT, BC, dt)

    cu_d = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    dA = _launch_dA(v.view(B, T, H, V).to(DEVICE), gv.view(B, T, H, V).to(DEVICE), do.view(B, T, H, V).to(DEVICE),
                    scale, cu_d, cs)
    _sync()
    assert dA.shape == (triton.cdiv(V, _meta(T, V, cs)[2]), B, T, H, BT) and dA.dtype == dt
    dA = dA.float().sum(0)
    assert torch.isfinite(dA).all()
    rtol, atol = _tol(dt)
    torch.testing.assert_close(dA.cpu().view(Tt, H, BT), dA_ref.float(), rtol=rtol, atol=atol)
