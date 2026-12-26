# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_bwd_kernel_dvwg_h 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_h.py#L703
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L703 (commit c898686)
Semantics: Gated Oja rule 反向中由状态 h 与状态梯度 dh 求 v/w/门控梯度（grid=(NV*NT, B*H)，V 按 BV 分块，K 在程序内循环）。gn=gv[块内最后一个有效行]；dv = (Σ_k k @ dh) * exp(gn - gv)；dw = -(Σ_k dk @ h)；dgv_last = Σ_k Σ_k(h*dh)*exp(gn) + Σ_t dv*v；提供 dgk 时 dgv_last 逐元素加上 dgk，否则广播到 [BT, BV]。dv 为 fp32，dw/dgv_last 为输入 dtype。
Generalization: 3 个变体：bf16 + 尾块(T=48, K=48, V=32, BT=32, 有 dgk)；fp16(K=64, V=80 触发 2 个 V 块, BT=64, 无 dgk)；bf16 varlen(cu=[0,35,96], V=128, BT=32, 有 dgk)。autotune 缩为 2 个配置。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 launcher 要求 gv 非空（dgv_last=empty_like(gv)），且 dv 仅在 USE_GV 分支定义，因此所有变体都传 gv；BK/BV 按 launcher 的 min(max(next_pow2,16),CONST_TILING) 且 CONST_TILING 取 64。autotune 缩为 2 个合法配置（key 不变），去掉 autotune_cache_kwargs；数学逻辑与 signature 未改。dv 为 fp32 容差 1e-4；dw/dgv_last 为输入 dtype 容差 2e-2。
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L688-L692 -----
@triton.heuristics({
    'USE_GV': lambda args: args['gv'] is not None,
    'HAVE_GK': lambda args: args['dgk'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L702-L806 -----
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=2, num_stages=3),
    ],
    key=['H', 'K', 'V', 'BT', 'BK', 'BV', 'USE_GV'],
)
@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dvwg_h(
    k,
    v,
    gv,
    h,
    dh,
    dk,
    dw,
    dv,
    dgv_last,
    dgk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_GV: tl.constexpr,
    HAVE_GK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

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

    # offset calculation
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    gv += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K*V
    dh += (i_tg * H + i_h).to(tl.int64) * K*V
    dk += (bos * H + i_h) * K
    dw += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    dgv_last += (bos * H + i_h) * V

    b_dvg = tl.zeros([BT, BV], dtype=tl.float32)
    b_dw = tl.zeros([BT, BV], dtype=tl.float32)
    b_dgv_last = tl.zeros([BV,], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    m_tv = (o_t[:, None] < T) & (o_v[None, :] < V)
    if USE_GV:
        p_gn = gv + (min(T, i_t * BT + BT) - 1) * H*V + o_v
        p_gv = gv + o_t[:, None] * (H*V) + o_v[None, :]
        b_gn = tl.load(p_gn, mask=m_v, other=0)
        b_gv = tl.load(p_gv, mask=m_tv, other=0.0)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = (o_t[:, None] < T) & (o_k[None, :] < K)
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        p_dk = dk + o_t[:, None] * (H*K) + o_k[None, :]
        p_h = h + o_k[:, None] * V + o_v[None, :]
        p_dh = dh + o_k[:, None] * V + o_v[None, :]
        b_k = tl.load(p_k, mask=m_tk, other=0.0)  # BT BK
        b_dk = tl.load(p_dk, mask=m_tk, other=0.0)  # BT BK
        b_h = tl.load(p_h, mask=m_kv, other=0.0)  # BK BV
        b_dh = tl.load(p_dh, mask=m_kv, other=0.0)  # BK BV

        b_dvg = tl.dot(b_k, b_dh.to(b_k.dtype), b_dvg)  # BT BK @ BK BV -> BT BV
        b_dw = tl.dot(b_dk.to(b_k.dtype), b_h.to(b_k.dtype), b_dw)  # BT BK @ BK BV -> BT BV
        b_dgv_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32) * exp(b_gn), axis=0)

    if USE_GV:
        b_dv = b_dvg * exp(b_gn[None, :] - b_gv)

    p_v = v + o_t[:, None] * (H*V) + o_v[None, :]
    p_dv = dv + o_t[:, None] * (H*V) + o_v[None, :]
    p_dw = dw + o_t[:, None] * (H*V) + o_v[None, :]
    p_dgv_last = dgv_last + o_t[:, None] * (H*V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_tv, other=0.0)

    b_dgv_last += tl.sum(b_dv * b_v, axis=0)

    # reserved for GSA2
    if HAVE_GK:
        dgk += (bos * H + i_h) * V
        p_dgk = dgk + o_t[:, None] * (H*V) + o_v[None, :]
        b_dgk = tl.load(p_dgk, mask=m_tv, other=0.0)
        b_dgv_last = b_dgk + b_dgv_last[None, :]
    else:
        b_dgv_last = tl.zeros([BT, BV], dtype=tl.float32) + b_dgv_last[None, :]

    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
    tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), mask=m_tv)
    tl.store(p_dgv_last, b_dgv_last.to(p_dgv_last.dtype.element_ty), mask=m_tv)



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


def _run_bwd_dvwg_h(k, v, gv, h, dh, dk, dgk, BT, cu):
    # 照搬 chunk_oja_bwd_dvwg_h 的启动逻辑（B=1）；k/dk: [T, H, K]，v/gv/dgk: [T, H, V]，h/dh: [NT, H, K, V]
    T, H, K = k.shape
    V = v.shape[-1]
    BK = min(max(triton.next_power_of_2(K), 16), 64)
    BV = min(max(triton.next_power_of_2(V), 16), 64)
    NV = triton.cdiv(V, BV)
    if cu is None:
        NT, idx = triton.cdiv(T, BT), None
    else:
        idx, _ = _chunk_meta(cu, BT)
        NT = len(idx)
    dv = torch.empty_like(v, dtype=torch.float)
    dw = torch.empty_like(v)
    dgv_last = torch.empty_like(gv)
    chunk_oja_bwd_kernel_dvwg_h[(NV * NT, H)](
        k=k, v=v, gv=gv, h=h, dh=dh, dw=dw, dk=dk, dv=dv, dgv_last=dgv_last, dgk=dgk,
        cu_seqlens=cu, chunk_indices=idx, T=T, H=H, K=K, V=V, BT=BT, BK=BK, BV=BV)
    return dv, dw, dgv_last


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_bwd_dvwg_h(k, v, gv, h, dh, dk, dgk, BT, cu):
    # gn=gv[块内最后一个有效行]；dv=(Σ_k k@dh)*exp(gn-gv)；dw=-(Σ_k dk@h)；
    # dgv_last=Σ_k Σ(h*dh)(k,v)*exp(gn) + Σ_t dv*v（提供 dgk 时再逐元素相加）
    dt, (T, H, K), V = k.dtype, k.shape, v.shape[-1]
    lens = [T] if cu is None else (cu[1:] - cu[:-1]).tolist()
    z = lambda: torch.zeros_like(v, dtype=torch.float)
    dv_ref, dw_ref, dgl_ref = z(), z(), z()
    itg = 0
    for n, L in enumerate(lens):
        bos = 0 if cu is None else int(cu[n])
        for i_t in range(triton.cdiv(L, BT)):
            r = slice(bos + i_t * BT, min(bos + (i_t + 1) * BT, bos + L))
            gn = gv[bos + min(L, (i_t + 1) * BT) - 1]                   # [H, V]
            hf, df = h[itg].to(dt).float(), dh[itg].to(dt).float()      # [H, K, V]
            dvg = torch.bmm(k[r].float().permute(1, 0, 2), df).permute(1, 0, 2)
            dw_acc = torch.bmm(dk[r].to(dt).float().permute(1, 0, 2), hf).permute(1, 0, 2)
            dgl = (hf * df).sum(1) * torch.exp(gn.float())               # [H, V]
            dv_p = dvg * torch.exp((gn[None] - gv[r]).float())
            dgl = dgl + (dv_p * v[r].float()).sum(0)
            dgvl = dgl[None] + (dgk[r].float() if dgk is not None else 0.)
            dv_ref[r], dw_ref[r], dgl_ref[r] = dv_p, -dw_acc, dgvl.to(dt).float()
            itg += 1
    return dv_ref, dw_ref.to(dt).float(), dgl_ref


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
    pytest.param(dict(cu=None, T=48, H=2, K=48, V=32, BT=32, dgk=True, dtype=torch.bfloat16), id="bf16_tail_dgk"),
    pytest.param(dict(cu=None, T=64, H=1, K=64, V=80, BT=64, dgk=False, dtype=torch.float16), id="fp16_v80_nodgk"),
    pytest.param(dict(cu=[0, 35, 96], H=1, K=32, V=128, BT=32, dgk=True, dtype=torch.bfloat16), id="bf16_varlen_v128"),
])
def test_chunk_oja_bwd_kernel_dvwg_h(case):
    dtype, H, K, V, BT, cu = case["dtype"], case["H"], case["K"], case["V"], case["BT"], case["cu"]
    T = case.get("T", cu[-1])
    gen = torch.Generator().manual_seed(1029)
    k, dk = _randn((T, H, K), gen, dtype), _randn((T, H, K), gen, dtype)
    v = _randn((T, H, V), gen, dtype)
    gv = (-torch.rand(T, H, V, generator=gen).cumsum(0) * 0.05).to(dtype).to(DEVICE)
    NT = triton.cdiv(T, BT) if cu is None else sum(triton.cdiv(l, BT) for l in (cu[1:] - cu[:-1]))
    h, dh = _randn((NT, H, K, V), gen, dtype, 0.5), _randn((NT, H, K, V), gen, dtype, 0.5)
    dgk = _randn((T, H, V), gen, dtype, 0.5) if case["dgk"] else None
    cu_t = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    dv, dw, dgv_last = _run_bwd_dvwg_h(k, v, gv, h, dh, dk, dgk, BT, cu_t)
    _sync()
    dv_ref, dw_ref, dgl_ref = _golden_bwd_dvwg_h(k, v, gv, h, dh, dk, dgk, BT, cu_t)
    _check(dv, dv_ref, _TOL_FP32)
    _check(dw, dw_ref.to(dtype), _TOL_BF)
    _check(dgv_last, dgl_ref.to(dtype), _TOL_BF)
