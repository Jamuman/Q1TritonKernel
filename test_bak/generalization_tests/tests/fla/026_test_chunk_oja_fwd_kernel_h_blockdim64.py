# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_fwd_kernel_h_blockdim64 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_h.py#L47
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L47 (commit c898686)
Semantics: Gated Oja rule 的 chunk 状态前向递推（K 按 BK 分块、V 按 64 分块）。每个 chunk 先把当前状态 S[K,V] 写入 h[n, i_t]；再计算新 key k = u - w @ S^T（S 先转成输入 dtype，dot 以 fp32 累加）并写入 k_new；若有门控 gv 则 S <- S * exp(gv[块内最后一个有效行])[None, :]；最后 S <- S + k.to(dtype)^T @ v。可选拼接初始状态 h0 并输出最终状态 ht(fp32)。输入布局 [T, H, K|V]，varlen 时 h 的 chunk 维用 chunk_offsets 定位。
Generalization: 3 个变体：bf16 双 batch + 尾块(K=48 非 2 的幂, V=32 单 V 块, BT=32, 带 h0/ht)；fp16 单块(K=64, V=96 触发 V>64 分支, 无门控/无 h0)；bf16 varlen(cu=[0,35,96], V=160 触发 V>128 分支, BT=32)。autotune 缩为 BK=64/32 两个配置。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 autotune 搜索空间缩为 2 个合法配置（key 不变），去掉 autotune_cache_kwargs；数学逻辑与 signature 未改。DISABLE_PIPELINING 按上游 launcher 在 Blackwell 上为真的规则计算。golden 用 fp32 torch 复算同一递推并在同样位置做 dtype 转换。h/k_new 为输入 dtype 输出，容差 2e-2；ht 为 fp32，容差 1e-4。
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L29-L35 -----
@triton.heuristics({
    'USE_GV': lambda args: args['gv'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_NEW_KEY': lambda args: args['k_new'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L46-L212 -----
@triton.autotune(
    configs=[
        triton.Config({'BK': 64}, num_warps=4, num_stages=2),
        triton.Config({'BK': 32}, num_warps=2, num_stages=3),
    ],
    key=['H', 'K', 'V', 'BT'],
)
@triton.jit(do_not_specialize=['T'])
def chunk_oja_fwd_kernel_h_blockdim64(
    v,
    u,
    w,
    k_new,
    gv,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_KEY: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DISABLE_PIPELINING: tl.constexpr = False,
):
    # (triton.cdiv(K, meta['BK']) * N * H,)
    i_k, i_nh = unflatten_program_id(tl.cdiv(K, BK))
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BK, BV]
    b_h1 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 64:
        b_h2 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 128:
        b_h3 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 192:
        b_h4 = tl.zeros([BK, 64], dtype=tl.float32)

    # calculate offset
    h += ((boh * H + i_h) * K*V).to(tl.int64)
    v += ((bos * H + i_h) * V).to(tl.int64)
    u += ((bos * H + i_h) * K).to(tl.int64)
    w += ((bos * H + i_h) * V).to(tl.int64)
    if SAVE_NEW_KEY:
        k_new += ((bos * H + i_h) * K).to(tl.int64)
    stride_v = H*V
    stride_h = H*K*V
    stride_k = H*K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K*V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K*V

    o_k = i_k * BK + tl.arange(0, BK)
    o_v1 = tl.arange(0, 64)
    # load initial state
    if USE_INITIAL_STATE:
        p_h0_1 = h0 + o_k[:, None] * V + o_v1[None, :]
        b_h1 += tl.load(p_h0_1, mask=(o_k[:, None] < K) & (o_v1[None, :] < V), other=0.0).to(tl.float32)
        if V > 64:
            p_h0_2 = h0 + o_k[:, None] * V + (64 + o_v1)[None, :]
            b_h2 += tl.load(p_h0_2, mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V), other=0.0).to(tl.float32)
        if V > 128:
            p_h0_3 = h0 + o_k[:, None] * V + (128 + o_v1)[None, :]
            b_h3 += tl.load(p_h0_3, mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V), other=0.0).to(tl.float32)
        if V > 192:
            p_h0_4 = h0 + o_k[:, None] * V + (192 + o_v1)[None, :]
            b_h4 += tl.load(p_h0_4, mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V), other=0.0).to(tl.float32)

    # disable pipelining for Blackwell's chained tensor-memory dots
    for i_t in tl.range(NT, num_stages=1 if DISABLE_PIPELINING else None):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_kv1 = (o_k[:, None] < K) & (o_v1[None, :] < V)
        p_h1 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_kv1)
        if V > 64:
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_h3 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_h4 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))

        p_w = w + o_t[:, None] * stride_v + o_v1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & (o_v1[None, :] < V), other=0.0)
        b_k = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))  # BT BK
        if V > 64:
            p_w = w + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            b_k = tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype), b_k)
        if V > 128:
            p_w = w + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            b_k = tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype), b_k)
        if V > 192:
            p_w = w + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            b_k = tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype), b_k)

        p_u = u + o_t[:, None] * stride_k + o_k[None, :]
        b_k = tl.load(p_u, mask=m_tk, other=0.0) - b_k

        if SAVE_NEW_KEY:
            p_k = k_new + o_t[:, None] * stride_k + o_k[None, :]
            tl.store(p_k, b_k.to(p_k.dtype.element_ty), mask=m_tk)

        last_idx = min((i_t + 1) * BT, T) - 1

        if USE_GV:
            b_gk_last1 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v1, mask=(o_v1 < V), other=0.)
            b_h1 *= exp(b_gk_last1)[None, :]
            if V > 64:
                o_v2 = 64 + o_v1
                b_gk_last2 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v2, mask=(o_v2 < V), other=0.)
                b_h2 *= exp(b_gk_last2)[None, :]
            if V > 128:
                o_v3 = 128 + o_v1
                b_gk_last3 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v3, mask=(o_v3 < V), other=0.)
                b_h3 *= exp(b_gk_last3)[None, :]
            if V > 192:
                o_v4 = 192 + o_v1
                b_gk_last4 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v4, mask=(o_v4 < V), other=0.)
                b_h4 *= exp(b_gk_last4)[None, :]

        b_k = b_k.to(v.dtype.element_ty)  # BT BK

        p_v = v + o_t[:, None] * stride_v + o_v1[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & (o_v1[None, :] < V), other=0.0)  # BT BV
        b_h1 = tl.dot(tl.trans(b_k), b_v, b_h1)
        if V > 64:
            p_v = v + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            b_h2 = tl.dot(tl.trans(b_k), b_v, b_h2)
        if V > 128:
            p_v = v + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            b_h3 = tl.dot(tl.trans(b_k), b_v, b_h3)
        if V > 192:
            p_v = v + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            b_h4 = tl.dot(tl.trans(b_k), b_v, b_h4)
    # epilogue
    if STORE_FINAL_STATE:
        p_ht = ht + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & (o_v1[None, :] < V))
        if V > 64:
            p_ht = ht + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_ht = ht + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_ht = ht + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _is_blackwell():
    # 对应上游 IS_NVIDIA_BLACKWELL（sm100/sm120），只在测试函数内调用
    return DEVICE == "cuda" and torch.cuda.get_device_capability()[0] in (10, 12)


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


def _run_fwd_h(v, u, w, gv, h0, with_ht, BT, cu, B):
    # 照搬 chunk_oja_fwd_h 的启动逻辑；v/u/w: [B*T, H, V|K]，h0/ht: [N, H, K, V]
    T, H, V = v.shape
    K = u.shape[-1]
    if cu is None:
        N, NT, offs, T = B, triton.cdiv(T // B, BT), None, T // B
    else:
        idx, offs = _chunk_meta(cu, BT)
        N, NT = len(cu) - 1, len(idx)
    h = v.new_empty(NT, H, K, V)
    ht = torch.empty(N, H, K, V, dtype=torch.float32, device=v.device) if with_ht else None
    k_new = torch.empty_like(u)
    def grid(meta): return (triton.cdiv(K, meta['BK']) * N * H,)
    chunk_oja_fwd_kernel_h_blockdim64[grid](
        v=v, u=u, w=w, k_new=k_new, gv=gv, h=h, h0=h0, ht=ht, cu_seqlens=cu, chunk_offsets=offs,
        T=T, H=H, K=K, V=V, BT=BT,
        DISABLE_PIPELINING=_is_blackwell() and (v.dtype == torch.float32 or V > 64))
    return h, k_new, ht


def _golden_fwd_h(v, u, w, gv, h0, BT, cu):
    # fp32 递推：h[i_t]=S；k=u-w@S.T(S 先转输入 dtype)；S<-S*exp(gv[块内末行])；S<-S+k.T@v
    dt, (T, H, V), K = v.dtype, v.shape, u.shape[-1]
    lens = [T] if cu is None else (cu[1:] - cu[:-1]).tolist()
    starts = [0] if cu is None else cu[:-1].tolist()
    hs, ks, fin = [], [], []
    for n, (bos, L) in enumerate(zip(starts, lens)):
        S = torch.zeros(H, K, V, device=v.device) if h0 is None else h0[n].float()
        for i_t in range(triton.cdiv(L, BT)):
            r = slice(bos + i_t * BT, min(bos + (i_t + 1) * BT, bos + L))
            hs.append(S.to(dt).float())
            kd = S.to(dt).float().transpose(1, 2)
            kk = u[r].float() - torch.bmm(w[r].float().transpose(0, 1), kd).transpose(0, 1)
            ks.append(kk.to(dt).float())
            if gv is not None:
                S = S * torch.exp(gv[r.stop - 1].float()).unsqueeze(1)
            S = S + torch.bmm(kk.to(dt).float().permute(1, 2, 0), v[r].float().permute(1, 0, 2))
        fin.append(S)
    return torch.stack(hs), torch.cat(ks), torch.stack(fin)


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
    pytest.param(dict(cu=None, T=48, H=2, K=48, V=32, BT=32, gv=True, h0=True, dtype=torch.bfloat16),
                 id="bf16_b2_tail_k48_h0_ht"),
    pytest.param(dict(cu=None, T=64, H=1, K=64, V=96, BT=64, gv=False, h0=False, dtype=torch.float16),
                 id="fp16_v96_nogv"),
    pytest.param(dict(cu=[0, 35, 96], H=1, K=32, V=160, BT=32, gv=True, h0=True, dtype=torch.bfloat16),
                 id="bf16_varlen_v160"),
])
def test_chunk_oja_fwd_kernel_h_blockdim64(case):
    dtype, H, K, V, BT, cu = case["dtype"], case["H"], case["K"], case["V"], case["BT"], case["cu"]
    B, T = (2, case["T"]) if cu is None else (1, cu[-1])
    N = B if cu is None else len(cu) - 1
    gen = torch.Generator().manual_seed(1026)
    v, u, w = _randn((B, T, H, V), gen, dtype), _randn((B, T, H, K), gen, dtype), _randn((B, T, H, V), gen, dtype)
    gv = None
    if case["gv"]:
        gv = (-torch.rand(B, T, H, V, generator=gen).cumsum(1) * 0.05).to(dtype).to(DEVICE)
    h0 = _randn((N, H, K, V), gen, torch.float32, 0.5) if case["h0"] else None
    cu_t = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    h, k_new, ht = _run_fwd_h(v.view(-1, H, V), u.view(-1, H, K), w.view(-1, H, V),
                              None if gv is None else gv.view(-1, H, V), h0, True, BT, cu_t, B)
    _sync()
    h_ref, k_ref, ht_ref = _golden_fwd_h(v.view(-1, H, V), u.view(-1, H, K), w.view(-1, H, V),
                                         None if gv is None else gv.view(-1, H, V), h0, BT, cu_t)
    tol = _TOL_BF if dtype != torch.float32 else _TOL_FP32
    _check(h, h_ref.to(dtype), tol)
    _check(k_new.view(-1, H, K), k_ref.to(dtype), tol)
    _check(ht, ht_ref, _TOL_FP32)
