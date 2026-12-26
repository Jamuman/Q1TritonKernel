# SPDX-License-Identifier: Apache-2.0
"""chunk_oja_bwd_kernel_dhu_blockdim64 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_oja_rule/chunk_h.py#L286
Local source: upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L286 (commit c898686)
Semantics: Gated Oja rule chunk 状态的反向递推（K 按 BK 分块、V 按 64 分块，i_t 从最后一个 chunk 递减到 0）。每个 chunk 先把当前梯度状态 G[K,V] 写入 dh[n, i_t]；计算 dk2 = vg @ G^T + dk（G 先转 vg dtype）并写入 dk2；对每个 V 块：若有门控 gv 则 G <- G * exp(gv[块内末行])，do <- do * exp(gv) 后 G <- G + q @ do * scale - dk2^T @ w。dht 为末状态梯度输入，循环结束后 G 写入 dh0(fp32)。
Generalization: 3 个变体：bf16 双 batch + 尾块(K=48, V=32, BT=32, 带 gv/dht/dh0)；fp16(K=64, V=80 触发 V>64 分支, 无 gv/dht/dh0)；bf16 varlen(cu=[0,35,96], V=128, BT=32)。autotune 缩为 BK=64/32 两个配置。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 上游 autotune 搜索空间缩为 2 个合法配置（key 不变，均为 num_stages>1，满足上游 early_config_prune 对 V<=128 的约束），去掉 autotune_cache_kwargs 与 prune；测试只用 V<=128，不触及 fp32 大 V 的共享内存限制。数学逻辑与 signature 未改。dh/dk2 为输入 dtype，容差 2e-2；dh0 为 fp32，容差 1e-4。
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L264-L269 -----
@triton.heuristics({
    'USE_GV': lambda args: args['gv'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gated_oja_rule/chunk_h.py#L285-L487 -----
@triton.autotune(
    configs=[
        triton.Config({'BK': 64}, num_warps=4, num_stages=2),
        triton.Config({'BK': 32}, num_warps=2, num_stages=3),
    ],
    key=['H', 'K', 'V', 'BT', 'BK', 'USE_GV'],
)
@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dhu_blockdim64(
    q,
    vg,
    w,
    gv,
    dht,
    dh0,
    do,
    dh,
    dk,
    dk2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr
):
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
    b_dh1 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 64:
        b_dh2 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 128:
        b_dh3 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 192:
        b_dh4 = tl.zeros([BK, 64], dtype=tl.float32)

    # calculate offset
    q += ((bos * H + i_h) * K).to(tl.int64)
    vg += ((bos * H + i_h) * V).to(tl.int64)
    w += ((bos * H + i_h) * V).to(tl.int64)
    do += ((bos * H + i_h) * V).to(tl.int64)
    dk += ((bos * H + i_h) * K).to(tl.int64)
    dk2 += ((bos * H + i_h) * K).to(tl.int64)
    dh += ((boh * H + i_h) * K*V).to(tl.int64)
    if USE_GV:
        gv += ((bos * H + i_h) * V).to(tl.int64)

    stride_v = H*V
    stride_h = H*K*V
    stride_k = H*K
    if USE_INITIAL_STATE:
        dh0 += i_nh * K*V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K*V

    o_k = i_k * BK + tl.arange(0, BK)
    o_v1 = tl.arange(0, 64)
    m_kv1 = (o_k[:, None] < K) & (o_v1[None, :] < V)
    if USE_FINAL_STATE_GRADIENT:
        p_dht1 = dht + o_k[:, None] * V + o_v1[None, :]  # [BK, BV]
        b_dh1 += tl.load(p_dht1, mask=(o_k[:, None] < K) & (o_v1[None, :] < V), other=0.0)
        if V > 64:
            p_dht2 = dht + o_k[:, None] * V + (64 + o_v1)[None, :]
            b_dh2 += tl.load(p_dht2, mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V), other=0.0)
        if V > 128:
            p_dht3 = dht + o_k[:, None] * V + (128 + o_v1)[None, :]
            b_dh3 += tl.load(p_dht3, mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V), other=0.0)
        if V > 192:
            p_dht4 = dht + o_k[:, None] * V + (192 + o_v1)[None, :]
            b_dh4 += tl.load(p_dht4, mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V), other=0.0)

    for i_t in range(NT - 1, -1, -1):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_kv1 = (o_k[:, None] < K) & (o_v1[None, :] < V)
        m_tv1 = m_t[:, None] & (o_v1[None, :] < V)
        p_dh1 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_kv1)
        if V > 64:
            p_dh2 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_dh3 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_dh4 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))

        last_idx = min((i_t + 1) * BT, T) - 1

        # update dk_new in K tiles
        p_dk = dk + o_t[:, None] * stride_k + o_k[None, :]  # [BT, BK]
        p_dk2 = dk2 + o_t[:, None] * stride_k + o_k[None, :]  # [BT, BK]

        if V > 0:
            p_v = vg + o_t[:, None] * stride_v + o_v1[None, :]
            b_v = tl.load(p_v, mask=m_tv1, other=0.0)  # [BT, BV]
            b_dk = tl.dot(b_v, tl.trans(b_dh1).to(b_v.dtype))  # [BT, BV] @ [BV, BK] -> [BT, BK]

        if V > 64:
            p_v = vg + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            b_dk = tl.dot(b_v, tl.trans(b_dh2).to(b_v.dtype), b_dk)

        if V > 128:
            p_v = vg + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            b_dk = tl.dot(b_v, tl.trans(b_dh3).to(b_v.dtype), b_dk)

        if V > 192:
            p_v = vg + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            b_dk = tl.dot(b_v, tl.trans(b_dh4).to(b_v.dtype), b_dk)

        b_dk += tl.load(p_dk, mask=m_tk, other=0.0)

        tl.store(p_dk2, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)

        # update dh in K tiles across all V tiles; load q once and w/do for each V tile

        p_q = q + o_k[:, None] + o_t[None, :] * stride_k  # [BK, BT]
        b_q = tl.load(p_q, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0)

        if V > 0:
            p_do = do + o_t[:, None] * stride_v + o_v1[None, :]  # [BT, BV]
            b_do = tl.load(p_do, mask=m_tv1, other=0.0)
            p_w = w + o_t[:, None] * stride_v + o_v1[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_tv1, other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + o_v1[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_tv1, other=0.0)
            if USE_GV:
                b_gv_last1 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v1, mask=(o_v1 < V), other=0.)
                b_dh1 *= exp(b_gv_last1[None, :])
                b_do *= exp(b_gv)
            b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - \
                tl.dot(tl.trans(b_dk).to(b_w.dtype), b_w)  # [BK, BT] @ [BT, BV] - [BK, BT] @ [BT, BV]

        if V > 64:
            p_do = do + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            p_w = w + o_t[:, None] * stride_v + (64 + o_v1)[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + (64 + o_v1)[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            if USE_GV:
                o_v2 = 64 + o_v1
                b_gv_last2 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v2, mask=(o_v2 < V), other=0.)
                b_dh2 *= exp(b_gv_last2[None, :])
                b_do *= exp(b_gv)
            b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(tl.trans(b_dk).to(b_w.dtype), b_w)

        if V > 128:
            p_do = do + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            p_w = w + o_t[:, None] * stride_v + (128 + o_v1)[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + (128 + o_v1)[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            if USE_GV:
                o_v3 = 128 + o_v1
                b_gv_last3 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v3, mask=(o_v3 < V), other=0.)
                b_dh3 *= exp(b_gv_last3[None, :])
                b_do *= exp(b_gv)
            b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(tl.trans(b_dk).to(b_w.dtype), b_w)

        if V > 192:
            p_do = do + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            p_w = w + o_t[:, None] * stride_v + (192 + o_v1)[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + (192 + o_v1)[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            if USE_GV:
                o_v4 = 192 + o_v1
                b_gv_last4 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v4, mask=(o_v4 < V), other=0.)
                b_dh4 *= exp(b_gv_last4[None, :])
                b_do *= exp(b_gv)
            b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(tl.trans(b_dk).to(b_w.dtype), b_w)

    if USE_INITIAL_STATE:
        p_dh0 = dh0 + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_kv1)
        if V > 64:
            p_dh1 = dh0 + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_dh2 = dh0 + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_dh3 = dh0 + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))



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


def _run_bwd_dhu(q, vg, w, do, dk, gv, dht, want_dh0, scale, BT, cu, B):
    # 照搬 chunk_oja_bwd_dhu 的启动逻辑；q/dk: [B*T, H, K]，vg/w/do: [B*T, H, V]，dht/dh0: [N, H, K, V]
    T, H, K = q.shape
    V = do.shape[-1]
    if cu is None:
        N, NT, offs, T = B, triton.cdiv(T // B, BT), None, T // B
    else:
        idx, offs = _chunk_meta(cu, BT)
        N, NT = len(cu) - 1, len(idx)
    dh = q.new_empty(NT, H, K, V)
    dh0 = torch.empty(N, H, K, V, dtype=torch.float32, device=q.device) if want_dh0 else None
    dk2 = torch.empty_like(dk)
    def grid(meta): return (triton.cdiv(K, meta['BK']) * N * H,)
    chunk_oja_bwd_kernel_dhu_blockdim64[grid](
        q=q, vg=vg, w=w, gv=gv, dht=dht, dh0=dh0, do=do, dh=dh, dk=dk, dk2=dk2,
        cu_seqlens=cu, chunk_offsets=offs, scale=scale, T=T, H=H, K=K, V=V, BT=BT)
    return dh, dh0, dk2


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_bwd_dhu(q, vg, w, do, dk, gv, dht, scale, BT, cu):
    # 逆向递推(i_t 递减)：dh[i_t]=G；dk2=vg@G.T+dk；每个 V 块先 G<-G*exp(gv[块内末行])，
    # 再 G<-G+q@(do*exp(gv))*scale-dk2.T@w；全部 chunk 处理完后的 G 即 dh0
    dt, (T, H, K), V = q.dtype, q.shape, do.shape[-1]
    lens = [T] if cu is None else (cu[1:] - cu[:-1]).tolist()
    ntc = [triton.cdiv(L, BT) for L in lens]
    dh_ref = torch.zeros(sum(ntc), H, K, V, device=q.device)
    dk2_ref = torch.zeros(T, H, K, device=q.device)
    dh0_ref, itg = [], 0
    for n, L in enumerate(lens):
        bos = n * T // len(lens) if cu is None else int(cu[n])
        G = torch.zeros(H, K, V, device=q.device) if dht is None else dht[n].float().clone()
        for i_t in range(ntc[n] - 1, -1, -1):
            r = slice(bos + i_t * BT, min(bos + (i_t + 1) * BT, bos + L))
            dh_ref[itg + i_t] = G.to(dt).float()
            gd = G.to(dt).float().transpose(1, 2)
            kk = torch.bmm(vg[r].float().transpose(0, 1), gd).transpose(0, 1) + dk[r].float()
            dk2_ref[r] = kk.to(dt).float()
            if gv is not None:
                G = G * torch.exp(gv[r.stop - 1].float()).unsqueeze(1)
            upd = torch.zeros_like(G)
            for v0 in range(0, V, 64):
                vs = slice(v0, v0 + 64)
                do_s = do[r][..., vs].float()
                if gv is not None:
                    do_s = (do_s * torch.exp(gv[r][..., vs].float())).to(dt).float()
                a = torch.bmm(q[r].float().permute(1, 2, 0), do_s.permute(1, 0, 2)) * scale
                b = torch.bmm(kk.to(dt).float().permute(1, 2, 0), w[r][..., vs].float().permute(1, 0, 2))
                upd[..., vs] = a - b
            G = G + upd
        dh0_ref.append(G)
        itg += ntc[n]
    return dh_ref, torch.stack(dh0_ref), dk2_ref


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
    pytest.param(dict(cu=None, T=48, H=2, K=48, V=32, BT=32, gv=True, dht=True, dh0=True, dtype=torch.bfloat16),
                 id="bf16_b2_tail_gv_dht_dh0"),
    pytest.param(dict(cu=None, T=64, H=1, K=64, V=80, BT=64, gv=False, dht=False, dh0=False, dtype=torch.float16),
                 id="fp16_v80_nogv_nodht"),
    pytest.param(dict(cu=[0, 35, 96], H=1, K=32, V=128, BT=32, gv=True, dht=True, dh0=True, dtype=torch.bfloat16),
                 id="bf16_varlen_v128"),
])
def test_chunk_oja_bwd_kernel_dhu_blockdim64(case):
    dtype, H, K, V, BT, cu = case["dtype"], case["H"], case["K"], case["V"], case["BT"], case["cu"]
    B, T = (2, case["T"]) if cu is None else (1, cu[-1])
    N = B if cu is None else len(cu) - 1
    gen = torch.Generator().manual_seed(1027)
    q, dk = _randn((B, T, H, K), gen, dtype), _randn((B, T, H, K), gen, dtype)
    vg, w, do = _randn((B, T, H, V), gen, dtype), _randn((B, T, H, V), gen, dtype), _randn((B, T, H, V), gen, dtype)
    gv = (-torch.rand(B, T, H, V, generator=gen).cumsum(1) * 0.05).to(dtype).to(DEVICE) if case["gv"] else None
    dht = _randn((N, H, K, V), gen, torch.float32, 0.5) if case["dht"] else None
    cu_t = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=DEVICE)
    flat = lambda x: None if x is None else x.view(-1, H, x.shape[-1])
    scale = K ** -0.5
    dh, dh0, dk2 = _run_bwd_dhu(flat(q), flat(vg), flat(w), flat(do), flat(dk), flat(gv), dht,
                                case["dh0"], scale, BT, cu_t, B)
    _sync()
    dh_ref, dh0_ref, dk2_ref = _golden_bwd_dhu(flat(q), flat(vg), flat(w), flat(do), flat(dk), flat(gv), dht,
                                               scale, BT, cu_t)
    tol = _TOL_BF if dtype != torch.float32 else _TOL_FP32
    _check(dh, dh_ref.to(dtype), tol)
    _check(dk2.view(-1, H, K), dk2_ref.to(dtype), tol)
    if case["dh0"]:
        _check(dh0, dh0_ref, _TOL_FP32)
