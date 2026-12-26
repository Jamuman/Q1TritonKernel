# SPDX-License-Identifier: Apache-2.0
"""chunk_gdn2_fwd_kernel_intra_token_parallel 的泛化性精度测试。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk_fwd_intra.py#L419
Local source: upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L419 (commit c898686)
Semantics: Token-parallel diagonal kernel of the GDN-2 chunked forward (BT=64, BC=16): one program per (token, head group). For token i and j in the same 16-token sub-chunk with j <= i, Aqk[i, j % BT] = scale * sum_k q_i k_j exp2(g_i - g_j) (k dtype) and Akkd[i, j - i_ts] = sum_k (b_i k_i) k_j exp2(g_i - g_j) for j < i (fp32, 0 on the diagonal). Dense [B, T, H, K] or varlen (cu_seqlens, B=1).
Generalization: bf16 H=3 with head masking (BH=2); fp16 K=40 < BK=64 and full chunk; bf16 varlen cu_seqlens=[0, 20, 77].
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: fla_cache_autotune (16 configs over BH/num_warps) is replaced by triton.autotune with one config BH=2, num_warps=2 (same key). The launcher grid uses cdiv(H, BH) like upstream. Tolerances: Aqk bf16 3e-2 / fp16 2e-2; Akkd fp32 1e-4 (fp32 elementwise products and tl.sum reductions).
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L406-L408 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L418-L509 -----
@triton.autotune(configs=[triton.Config({'BH': 2}, num_warps=2)], key=['K', 'H'])
@triton.jit(do_not_specialize=['T', 'N'])
def chunk_gdn2_fwd_kernel_intra_token_parallel(
    q,
    k,
    g,
    b,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    N,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_tg, i_hg = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)

    if IS_VARLEN:
        i_n = 0
        left, right = 0, N
        for _ in range(20):
            if left < right:
                mid = (left + right) // 2
                if i_tg < tl.load(cu_seqlens + mid + 1).to(tl.int32):
                    right = mid
                else:
                    left = mid + 1
        i_n = left
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        i_t = i_tg - bos
    else:
        bos = (i_tg // T) * T
        i_t = i_tg % T

    if i_t >= T:
        return

    i_c = i_t // BT
    i_s = (i_t % BT) // BC
    i_tc = i_c * BT
    i_ts = i_tc + i_s * BC

    q += bos * H * K
    k += bos * H * K
    g += bos * H * K
    b += bos * H * K
    Aqk += bos * H * BT
    Akk += bos * H * BC

    o_h = tl.arange(0, BH)
    o_k = tl.arange(0, BK)
    m_h = (i_hg * BH + o_h) < H
    m_k = o_k < K

    p_q = q + i_t * H * K + (i_hg * BH + o_h)[:, None] * K + o_k[None, :]
    p_k = k + i_t * H * K + (i_hg * BH + o_h)[:, None] * K + o_k[None, :]
    p_g = g + i_t * H * K + (i_hg * BH + o_h)[:, None] * K + o_k[None, :]
    p_b = b + i_t * H * K + (i_hg * BH + o_h)[:, None] * K + o_k[None, :]

    b_q = tl.load(p_q, mask=m_h[:, None] & m_k[None, :], other=0.0).to(tl.float32)
    b_k = tl.load(p_k, mask=m_h[:, None] & m_k[None, :], other=0.0).to(tl.float32)
    b_g = tl.load(p_g, mask=m_h[:, None] & m_k[None, :], other=0.0).to(tl.float32)
    b_b = tl.load(p_b, mask=m_h[:, None] & m_k[None, :], other=0.0).to(tl.float32)

    # Fold channel-wise erase gate into the key tile.
    b_k = b_k * b_b

    for j in range(i_ts, min(i_t + 1, min(T, i_ts + BC))):
        p_kj = k + j * H * K + (i_hg * BH + o_h)[:, None] * K + o_k[None, :]
        p_gj = g + j * H * K + (i_hg * BH + o_h)[:, None] * K + o_k[None, :]
        b_kj = tl.load(p_kj, mask=m_h[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_gj = tl.load(p_gj, mask=m_h[:, None] & m_k[None, :], other=0.0).to(tl.float32)

        b_kgj = b_kj * exp2(b_g - b_gj)
        b_kgj = tl.where(m_k[None, :], b_kgj, 0.0)
        b_Aqk = tl.sum(b_q * b_kgj, axis=1) * scale
        b_Akk = tl.sum(b_k * b_kgj, axis=1) * tl.where(j < i_t, 1.0, 0.0)

        tl.store(
            Aqk + i_t * H * BT + (i_hg * BH + o_h) * BT + j % BT,
            b_Aqk.to(Aqk.dtype.element_ty), mask=m_h,
        )
        tl.store(
            Akk + i_t * H * BC + (i_hg * BH + o_h) * BC + j - i_ts,
            b_Akk.to(Akk.dtype.element_ty), mask=m_h,
        )



# ===== launcher / PyTorch golden / 泛化性测试 =====
def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    else:
        torch.npu.synchronize()


def _launch_token_parallel(q, k, g, b, Aqk, Akkd, scale, cu_seqlens):
    # mirrors chunk_gdn2_fwd_intra_token_parallel: BT=64, BC=16; BH comes from the autotune config (BH=2)
    B, T, H, K = q.shape
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    grid = (B * T, triton.cdiv(H, 2))
    chunk_gdn2_fwd_kernel_intra_token_parallel[grid](
        q=q, k=k, g=g, b=b, Aqk=Aqk, Akk=Akkd, scale=scale, cu_seqlens=cu_seqlens,
        N=N, T=T, H=H, K=K, BK=triton.next_power_of_2(K), BT=64, BC=16,
    )


def _golden_token_parallel(q, k, g, b, seqs, scale):
    # token i vs j in the same 16-token sub-chunk with j <= i:
    #   Aqk[i, j] = scale * sum_k q_i k_j exp2(g_i - g_j)
    #   Akkd[i, j - i_ts] = sum_k (b_i k_i) k_j exp2(g_i - g_j) for j < i (0 on the diagonal)
    BC, BT = 16, 64
    B, T, H = k.shape[:3]
    Aqk_ref = torch.full((B, T, H, BT), 7.5)            # 7.5 = untouched sentinel
    Akkd_ref = torch.zeros(B, T, H, BC)
    for i, s, e in seqs:
        for c in range((e - s + BT - 1) // BT):
            for sc in range(4):
                r = torch.arange(s + c * BT + sc * BC, min(e, s + c * BT + (sc + 1) * BC))
                if len(r) == 0:
                    continue
                for h in range(H):
                    kf, gf = k[i, r, :, h].float(), g[i, r, :, h].float()
                    qf, bf = q[i, r, :, h].float(), b[i, r, :, h].float()
                    e2 = torch.exp2(gf[:, None] - gf[None])    # e2[a, j, kk] = exp2(g_a - g_j)
                    aq = scale * torch.einsum('ik,jk,ijk->ij', qf, kf, e2)
                    akk = torch.einsum('ik,jk,ijk->ij', bf * kf, kf, e2)
                    Aqk_ref[i, :, h, :][r, sc * BC:(sc + 1) * BC] = torch.tril(aq)
                    Akkd_ref[i, :, h, :][r] = torch.tril(akk, diagonal=-1)
    return Aqk_ref, Akkd_ref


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


def _norm(t):
    return t / (t * t).sum(-1, keepdim=True).sqrt()


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(dtype="bf16", B=2, T=50, H=3, K=64, cu=None), id="bf16_h3_k64"),
        pytest.param(dict(dtype="fp16", B=1, T=64, H=1, K=40, cu=None), id="fp16_k40"),
        pytest.param(dict(dtype="bf16", B=1, T=77, H=2, K=64, cu=[0, 20, 77]), id="bf16_varlen"),
    ],
)
def test_chunk_gdn2_fwd_kernel_intra_token_parallel(case):
    dt, B, T, H, K = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"]
    gen = torch.Generator().manual_seed(1041)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=DEVICE)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    k = _norm(torch.randn(B, T, H, K, generator=gen)).to(DEVICE, dt)
    q = (torch.randn(B, T, H, K, generator=gen) * 0.5).to(DEVICE, dt)
    b = torch.rand(B, T, H, K, generator=gen).to(DEVICE, dt)
    g = -torch.cumsum(torch.rand(B, T, H, K, generator=gen) * 0.05, dim=1).to(DEVICE, dt)
    scale = K ** -0.5
    Aqk = torch.full((B, T, H, 64), 7.5, dtype=dt, device=DEVICE)
    Akkd = torch.zeros(B, T, H, 16, dtype=torch.float32, device=DEVICE)

    _launch_token_parallel(q, k, g, b, Aqk, Akkd, scale, cu)
    _sync()
    gAqk, gAkkd = _golden_token_parallel(q.cpu(), k.cpu(), g.cpu(), b.cpu(), seqs, scale)
    assert Aqk.dtype == dt and Akkd.dtype == torch.float32
    _compare(Aqk, gAqk, case["dtype"], "Aqk")
    _compare(Akkd, gAkkd, "fp32", "Akkd")
