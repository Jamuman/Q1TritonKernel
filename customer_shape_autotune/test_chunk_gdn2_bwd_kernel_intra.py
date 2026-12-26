# SPDX-License-Identifier: Apache-2.0
"""chunk_gdn2_bwd_kernel_intra 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk_bwd_intra.py#L35
Local source: upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_bwd_intra.py#L35 (commit c898686)
上游参考: test_npu/upstream/flash_linear_attention__test_gdn2.py
  （fla GDN2 上游测试移植；该文件中与该算子相关的用例只通过整条 chunk_gdn2/chunk 算子链的
  wrapper 端到端验证，无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel
  泛化测试 test_npu/043_test_chunk_gdn2_bwd_kernel_intra.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Intra-chunk GDN-2 backward (BT=64, BC=16, BK=min(32, next_pow2(K))): from dAqk/dAkk [B, T, H, BT] it accumulates into the running dq, dk (q/k dtype), dg (fp32) and db (fp32, K-dim, via the [NK, B, T, H, BK] partial buffer that the launcher permutes back and adds). dq2[t] = dq[t] + sum_{j<t} dAqk[t,j] k_j exp2(g_t - g_j) + dAqk[t,t] k_t; dk2[t] = b_t * sum_{j<t} dAkk[t,j] k_j exp2(g_t - g_j) + dAkk[t,t] q_t + dk[t] + sum_{j>t} dAkk[j,t] (q_j + b_j k_j) exp2(g_j - g_t); dg2 and db follow the same sums.
Generalization: bf16 partial chunk (T=100, K=64 -> two K blocks); fp16 K=20 (BK=16, one K block) with SAFE_GATE=True; bf16 varlen cu_seqlens=[0, 33, 100] with K=48.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: fla_cache_autotune (12 configs) is replaced by triton.autotune with one config (num_warps=4, num_stages=2, same key). SAFE_GATE_DOT_PRECISION is fixed to 'ieee' (upstream uses bf16x3 where supported) and USE_GATHER=False (pointer path, same math). Tolerances follow the input dtype (bf16 3e-2, fp16 2e-2) for all outputs because the off-diagonal contributions are fp32 tl.dot products of dtype-valued operands (backend default tf32/hf32 precision). unflatten_program_id, exp2 and RCP_LN2 are sliced verbatim from fla/ops/utils.
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_chunk_gdn2_bwd_kernel_intra_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（seed=1043、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用 _launch_bwd_intra
  launcher（不含 golden/断言），热身一次后统一交给
  test_common.profiling_test(fn_triton, device_type, torch.device(DEVICE)) 采集，
  _profiling_test 不可用或无加速器时 skip。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
SAFE_GATE_DOT_PRECISION = tl.constexpr('ieee')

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


# ----- upstream_repos/flash-linear-attention/fla/ops/utils/op.py#L46-L47 -----
@triton.jit
def exp2(x): return tl.math.exp2(x.to(tl.float32))


# ----- upstream_repos/flash-linear-attention/fla/ops/utils/constant.py#L10-L10 -----
RCP_LN2 = 1.4426950216


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_bwd_intra.py#L22-L24 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_bwd_intra.py#L34-L302 -----
@triton.autotune(configs=[triton.Config({}, num_warps=4, num_stages=2)], key=['BK', 'NC', 'BT'])
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gdn2_bwd_kernel_intra(
    q,
    k,
    g,
    b,
    dAqk,
    dAkk,
    dq,
    dq2,
    dk,
    dk2,
    dg,
    dg2,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC

    all = B.to(tl.int64) * T
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K

    dAqk += (bos * H + i_h) * BT
    dAkk += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dq2 += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dk2 += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    dg2 += (bos * H + i_h) * K
    db += (i_k * all + bos) * H * BK + i_h * BK

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    m_c = o_c < T
    m_kc = m_c[:, None] & m_k[None, :]
    p_g = g + o_c[:, None] * (H * K) + o_k[None, :]
    b_g = tl.load(p_g, mask=m_kc, other=0.0).to(tl.float32)

    p_b = b + o_c[:, None] * (H * K) + o_k[None, :]
    b_b = tl.load(p_b, mask=m_kc, other=0.0)

    b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

    if i_i > 0:
        p_gn = g + i_ti * H * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dj = m_c[:, None] & ((i_j * BC + o_i)[None, :] < BT)
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_dAqk = dAqk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :]
            p_dAkk = dAkk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :]
            b_kj = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_kj * exp2(b_gn - b_gk)
            b_dAqk = tl.load(p_dAqk, mask=m_dj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dj, other=0.0)
            b_dq2 = tl.dot(b_dAqk, b_kg, b_dq2)
            b_dk2 = tl.dot(b_dAkk, b_kg, b_dk2)
        b_gqn = exp2(b_g - b_gn)
        b_dq2 *= b_gqn
        b_dk2 *= b_gqn

    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i) * H * BT + i_i * BC
    p_kj = k + i_ti * H * K + o_k
    p_gkj = g + i_ti * H * K + o_k

    p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H * K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_kc, other=0.0)
    b_k = tl.load(p_k, mask=m_kc, other=0.0)

    # i == j terms of dAqk cancel in dg only up to fp32 rounding, which dominates under strong decay: keep them out of dg;
    # dAkk is strictly lower triangular
    p_dd = o_c * (H * BT) + i_i * BC + o_i
    b_dAqk_ii = tl.load(dAqk + p_dd, mask=m_c, other=0.0).to(tl.float32)[:, None]

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            p_gn = g + i_ti * H * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

        m_dd = m_c[:, None] & ((i_i * BC + o_i)[None, :] < BT)
        p_dAqk = dAqk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
        p_dAkk = dAkk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
        b_dAqk_diag_qk = tl.load(p_dAqk, mask=m_dd, other=0.0).to(tl.float32)
        b_dAkk_diag_qk = tl.load(p_dAkk, mask=m_dd, other=0.0).to(tl.float32)

        m_i_diag_qk = (o_i[:, None] > o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_qk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_qk = tl.where(m_i_diag_qk, b_dAqk_diag_qk, 0.)
        b_dAkk_diag_qk = tl.where(m_i_diag_qk, b_dAkk_diag_qk, 0.)
        b_g_diag_qk = tl.where(m_j_diag_qk, b_g - b_gn, 0.)
        exp_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(b_g_diag_qk), 0.)
        exp_neg_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(-b_g_diag_qk), 0.)

        b_k_exp_diag_qk = b_k * exp_neg_b_g_diag_qk
        b_dq2 += tl.dot(b_dAqk_diag_qk, b_k_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
        b_dk2 += tl.dot(b_dAkk_diag_qk, b_k_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            b_dAqk = tl.load(dAqk + o_dA + j, mask=m_dA, other=0)
            b_dAkk = tl.load(dAkk + o_dA + j, mask=m_dA, other=0)
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            m_i = o_i[:, None] > j
            b_gqk = exp2(b_g - b_gkj[None, :])
            b_dq2 += tl.where(m_i, b_dAqk[:, None] * b_kj[None, :] * b_gqk, 0.)
            b_dk2 += tl.where(m_i, b_dAkk[:, None] * b_kj[None, :] * b_gqk, 0.)

            p_kj += H * K
            p_gkj += H * K

    # db gets the elementwise b * k contribution from dk2 (before b is folded
    # back into dk2 itself); then dk2 is rescaled by the channel-wise gate.
    b_db_tile = b_dk2 * b_k
    b_dk2 = b_dk2 * b_b

    o_db = tl.arange(0, BK)
    m_db = m_c[:, None] & (o_db[None, :] < BK)
    p_dq = dq + o_c[:, None] * (H * K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (H * K) + o_k[None, :]
    p_db = db + o_c[:, None] * (H * BK) + o_db[None, :]

    b_dg2 = b_q * b_dq2
    b_dq2 = b_dq2 + b_dAqk_ii * b_k + tl.load(p_dq, mask=m_kc, other=0.0)
    tl.store(p_dq2, b_dq2.to(p_dq2.dtype.element_ty), mask=m_kc)
    tl.store(p_db, b_db_tile.to(p_db.dtype.element_ty), mask=m_db)

    tl.debug_barrier()
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        p_gn = g + (min(i_ti + BC, T) - 1) * H * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dj = ((i_i * BC + o_i)[:, None] < BT) & m_j[None, :]
            p_q = q + o_j[:, None] * (H * K) + o_k[None, :]
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_bj = b + o_j[:, None] * (H * K) + o_k[None, :]
            p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT)
            p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT)
            b_bj = tl.load(p_bj, mask=m_jk, other=0.0)
            b_qj = tl.load(p_q, mask=m_jk, other=0.0)
            b_kbj = tl.load(p_k, mask=m_jk, other=0.0) * b_bj
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0).to(tl.float32)
            b_dAqk = tl.load(p_dAqk, mask=m_dj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dj, other=0.0)
            b_gkn = exp2(b_gk - b_gn)
            b_qg = b_qj * tl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kbj * tl.where(m_j[:, None], b_gkn, 0)
            b_dkt = tl.dot(b_dAqk, b_qg, b_dkt)
            b_dkt = tl.dot(b_dAkk, b_kbg, b_dkt)
        b_dkt *= exp2(b_gn - b_g)

    o_dA = i_ti * H * BT + i_i * BC + o_i
    p_qj = q + i_ti * H * K + o_k
    p_kj = k + i_ti * H * K + o_k
    p_gkj = g + i_ti * H * K + o_k
    p_bj_ptr = b + i_ti * H * K + o_k

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            p_gn = g + i_ti * H * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
        p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
        b_q = tl.load(p_q, mask=m_kc, other=0.0)
        m_dk = ((i_i * BC + o_i)[:, None] < BT) & m_c[None, :]
        p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT)
        p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT)
        b_dAqk_diag_kk = tl.load(p_dAqk, mask=m_dk, other=0.0).to(tl.float32)
        b_dAkk_diag_kk = tl.load(p_dAkk, mask=m_dk, other=0.0).to(tl.float32)

        m_i_diag_kk = (o_i[:, None] < o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_kk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_kk = tl.where(m_i_diag_kk, b_dAqk_diag_kk, 0.)
        b_dAkk_diag_kk = tl.where(m_i_diag_kk, b_dAkk_diag_kk, 0.)
        b_g_diag_kk = tl.where(m_j_diag_kk, b_g - b_gn, 0.)
        exp_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(b_g_diag_kk), 0.)
        exp_neg_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(-b_g_diag_kk), 0.)

        b_q_exp = b_q * exp_b_g_diag_kk
        b_kb_exp = b_k * b_b * exp_b_g_diag_kk

        b_dkt += tl.dot(b_dAqk_diag_kk, b_q_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
        b_dkt += tl.dot(b_dAkk_diag_kk, b_kb_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            b_dAqk = tl.load(dAqk + o_dA + j * H * BT)
            b_dAkk = tl.load(dAkk + o_dA + j * H * BT)
            b_qj = tl.load(p_qj, mask=m_k, other=0).to(tl.float32)
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_bj = tl.load(p_bj_ptr, mask=m_k, other=0).to(tl.float32)
            b_kbj = b_kj * b_bj
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            m_i = o_i[:, None] < j
            b_gkq = exp2(b_gkj[None, :] - b_g)
            b_dkt += tl.where(m_i, b_dAqk[:, None] * b_qj[None, :] * b_gkq, 0.)
            b_dkt += tl.where(m_i, b_dAkk[:, None] * b_kbj[None, :] * b_gkq, 0.)

            p_qj += H * K
            p_kj += H * K
            p_gkj += H * K
            p_bj_ptr += H * K

    p_dk = dk + o_c[:, None] * (H * K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (H * K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (H * K) + o_k[None, :]
    p_dg2 = dg2 + o_c[:, None] * (H * K) + o_k[None, :]

    b_dg2 += (b_dk2 - b_dkt) * b_k + tl.load(p_dg, mask=m_kc, other=0.0)
    b_dk2 += b_dAqk_ii * b_q
    b_dk2 += tl.load(p_dk, mask=m_kc, other=0.0)
    b_dk2 += b_dkt

    tl.store(p_dk2, b_dk2.to(p_dk2.dtype.element_ty), mask=m_kc)
    tl.store(p_dg2, b_dg2.to(p_dg2.dtype.element_ty), mask=m_kc)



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


def _launch_bwd_intra(q, k, g, b, dAqk, dAkk, dq, dk, db, dg, cu_seqlens, safe_gate):
    # mirrors chunk_gdn2_bwd_intra: BT=64, BC=16, BK=min(32, next_pow2(K)), GATE_SHIFT=2*RCP_LN2
    B, T, H, K = k.shape
    BT, BC = 64, min(16, 64)
    BK = min(32, triton.next_power_of_2(K))
    chunk_indices, NT = None, triton.cdiv(T, BT)
    if cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT, k.device)
        NT = len(chunk_indices)
    NC, NK = triton.cdiv(BT, BC), triton.cdiv(K, BK)
    dq2, dk2 = torch.empty_like(q), torch.empty_like(k)
    db2 = torch.empty(NK, B, T, H, BK, dtype=torch.float32, device=q.device)
    dg2 = torch.empty_like(dg, dtype=torch.float32)
    grid = (NK * NC * NT, B * H)
    chunk_gdn2_bwd_kernel_intra[grid](
        q=q, k=k, g=g, b=b, dAqk=dAqk, dAkk=dAkk, dq=dq, dq2=dq2, dk=dk, dk2=dk2,
        dg=dg, dg2=dg2, db=db2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        B=B, T=T, H=H, K=K, BT=BT, BC=BC, BK=BK, NC=NC, SAFE_GATE=safe_gate,
        GATE_SHIFT=2. * RCP_LN2, USE_GATHER=False,
    )
    db_total = db + db2.permute(1, 2, 3, 0, 4).contiguous().reshape(B, T, H, NK * BK)[..., :K]
    return dq2, dk2, db_total, dg2


def _golden_bwd_intra(q, k, g, b, dAqk, dAkk, dq, dk, db, dg, seqs, safe_gate):
    # tokens t, j of one 64-token chunk; Dq[t, j] = dAqk[t, j], Dk[t, j] = dAkk[t, j]
    #   dq2 = dq + sum_{j<t} Dq[t, j] k_j e^(g_t - g_j) + Dq[t, t] k_t
    #   dk2 = b_t * sum_{j<t} Dk[t, j] k_j e^(g_t - g_j) + Dk[t, t] q_t + dk + sum_{j>t} Dk[j, t] (q_j + b_j k_j) e^(g_j - g_t)
    #   db += k_t * sum_{j<t} Dk[t, j] k_j e^(g_t - g_j);  dg2 = q_t * dq_part + (b_t * dk_part - dk_later) * k_t + dg
    BT = 64
    B, T, H = k.shape[:3]
    K = k.shape[3]
    dq2, dk2, db_out, dg2 = (torch.zeros(B, T, H, K) for _ in range(4))
    lower = torch.tril(torch.ones(BT, BT, dtype=torch.bool), diagonal=-1)

    def pad(x):
        p = torch.zeros(BT, K)
        p[:len(x)] = x
        return p

    for i, s, e in seqs:
        for c in range((e - s + BT - 1) // BT):
            r = torch.arange(s + c * BT, min(e, s + (c + 1) * BT))
            n = len(r)
            for hh in range(H):
                kf, gf = pad(k[i, r, :, hh].float()), pad(g[i, r, :, hh].float())
                bf, qf = pad(b[i, r, :, hh].float()), pad(q[i, r, :, hh].float())
                dqf, dkf = pad(dq[i, r, :, hh].float()), pad(dk[i, r, :, hh].float())
                Dq, Dk = torch.zeros(BT, BT), torch.zeros(BT, BT)
                Dq[:n, :n], Dk[:n, :n] = dAqk[i, r, hh, :n].float(), dAkk[i, r, hh, :n].float()
                e2 = torch.exp2(gf[:, None] - gf[None])       # e2[t, j, kk] = exp2(g_t - g_j)
                dk_earlier = torch.einsum('tj,jk,tjk->tk', torch.where(lower, Dk, 0.0), kf, e2)
                dq_part = torch.einsum('tj,jk,tjk->tk', torch.where(lower, Dq, 0.0), kf, e2)
                dq_part = dq_part + torch.diagonal(Dq)[:, None] * kf
                DkT = torch.where(lower.t(), Dk.t(), 0.0)    # DkT[t, j] = Dk[j, t] for j > t
                dk_later = torch.einsum('tj,jk,jtk->tk', DkT, qf + bf * kf, e2)
                db_out[i, r, :, hh] = (kf * dk_earlier)[:n] + db[i, r, :, hh].float()
                dq2[i, r, :, hh] = dq_part[:n] + dqf[:n]
                dg2[i, r, :, hh] = (qf * dq_part + (bf * dk_earlier - dk_later) * kf)[:n] + dg[i, r, :, hh].float()
                dk2[i, r, :, hh] = (bf * dk_earlier + torch.diagonal(Dk)[:, None] * qf + dk_later + dkf)[:n]
    return dq2, dk2, db_out, dg2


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
        pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, cu=None, safe=False), id="bf16_partial_chunk"),
        pytest.param(dict(dtype="fp16", B=2, T=40, H=1, K=20, cu=None, safe=True), id="fp16_safe_gate_k20"),
        pytest.param(dict(dtype="bf16", B=1, T=100, H=1, K=48, cu=[0, 33, 100], safe=False), id="bf16_varlen"),
    ],
)
def test_chunk_gdn2_bwd_kernel_intra(case):
    dt, B, T, H, K = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"]
    gen = torch.Generator().manual_seed(1043)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=DEVICE)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    k = _norm(torch.randn(B, T, H, K, generator=gen)).to(DEVICE, dt)
    q = (torch.randn(B, T, H, K, generator=gen) * 0.5).to(DEVICE, dt)
    b = torch.rand(B, T, H, K, generator=gen).to(DEVICE, dt)
    g = -torch.cumsum(torch.rand(B, T, H, K, generator=gen) * 0.05, dim=1).to(DEVICE, dt)
    # dAqk (lower incl. diagonal) and dAkk (strictly lower) as produced by the WY backward
    dAqk, dAkk = torch.zeros(B, T, H, 64), torch.zeros(B, T, H, 64)
    for i, s, e in seqs:
        for c in range((e - s + 63) // 64):
            r = torch.arange(s + c * 64, min(e, s + c * 64 + 64))
            n = len(r)
            lo = torch.tril(torch.randn(n, 64, generator=gen) * 0.3, diagonal=-1)
            dAqk[i, r] = (lo + torch.diag(torch.randn(n, generator=gen) * 0.3))[:, None, :].expand(n, H, 64)
            dAkk[i, r] = lo[:, None, :].expand(n, H, 64)
    dAqk, dAkk = dAqk.contiguous().to(DEVICE, dt), dAkk.contiguous().to(DEVICE, dt)
    dq, dk = (torch.randn(B, T, H, K, generator=gen) * 0.3).to(DEVICE, dt), (torch.randn(B, T, H, K, generator=gen) * 0.3).to(DEVICE, dt)
    dg, db = (torch.randn(B, T, H, K, generator=gen) * 0.3).to(DEVICE), (torch.randn(B, T, H, K, generator=gen) * 0.3).to(DEVICE)

    dq2, dk2, db_total, dg2 = _launch_bwd_intra(q, k, g, b, dAqk, dAkk, dq, dk, db, dg, cu, case["safe"])
    _sync()
    refs = _golden_bwd_intra(q.cpu(), k.cpu(), g.cpu(), b.cpu(), dAqk.cpu(), dAkk.cpu(), dq.cpu(), dk.cpu(), db.cpu(), dg.cpu(), seqs, case["safe"])
    assert dq2.dtype == dt and dk2.dtype == dt and dg2.dtype == torch.float32 and db_total.dtype == torch.float32
    for name, out, ref in zip(["dq", "dk", "db", "dg"], [dq2, dk2, db_total, dg2], refs):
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
    pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, cu=None, safe=False), id="bf16_partial_chunk"),
    pytest.param(dict(dtype="fp16", B=2, T=40, H=1, K=20, cu=None, safe=True), id="fp16_safe_gate_k20"),
    pytest.param(dict(dtype="bf16", B=1, T=100, H=1, K=48, cu=[0, 33, 100], safe=False), id="bf16_varlen"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=1043、同 dtype/数值范围）直接建在目标设备上。"""
    dt, B, T, H, K = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"]
    torch.manual_seed(1043)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=device)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(case["cu"][i]), int(case["cu"][i + 1])) for i in range(len(case["cu"]) - 1)]
    k = _norm(torch.randn(B, T, H, K, device=device)).to(dt)
    q = (torch.randn(B, T, H, K, device=device) * 0.5).to(dt)
    b = torch.rand(B, T, H, K, device=device).to(dt)
    g = -torch.cumsum(torch.rand(B, T, H, K, device=device) * 0.05, dim=1).to(dt)
    # dAqk (lower incl. diagonal) and dAkk (strictly lower) as produced by the WY backward
    dAqk = torch.zeros(B, T, H, 64, device=device)
    dAkk = torch.zeros(B, T, H, 64, device=device)
    for i, s, e in seqs:
        for c in range((e - s + 63) // 64):
            r = torch.arange(s + c * 64, min(e, s + c * 64 + 64), device=device)
            n = len(r)
            lo = torch.tril(torch.randn(n, 64, device=device) * 0.3, diagonal=-1)
            dAqk[i, r] = (lo + torch.diag(torch.randn(n, device=device) * 0.3))[:, None, :].expand(n, H, 64)
            dAkk[i, r] = lo[:, None, :].expand(n, H, 64)
    dAqk, dAkk = dAqk.contiguous().to(dt), dAkk.contiguous().to(dt)
    dq = (torch.randn(B, T, H, K, device=device) * 0.3).to(dt)
    dk = (torch.randn(B, T, H, K, device=device) * 0.3).to(dt)
    dg = torch.randn(B, T, H, K, device=device) * 0.3
    db = torch.randn(B, T, H, K, device=device) * 0.3
    return q, k, g, b, dAqk, dAkk, dq, dk, db, dg, cu


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_chunk_gdn2_bwd_kernel_intra_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_bwd_intra。"""
    device_type = DEVICE
    device = torch.device(device_type)
    inputs = _make_perf_inputs(case, device)

    def fn_triton():
        _launch_bwd_intra(*inputs, case["safe"])

    fn_triton()  # 预热一次（触发编译/autotune 缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
