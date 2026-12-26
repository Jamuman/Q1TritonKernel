# SPDX-License-Identifier: Apache-2.0
"""chunk_gdn2_fwd_kernel_inter_solve 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk_fwd_intra.py#L152
Local source: upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L152 (commit c898686)
上游参考: test_npu/upstream/flash_linear_attention__test_gdn2.py
  （fla GDN2 上游测试移植；该文件中与该算子相关的用例只通过整条 chunk_gdn2/chunk 算子链的
  wrapper 端到端验证，无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel
  泛化测试 test_npu/039_test_chunk_gdn2_fwd_kernel_inter_solve.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Inter-sub-chunk step of the GDN-2 chunked forward (BT=64, BC=16). Writes the strictly-block-lower off-diagonal blocks of Aqk[i, j] = scale * sum_k q[i,k] k[j,k] exp2(g[i,k] - g[j,k]) and, using the diagonal blocks given in Akkd (raw block or already solved inverse), stores the full chunk inverse A = (I + L)^-1 rows into Akk [B, T, H, BT].
Generalization: bf16 partial chunk (T=100: 3 of 4 sub-chunks in chunk 1); fp16 K=40 (< BK) with USE_SAFE_GATE=True (Akkd already solved); bf16 varlen cu_seqlens=[0, 33, 100].
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: fla_cache_autotune (6 configs over BK/num_warps) is replaced by triton.autotune with one config BK=64, num_warps=2 (same key). SOLVE_TRIL_DOT_PRECISION is fixed to 'ieee' (upstream picks tf32 on Ampere+) so the solve dots are exact on every backend. Only bf16/fp16 variants are used: fp32 tl.dot default precision (tf32/hf32) cannot meet the 1e-4 fp32 tolerance. Tolerances: bf16 3e-2, fp16 2e-2.
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_chunk_gdn2_fwd_kernel_inter_solve_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（seed=1039、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用 _launch_solve
  launcher（不含 golden/断言），热身一次后统一交给
  test_common.profiling_test(fn_triton, device_type, torch.device(device_type)) 采集，
  _profiling_test 不可用或无加速器时 skip。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
SOLVE_TRIL_DOT_PRECISION = tl.constexpr('ieee')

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


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L139-L141 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L151-L403 -----
@triton.autotune(configs=[triton.Config({'BK': 64}, num_warps=2)], key=['H', 'K', 'BC'])
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_fwd_kernel_inter_solve(
    q,
    k,
    g,
    b,
    Aqk,
    Akkd,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_SAFE_GATE: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT >= T:
        return

    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K
    Aqk += (bos * H + i_h) * BT
    Akk += (bos * H + i_h) * BT
    Akkd += (bos * H + i_h) * BC

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)

    b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)

    b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K

        p_k0 = k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :]
        p_g0 = g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_tc0[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_g0 = tl.load(p_g0, mask=m_tc0[:, None] & m_k[None, :], other=0.0).to(tl.float32)

        if i_tc1 < T:
            p_q1 = q + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            p_k1 = k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            p_g1 = g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            p_b1 = b + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            b_q1 = tl.load(p_q1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_k1 = tl.load(p_k1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_g1 = tl.load(p_g1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_b1 = tl.load(p_b1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_gn1 = tl.load(g + i_tc1 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            b_gqn = tl.where(m_tc1[:, None], exp2(b_g1 - b_gn1[None, :]), 0)
            b_kgt = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0))
            b_bk1 = b_b1 * b_k1
            b_Aqk10 = tl.dot(b_q1 * b_gqn, b_kgt, b_Aqk10)
            b_Akk10 = tl.dot(b_bk1 * b_gqn, b_kgt, b_Akk10)

            if i_tc2 < T:
                p_q2 = q + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                p_k2 = k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                p_g2 = g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                p_b2 = b + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                b_q2 = tl.load(p_q2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_k2 = tl.load(p_k2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_g2 = tl.load(p_g2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_b2 = tl.load(p_b2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0)
                b_qg2 = b_q2 * b_gqn2
                b_bkg2 = (b_b2 * b_k2) * b_gqn2
                b_kgt = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0))
                b_Aqk20 = tl.dot(b_qg2, b_kgt, b_Aqk20)
                b_Akk20 = tl.dot(b_bkg2, b_kgt, b_Akk20)
                b_kgt = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1))
                b_Aqk21 = tl.dot(b_qg2, b_kgt, b_Aqk21)
                b_Akk21 = tl.dot(b_bkg2, b_kgt, b_Akk21)

                if i_tc3 < T:
                    p_q3 = q + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    p_k3 = k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    p_g3 = g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    p_b3 = b + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    b_q3 = tl.load(p_q3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_k3 = tl.load(p_k3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_g3 = tl.load(p_g3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_b3 = tl.load(p_b3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
                    b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0)
                    b_qg3 = b_q3 * b_gqn3
                    b_bkg3 = (b_b3 * b_k3) * b_gqn3
                    b_kgt = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0))
                    b_Aqk30 = tl.dot(b_qg3, b_kgt, b_Aqk30)
                    b_Akk30 = tl.dot(b_bkg3, b_kgt, b_Akk30)
                    b_kgt = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1))
                    b_Aqk31 = tl.dot(b_qg3, b_kgt, b_Aqk31)
                    b_Akk31 = tl.dot(b_bkg3, b_kgt, b_Akk31)
                    b_kgt = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2))
                    b_Aqk32 = tl.dot(b_qg3, b_kgt, b_Aqk32)
                    b_Akk32 = tl.dot(b_bkg3, b_kgt, b_Akk32)

    if i_tc1 < T:
        p_Aqk10 = Aqk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :]
        tl.store(p_Aqk10, (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
    if i_tc2 < T:
        p_Aqk20 = Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :]
        p_Aqk21 = Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
        tl.store(p_Aqk20, (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
        tl.store(p_Aqk21, (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
    if i_tc3 < T:
        p_Aqk30 = Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :]
        p_Aqk31 = Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
        p_Aqk32 = Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
        tl.store(p_Aqk30, (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
        tl.store(p_Aqk31, (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(p_Aqk32, (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))

    p_Akk00 = Akkd + (i_tc0 + o_i)[:, None] * (H * BC) + o_i[None, :]
    p_Akk11 = Akkd + (i_tc1 + o_i)[:, None] * (H * BC) + o_i[None, :]
    p_Akk22 = Akkd + (i_tc2 + o_i)[:, None] * (H * BC) + o_i[None, :]
    p_Akk33 = Akkd + (i_tc3 + o_i)[:, None] * (H * BC) + o_i[None, :]
    b_Ai00 = tl.load(p_Akk00, mask=m_tc0[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai11 = tl.load(p_Akk11, mask=m_tc1[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai22 = tl.load(p_Akk22, mask=m_tc2[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai33 = tl.load(p_Akk33, mask=m_tc3[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)

    if not USE_SAFE_GATE:
        m_A = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_Ai00 = -tl.where(m_A, b_Ai00, 0)
        b_Ai11 = -tl.where(m_A, b_Ai11, 0)
        b_Ai22 = -tl.where(m_A, b_Ai22, 0)
        b_Ai33 = -tl.where(m_A, b_Ai33, 0)

        for i in range(2, min(BC, T - i_tc0)):
            b_a00 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a00 = tl.where(o_i < i, b_a00, 0.)
            b_a00 += tl.sum(b_a00[:, None] * b_Ai00, 0)
            b_Ai00 = tl.where((o_i == i)[:, None], b_a00, b_Ai00)
        for i in range(BC + 2, min(2 * BC, T - i_tc0)):
            b_a11 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a11 = tl.where(o_i < i - BC, b_a11, 0.)
            b_a11 += tl.sum(b_a11[:, None] * b_Ai11, 0)
            b_Ai11 = tl.where((o_i == i - BC)[:, None], b_a11, b_Ai11)
        for i in range(2 * BC + 2, min(3 * BC, T - i_tc0)):
            b_a22 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a22 = tl.where(o_i < i - 2 * BC, b_a22, 0.)
            b_a22 += tl.sum(b_a22[:, None] * b_Ai22, 0)
            b_Ai22 = tl.where((o_i == i - 2 * BC)[:, None], b_a22, b_Ai22)
        for i in range(3 * BC + 2, min(4 * BC, T - i_tc0)):
            b_a33 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a33 = tl.where(o_i < i - 3 * BC, b_a33, 0.)
            b_a33 += tl.sum(b_a33[:, None] * b_Ai33, 0)
            b_Ai33 = tl.where((o_i == i - 3 * BC)[:, None], b_a33, b_Ai33)

        b_Ai00 += m_I
        b_Ai11 += m_I
        b_Ai22 += m_I
        b_Ai33 += m_I

    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai00,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_Akk21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai11,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai22,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )

    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_Akk20, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk21, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk31, b_Ai11, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk32, b_Ai21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk30, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk31, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk32, b_Ai20, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )

    p_Akk00 = Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk10 = Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk11 = Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
    p_Akk20 = Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk21 = Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
    p_Akk22 = Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_Akk30 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk31 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
    p_Akk32 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_Akk33 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :]

    tl.store(p_Akk00, b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk10, b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk11, b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(p_Akk20, b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk21, b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(p_Akk22, b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk30, b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk31, b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(p_Akk32, b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk33, b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))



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


def _launch_solve(q, k, g, b, Akkd, Aqk, Akk, scale, cu_seqlens, safe_gate):
    # mirrors chunk_gdn2_fwd_intra: BT=chunk_size=64, BC=16; BK comes from the autotune config
    B, T, H, K = k.shape
    BT, BC = 64, 16
    chunk_indices, NT = None, triton.cdiv(T, BT)
    if cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT, k.device)
        NT = len(chunk_indices)
    chunk_gdn2_fwd_kernel_inter_solve[(NT, B * H)](
        q=q, k=k, g=g, b=b, Aqk=Aqk, Akkd=Akkd, Akk=Akk, scale=scale,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T, H=H, K=K,
        BT=BT, BC=BC, USE_SAFE_GATE=safe_gate,
    )


def _diag_blocks(k, b, g, seqs, solved):
    # Akkd [B, T, H, 16]: per 16-token sub-chunk, the strictly-lower block of
    # sum_k b_i k_i k_j exp2(g_i - g_j) (or its solved inverse (I + block)^-1 for the safe-gate path)
    B, T, H = k.shape[:3]
    out = torch.zeros(B, T, H, 16)
    for i, s, e in seqs:
        for c in range((e - s + 63) // 64):
            for sc in range(4):
                r = torch.arange(s + c * 64 + sc * 16, min(e, s + c * 64 + (sc + 1) * 16))
                if len(r) == 0:
                    continue
                for h in range(H):
                    kf, gf, bf = k[i, r, :, h].float(), g[i, r, :, h].float(), b[i, r, :, h].float()
                    L = torch.einsum('ik,jk,ijk->ij', bf * kf, kf, torch.exp2(gf[:, None] - gf[None]))
                    L = torch.tril(L, diagonal=-1)
                    out[i, r, h, :len(r)] = torch.linalg.inv(torch.eye(16) + L)[:len(r)] if solved else L
    return out


def _golden_solve(q, k, g, b, Akkd, seqs, scale, safe_gate):
    BT, BC = 64, 16
    B, T, H = k.shape[:3]
    K = k.shape[3]
    Aqk_ref = torch.full((B, T, H, BT), 7.5, dtype=torch.float32)   # 7.5 = untouched sentinel
    Akk_ref = torch.zeros(B, T, H, BT)
    for i, s, e in seqs:
        for c in range((e - s + BT - 1) // BT):
            r = torch.arange(s + c * BT, min(e, s + (c + 1) * BT))
            n = len(r)
            for h in range(H):
                kf, gf = torch.zeros(BT, K), torch.zeros(BT, K)
                qf, bf = torch.zeros(BT, K), torch.zeros(BT, K)
                kf[:n], gf[:n], qf[:n], bf[:n] = (k[i, r, :, h].float(), g[i, r, :, h].float(),
                                                  q[i, r, :, h].float(), b[i, r, :, h].float())
                e2 = torch.exp2(gf[:, None] - gf[None])            # e2[i, j, k] = exp2(g_i - g_j)
                L = torch.einsum('ik,jk,ijk->ij', bf * kf, kf, e2)
                QK = scale * torch.einsum('ik,jk,ijk->ij', qf, kf, e2)
                Ai = torch.zeros(4, BC, BC)
                for sc in range(4):
                    m = max(min(n - sc * BC, BC), 0)
                    blk = torch.zeros(BC, BC)
                    blk[:m] = Akkd[i, r[sc * BC:sc * BC + m], h, :].float()
                    Ai[sc] = blk if safe_gate else torch.linalg.inv(torch.eye(BC) + torch.tril(blk, diagonal=-1))
                X = [[None] * 4 for _ in range(4)]
                for sc in range(4):
                    X[sc][sc] = Ai[sc]
                    for rc in range(sc):
                        acc = sum(L[sc * BC:(sc + 1) * BC, m * BC:(m + 1) * BC] @ X[m][rc] for m in range(rc, sc))
                        X[sc][rc] = -Ai[sc] @ acc
                for sc in range(4):
                    if sc * BC >= n:
                        continue
                    rows = r[sc * BC:]
                    for rc in range(sc):
                        Aqk_ref[i, :, h, :][rows, rc * BC:(rc + 1) * BC] = QK[sc * BC:n, rc * BC:(rc + 1) * BC]
                    for rc in range(sc + 1):
                        Akk_ref[i, :, h, :][rows, rc * BC:(rc + 1) * BC] = X[sc][rc][:n - sc * BC]
    return Aqk_ref, Akk_ref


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
        pytest.param(dict(dtype="fp16", B=2, T=64, H=1, K=40, cu=None, safe=True), id="fp16_safe_gate_k40"),
        pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, cu=[0, 33, 100], safe=False), id="bf16_varlen"),
    ],
)
def test_chunk_gdn2_fwd_kernel_inter_solve(case):
    dt, B, T, H, K = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"]
    gen = torch.Generator().manual_seed(1039)
    BT = 64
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

    Akkd = _diag_blocks(k.cpu(), b.cpu(), g.cpu(), seqs, case["safe"]).to(DEVICE)
    Aqk = torch.full((B, T, H, BT), 7.5, dtype=dt, device=DEVICE)
    Akk = torch.zeros(B, T, H, BT, dtype=dt, device=DEVICE)
    _launch_solve(q, k, g, b, Akkd, Aqk, Akk, scale, cu, case["safe"])
    _sync()
    gAqk, gAkk = _golden_solve(q.cpu(), k.cpu(), g.cpu(), b.cpu(), Akkd.cpu(), seqs, scale, case["safe"])
    assert Aqk.dtype == dt and Akk.dtype == dt and Akkd.dtype == torch.float32
    _compare(Aqk, gAqk, case["dtype"], "Aqk")
    _compare(Akk, gAkk, case["dtype"], "Akk")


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
    pytest.param(dict(dtype="fp16", B=2, T=64, H=1, K=40, cu=None, safe=True), id="fp16_safe_gate_k40"),
    pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, cu=[0, 33, 100], safe=False), id="bf16_varlen"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=1039、同 dtype/数值范围）直接建在目标设备上。"""
    dt, B, T, H, K = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"]
    torch.manual_seed(1039)
    BT = 64
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=device)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    k = _norm(torch.randn(B, T, H, K, device=device)).to(dt)
    q = (torch.randn(B, T, H, K, device=device) * 0.5).to(dt)
    b = torch.rand(B, T, H, K, device=device).to(dt)
    g = -torch.cumsum(torch.rand(B, T, H, K, device=device) * 0.05, dim=1).to(dt)
    scale = K ** -0.5

    Akkd = _diag_blocks(k.cpu(), b.cpu(), g.cpu(), seqs, case["safe"]).to(device)
    Aqk = torch.full((B, T, H, BT), 7.5, dtype=dt, device=device)
    Akk = torch.zeros(B, T, H, BT, dtype=dt, device=device)
    return q, k, g, b, Akkd, Aqk, Akk, scale, cu


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_chunk_gdn2_fwd_kernel_inter_solve_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_solve。"""
    device = torch.device(DEVICE)
    device_type = device.type
    inputs = _make_perf_inputs(case, device)

    def fn_triton():
        _launch_solve(*inputs, case["safe"])

    fn_triton()  # 预热一次（触发编译/autotune 缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
