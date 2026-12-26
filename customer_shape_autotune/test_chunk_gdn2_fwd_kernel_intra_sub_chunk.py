# SPDX-License-Identifier: Apache-2.0
"""chunk_gdn2_fwd_kernel_intra_sub_chunk 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk_fwd_intra.py#L36
Local source: upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L36 (commit c898686)
Semantics: Diagonal 16-token sub-chunk step of the GDN-2 chunked forward (BT=64). With a fixed gate anchor gn = g[first row] - 0.5*(BC-1)*GATE_SHIFT, writes Aqk[a, j] = scale * sum_k q_a k_j exp2(g_a - g_j) for j <= a (k dtype) and L[a, j] = sum_k (b_a k_a) k_j exp2(g_a - g_j) for j < a, then solves Akkd = (I + L)^-1 rows in place (fp32).
上游参考: test_npu/upstream/flash_linear_attention__test_gdn2.py
  （fla GDN2 上游测试移植；该文件中与该算子相关的用例只通过整条 chunk_gdn2/chunk 算子链的
  wrapper 端到端验证，无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel
  泛化测试 test_npu/040_test_chunk_gdn2_fwd_kernel_intra_sub_chunk.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Generalization: bf16 partial chunk (T=100); fp16 with K=48 < BK=64 (masked K tile) and T=40; bf16 varlen cu_seqlens=[0, 20, 75] with H=3.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: fla_cache_autotune (12 configs) is replaced by triton.autotune with one config (num_warps=2, num_stages=2, same key). USE_GATHER=False (portable pointer path; identical math to tl.gather). GATE_SHIFT=2*RCP_LN2 as the upstream default. Tolerances: Aqk bf16 3e-2 / fp16 2e-2; Akkd fp32 1e-3 (fp32 tl.dot uses the backend default tf32/hf32 precision on L; the (b*k) product is rounded to the input dtype by the kernel and the golden mirrors it).
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_chunk_gdn2_fwd_kernel_intra_sub_chunk_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（seed=1040、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用
  _launch_sub_chunk launcher（不含 golden/断言），热身一次后统一交给
  test_common.profiling_test(fn_triton, device_type, torch.device(device_type)) 采集，
  _profiling_test 不可用或无加速器时 skip。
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


# ----- upstream_repos/flash-linear-attention/fla/ops/utils/constant.py#L10-L10 -----
RCP_LN2 = 1.4426950216


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L23-L25 -----
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_intra.py#L35-L136 -----
@triton.autotune(configs=[triton.Config({}, num_warps=2, num_stages=2)], key=['BT', 'BC'])
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_fwd_kernel_intra_sub_chunk(
    q,
    k,
    g,
    b,
    Aqk,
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
    USE_GATHER: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
):
    i_t, i_i, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_c = i_ti + tl.arange(0, BC)
    m_c = o_c < T

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    g = g + (bos * H + i_h) * K
    b = b + (bos * H + i_h) * K
    Aqk = Aqk + (bos * H + i_h) * BT
    Akk = Akk + (bos * H + i_h) * BC

    o_k = tl.arange(0, BK)
    m_kc = m_c[:, None] & (o_k[None, :] < K)
    p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H * K) + o_k[None, :]
    p_g = g + o_c[:, None] * (H * K) + o_k[None, :]
    p_b = b + o_c[:, None] * (H * K) + o_k[None, :]

    b_q = tl.load(p_q, mask=m_kc, other=0.0)
    b_k = tl.load(p_k, mask=m_kc, other=0.0)
    b_g = tl.load(p_g, mask=m_kc, other=0.0)
    b_b = tl.load(p_b, mask=m_kc, other=0.0)

    # the first-row anchor and fixed shift cannot depend on future gates or the sequence length
    if USE_GATHER:
        b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
    else:
        p_gn = g + i_ti * H * K + tl.arange(0, BK)
        b_gn = tl.load(p_gn, mask=tl.arange(0, BK) < K, other=0.0)
        b_gn = b_gn[None, :]
    b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

    b_gm = (b_g - b_gn).to(tl.float32)
    b_gq = tl.where(m_c[:, None], exp2(b_gm), 0.)
    b_gk = tl.where(m_c[:, None], exp2(-b_gm), 0.)

    b_kgt = tl.trans(b_k * b_gk)

    b_bk = (b_b.to(tl.float32) * b_k.to(tl.float32)).to(b_k.dtype)

    b_Aqk = tl.dot(b_q * b_gq, b_kgt) * scale
    b_Akk = tl.dot(b_bk * b_gq, b_kgt)

    o_i = tl.arange(0, BC)
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    m_Aqk = m_c[:, None] & ((i_i * BC + o_i)[None, :] < BT)
    m_Akk = m_c[:, None] & (o_i[None, :] < BC)
    p_Aqk = Aqk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
    p_Akk = Akk + o_c[:, None] * (H * BC) + o_i[None, :]
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), mask=m_Aqk)
    tl.store(p_Akk, b_Akk.to(Akk.dtype.element_ty), mask=m_Akk)

    tl.debug_barrier()

    b_Ai = -b_Akk
    for i in range(2, min(BC, T - i_ti)):
        b_a = -tl.load(Akk + (i_ti + i) * H * BC + o_i)
        b_a = tl.where(o_i < i, b_a, 0.)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += m_I
    tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), mask=m_Akk)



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


def _launch_sub_chunk(q, k, g, b, Aqk, Akkd, scale, cu_seqlens):
    # mirrors the safe-gate branch of chunk_gdn2_fwd_intra: BT=64, BC=16, GATE_SHIFT=2*RCP_LN2
    B, T, H, K = k.shape
    BT, BC = 64, 16
    chunk_indices, NT = None, triton.cdiv(T, BT)
    if cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT, k.device)
        NT = len(chunk_indices)
    grid = (NT, triton.cdiv(BT, BC), B * H)
    chunk_gdn2_fwd_kernel_intra_sub_chunk[grid](
        q=q, k=k, g=g, b=b, Aqk=Aqk, Akk=Akkd, scale=scale,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T, H=H, K=K,
        BT=BT, BC=BC, BK=triton.next_power_of_2(K), USE_GATHER=False,
        GATE_SHIFT=2. * RCP_LN2,
    )


def _golden_sub_chunk(q, k, g, b, seqs, scale, dtype):
    # per 16-token sub-chunk: Aqk[a, j] = scale * sum_k q_a k_j exp2(g_a - g_j) (j <= a) and
    # Akkd = (I + L)^-1 rows with L[a, j] = sum_k round(b_a k_a) k_j exp2(g_a - g_j) (j < a)
    BC = 16
    B, T, H = k.shape[:3]
    Aqk_ref = torch.full((B, T, H, 64), 7.5)            # 7.5 = untouched sentinel
    Akkd_ref = torch.zeros(B, T, H, BC)
    for i, s, e in seqs:
        for c in range((e - s + 63) // 64):
            for sc in range(4):
                r = torch.arange(s + c * 64 + sc * BC, min(e, s + c * 64 + (sc + 1) * BC))
                n = len(r)
                if n == 0:
                    continue
                for h in range(H):
                    kf, gf = k[i, r, :, h].float(), g[i, r, :, h].float()
                    qf, bf = q[i, r, :, h].float(), b[i, r, :, h].float()
                    e2 = torch.exp2(gf[:, None] - gf[None])    # e2[a, j, k] = exp2(g_a - g_j)
                    aq = scale * torch.einsum('ik,jk,ijk->ij', qf, kf, e2)
                    akk = torch.einsum('ik,jk,ijk->ij', (bf * kf).to(dtype).float(), kf, e2)
                    Aqk_ref[i, :, h, :][r, sc * BC:(sc + 1) * BC] = torch.tril(aq)
                    blk = torch.zeros(BC, BC)
                    blk[:n, :n] = torch.tril(akk, diagonal=-1)
                    Akkd_ref[i, :, h, :][r] = torch.linalg.inv(torch.eye(BC) + blk)[:n]
    return Aqk_ref, Akkd_ref


# ===== launcher / PyTorch golden / 泛化性测试 =====
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_TOL = {"bf16": (3e-2, 3e-2), "fp16": (2e-2, 2e-2), "fp32": (1e-4, 1e-4), "fp32_dot": (1e-3, 1e-3)}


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
        pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, cu=None), id="bf16_partial_chunk"),
        pytest.param(dict(dtype="fp16", B=2, T=40, H=1, K=48, cu=None), id="fp16_tail_k48"),
        pytest.param(dict(dtype="bf16", B=1, T=75, H=3, K=64, cu=[0, 20, 75]), id="bf16_varlen"),
    ],
)
def test_chunk_gdn2_fwd_kernel_intra_sub_chunk(case):
    dt, B, T, H, K = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"]
    gen = torch.Generator().manual_seed(1040)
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

    _launch_sub_chunk(q, k, g, b, Aqk, Akkd, scale, cu)
    _sync()
    gAqk, gAkkd = _golden_sub_chunk(q.cpu(), k.cpu(), g.cpu(), b.cpu(), seqs, scale, dt)
    assert Aqk.dtype == dt and Akkd.dtype == torch.float32
    _compare(Aqk, gAqk, case["dtype"], "Aqk")
    _compare(Akkd, gAkkd, "fp32_dot", "Akkd")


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
    pytest.param(dict(dtype="bf16", B=1, T=100, H=2, K=64, cu=None), id="bf16_partial_chunk"),
    pytest.param(dict(dtype="fp16", B=2, T=40, H=1, K=48, cu=None), id="fp16_tail_k48"),
    pytest.param(dict(dtype="bf16", B=1, T=75, H=3, K=64, cu=[0, 20, 75]), id="bf16_varlen"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=1040、同 dtype/数值范围）直接建在目标设备上。"""
    dt, B, T, H, K = _DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"]
    torch.manual_seed(1040)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=device)
    k = _norm(torch.randn(B, T, H, K, device=device)).to(dt)
    q = (torch.randn(B, T, H, K, device=device) * 0.5).to(dt)
    b = torch.rand(B, T, H, K, device=device).to(dt)
    g = -torch.cumsum(torch.rand(B, T, H, K, device=device) * 0.05, dim=1).to(dt)
    scale = K ** -0.5
    Aqk = torch.full((B, T, H, 64), 7.5, dtype=dt, device=device)
    Akkd = torch.zeros(B, T, H, 16, dtype=torch.float32, device=device)
    return q, k, g, b, Aqk, Akkd, scale, cu


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_chunk_gdn2_fwd_kernel_intra_sub_chunk_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_sub_chunk。"""
    device_type = DEVICE
    device = torch.device(device_type)
    inputs = _make_perf_inputs(case, device)

    def fn_triton():
        _launch_sub_chunk(*inputs)

    fn_triton()  # 预热一次（触发编译/autotune 缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
