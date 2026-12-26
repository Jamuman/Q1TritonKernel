# SPDX-License-Identifier: Apache-2.0
"""chunk_gdn2_fwd_kernel_wy 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk_fwd_wy.py#L52
Local source: upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_wy.py#L52 (commit c898686)
上游参考: test_npu/upstream/flash_linear_attention__test_gdn2.py
  （fla GDN2 上游测试移植；该文件中与该算子相关的用例只通过整条 chunk_gdn2/chunk 算子链的
  wrapper 端到端验证，无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel
  泛化测试 test_npu/038_test_chunk_gdn2_fwd_kernel_wy.py：精度用例、参数化、断言、内嵌
  kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: GDN-2 WY recompute. Given the solved chunk inverse A (unit lower-triangular [BT, BT] rows stored as [B, T, H, BT]), w = A @ (b * exp2(gk) * k) [B, T, H, K], u = A @ (w_gate * v) [B, T, H, V]; optional qg = q * exp2(gk) and kg = k * exp2(gn - gk) with gn the last valid row of the chunk. Inputs are dense [B, T, H, K/V] or varlen (cu_seqlens + flat chunk_indices).
Generalization: bf16 tail chunk (T=40, BT=32) with qg/kg on; fp32 full chunk (BT=64) without qg/kg; fp16 varlen (cu_seqlens=[0, 20, 71]) with K=96 > BK=64 (two K tiles). BK=BV=64 as in the upstream launcher.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: fla_cache_autotune is replaced by triton.autotune with one config (num_warps=4, num_stages=2, same key): upstream decorator has 9 configs. exp2 helper is sliced from fla/ops/utils/op.py. Tolerances: bf16 3e-2, fp16 2e-2, fp32 1e-4; the b*k*exp2(gk) product is rounded to the input dtype before tl.dot in the kernel and the golden mirrors that.
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_chunk_gdn2_fwd_kernel_wy_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（seed=1038、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用 _launch_wy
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


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_wy.py#L37-L41 -----
@triton.heuristics({
    'STORE_QG': lambda args: args['qg'] is not None,
    'STORE_KG': lambda args: args['kg'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/chunk_fwd_wy.py#L51-L144 -----
@triton.autotune(configs=[triton.Config({}, num_warps=4, num_stages=2)], key=['H', 'K', 'V', 'BT', 'BK', 'BV', 'IS_VARLEN'])
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_fwd_kernel_wy(
    q,
    k,
    qg,
    kg,
    v,
    b,           # channel-wise erase gate, [B, T, H, K]
    w_gate,      # channel-wise write gate, [B, T, H, V]
    w,           # output: A @ (b * exp(gk) * k), [B, T, H, K]
    u,           # output: A @ (w_gate * v), [B, T, H, V]
    A,
    gk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_u = u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_wg = w_gate + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_wg = tl.load(p_wg, mask=m_v, other=0.0)
        b_vb = (b_v * b_wg).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_kk = m_t[:, None] & (o_k[None, :] < K)
        p_w = w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_k = k + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_b = b + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_kk, other=0.0)
        b_b = tl.load(p_b, mask=m_kk, other=0.0)
        b_kb = b_k * b_b

        p_gk = gk + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_gk = tl.load(p_gk, mask=m_kk, other=0.0).to(tl.float32)
        b_kb *= exp2(b_gk)

        if STORE_QG:
            p_q = q + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            p_qg = qg + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            b_q = tl.load(p_q, mask=m_kk, other=0.0)
            b_qg = b_q * exp2(b_gk)
            tl.store(p_qg, b_qg.to(p_qg.dtype.element_ty), mask=m_kk)

        if STORE_KG:
            last_idx = min(i_t * BT + BT, T) - 1
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_gn = tl.load(
                gk + ((bos + last_idx) * H + i_h) * K + o_k,
                mask=m_k,
                other=0.,
            ).to(tl.float32)
            b_kg = b_k * tl.where(
                (i_t * BT + tl.arange(0, BT) < T)[:, None],
                exp2(b_gn[None, :] - b_gk),
                0,
            )
            p_kg = kg + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            tl.store(p_kg, b_kg.to(p_kg.dtype.element_ty), mask=m_kk)

        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_kk)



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


def _launch_wy(q, k, v, b, w_gate, A, gk, cu_seqlens, with_qg, with_kg):
    B, T, H, K = k.shape
    V, BT = v.shape[-1], A.shape[-1]
    NT = triton.cdiv(T, BT)
    chunk_indices = None
    if cu_seqlens is not None:
        chunk_indices = _chunk_indices(cu_seqlens, BT, k.device)
        NT = len(chunk_indices)
    qg = torch.empty_like(q) if with_qg else None
    kg = torch.empty_like(k) if with_kg else None
    w, u = torch.empty_like(k), torch.empty_like(v)
    chunk_gdn2_fwd_kernel_wy[(NT, B * H)](
        q=q, k=k, qg=qg, kg=kg, v=v, b=b, w_gate=w_gate, w=w, u=u, A=A, gk=gk,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T, H=H, K=K, V=V,
        BT=BT, BK=64, BV=64,
    )
    return w, u, qg, kg


def _golden_wy(q, k, v, b, w_gate, A, gk, seqs, BT, dtype, with_qg, with_kg):
    # seqs: list of (batch_idx, start, end); all math in fp32 on the dtype-valued inputs
    H = k.shape[2]
    w = torch.zeros_like(k, dtype=torch.float32)
    u = torch.zeros_like(v, dtype=torch.float32)
    qg = torch.zeros_like(q, dtype=torch.float32) if with_qg else None
    kg = torch.zeros_like(k, dtype=torch.float32) if with_kg else None
    e2 = torch.exp2(gk.float())
    for i_b, s, e in seqs:
        for c in range((e - s + BT - 1) // BT):
            r = torch.arange(s + c * BT, min(e, s + (c + 1) * BT))
            n = len(r)
            for h in range(H):
                a = A[i_b, r, h, :n].float()
                vv = v[i_b, r, :, h].float() * w_gate[i_b, r, :, h].float()
                u[i_b, r, :, h] = torch.einsum('ij,jv->iv', a, vv)
                kb = b[i_b, r, :, h].float() * k[i_b, r, :, h].float() * e2[i_b, r, :, h]
                w[i_b, r, :, h] = torch.einsum('ij,jk->ik', a, kb.to(dtype).float())
            if with_qg:
                qg[i_b, r] = q[i_b, r].float() * e2[i_b, r]
            if with_kg:
                gn = gk[i_b, r[-1]].float()
                kg[i_b, r] = k[i_b, r].float() * torch.exp2(gn[None] - gk[i_b, r].float())
    return w, u, qg, kg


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


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(dtype="bf16", B=2, T=40, H=2, K=40, V=48, BT=32, qg=True, kg=True, cu=None),
                     id="bf16_tail_bt32_qg_kg"),
        pytest.param(dict(dtype="fp32", B=1, T=64, H=1, K=64, V=64, BT=64, qg=False, kg=False, cu=None),
                     id="fp32_full_bt64_no_aux"),
        pytest.param(dict(dtype="fp16", B=1, T=71, H=3, K=96, V=32, BT=32, qg=True, kg=True, cu=[0, 20, 71]),
                     id="fp16_varlen_k96"),
    ],
)
def test_chunk_gdn2_fwd_kernel_wy(case):
    dt, B, T, H, K, V, BT = (_DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"], case["V"], case["BT"])
    gen = torch.Generator().manual_seed(1038)

    def rnd(*shape, scale=0.5):
        return (torch.randn(*shape, generator=gen) * scale).to(DEVICE, dt)

    q, k = rnd(B, T, H, K), rnd(B, T, H, K)
    v = rnd(B, T, H, V)
    b = torch.rand(B, T, H, K, generator=gen).to(DEVICE, dt)
    w_gate = torch.rand(B, T, H, V, generator=gen).to(DEVICE, dt)
    gk = (-torch.rand(B, T, H, K, generator=gen)).to(DEVICE, dt)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=DEVICE)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    # A holds the solved chunk inverse: one unit lower-triangular [BT, BT] matrix per chunk
    xinv = torch.eye(BT) + torch.tril(torch.randn(BT, BT, generator=gen) * 0.2, diagonal=-1)
    A = torch.zeros(B, T, H, BT)
    for i, s, e in seqs:
        for c in range((e - s + BT - 1) // BT):
            r = torch.arange(s + c * BT, min(e, s + (c + 1) * BT))
            A[i, r] = xinv[:len(r), None, :].expand(len(r), H, BT)
    A = A.contiguous().to(DEVICE, dt)

    w, u, qg, kg = _launch_wy(q, k, v, b, w_gate, A, gk, cu, case["qg"], case["kg"])
    _sync()
    cpu = lambda t: t.cpu()
    gw, gu, gqg, gkg = _golden_wy(cpu(q), cpu(k), cpu(v), cpu(b), cpu(w_gate), cpu(A), cpu(gk),
                                 seqs, BT, dt, case["qg"], case["kg"])
    assert w.dtype == dt and u.dtype == dt
    _compare(w, gw, case["dtype"], "w")
    _compare(u, gu, case["dtype"], "u")
    if case["qg"]:
        assert qg.dtype == dt
        _compare(qg, gqg, case["dtype"], "qg")
    if case["kg"]:
        assert kg.dtype == dt
        _compare(kg, gkg, case["dtype"], "kg")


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
    pytest.param(dict(dtype="bf16", B=2, T=40, H=2, K=40, V=48, BT=32, qg=True, kg=True, cu=None),
                 id="bf16_tail_bt32_qg_kg"),
    pytest.param(dict(dtype="fp32", B=1, T=64, H=1, K=64, V=64, BT=64, qg=False, kg=False, cu=None),
                 id="fp32_full_bt64_no_aux"),
    pytest.param(dict(dtype="fp16", B=1, T=71, H=3, K=96, V=32, BT=32, qg=True, kg=True, cu=[0, 20, 71]),
                 id="fp16_varlen_k96"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=1038、同 dtype/数值范围）直接建在目标设备上。"""
    dt, B, T, H, K, V, BT = (_DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["K"], case["V"], case["BT"])
    torch.manual_seed(1038)

    def rnd(*shape, scale=0.5):
        return (torch.randn(*shape, device=device) * scale).to(dt)

    q, k = rnd(B, T, H, K), rnd(B, T, H, K)
    v = rnd(B, T, H, V)
    b = torch.rand(B, T, H, K, device=device).to(dt)
    w_gate = torch.rand(B, T, H, V, device=device).to(dt)
    gk = (-torch.rand(B, T, H, K, device=device)).to(dt)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=device)
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    # A holds the solved chunk inverse: one unit lower-triangular [BT, BT] matrix per chunk
    xinv = torch.eye(BT, device=device) + torch.tril(torch.randn(BT, BT, device=device) * 0.2, diagonal=-1)
    A = torch.zeros(B, T, H, BT, device=device)
    for i, s, e in seqs:
        for c in range((e - s + BT - 1) // BT):
            r = torch.arange(s + c * BT, min(e, s + (c + 1) * BT), device=device)
            A[i, r] = xinv[:len(r), None, :].expand(len(r), H, BT)
    A = A.contiguous().to(dt)
    return q, k, v, b, w_gate, A, gk, cu


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_chunk_gdn2_fwd_kernel_wy_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_wy。"""
    device = torch.device(DEVICE)
    device_type = device.type
    inputs = _make_perf_inputs(case, device)

    def fn_triton():
        _launch_wy(*inputs, case["qg"], case["kg"])

    fn_triton()  # 预热一次（触发编译/autotune 缓存）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
