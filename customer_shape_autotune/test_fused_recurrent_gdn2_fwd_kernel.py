# SPDX-License-Identifier: Apache-2.0
"""fused_recurrent_gdn2_fwd_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/fused_recurrent.py#L62
Local source: upstream_repos/flash-linear-attention/fla/ops/gdn2/fused_recurrent.py#L49-L251 (commit c898686)
上游参考: test_npu/upstream/flash_linear_attention__test_gdn2.py
  （fla GDN2 上游测试移植；该文件中与该算子相关的用例只通过整条 GDN2 算子链的 wrapper
  端到端验证，无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel
  泛化测试 test_npu/044_test_fused_recurrent_gdn2_fwd_kernel.py：精度用例、参数化、断言、
  内嵌 kernel、launcher、golden 逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Fused recurrent GDN-2 forward. Per token t and (v-)head: q,k are optionally l2-normalized, q *= scale; gk = g, or -exp(A_log)*softplus(g + dt_bias), or lower_bound*sigmoid(exp(A_log)*g); state S (fp32) *= exp(gk) per K channel; v_new = w*v - S^T (b*k); S += k v_new^T; o = S^T q (v dtype). Optional initial state (per sequence or per slot through ssm_state_indices) and final state store (per sequence, or per token slot for continuous batching).
Generalization: bf16 grouped-value heads (H=1, HV=2) with V=40 > BV=32 and no initial state; fp32 varlen (cu_seqlens=[0, 30, 64]) with initial state, in-kernel l2norm and gate with dt_bias; bf16 T=1 decode with ssm_state_indices, A_log + lower_bound gate and STATE_V_FIRST=True (V-first state layout).
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: No autotune in upstream (plain @triton.jit), so the decorator block is sliced verbatim; exp/exp2 and softplus_triton are sliced from fla/ops/utils (softplus = softplus_triton alias). Kernel pointers assume contiguous [B,T,H,K]/[B,T,HV,V]/[B,T,HV,K] layouts, as upstream. Tolerances: o follows the input dtype (bf16 3e-2, fp32 1e-4); final state is fp32 with fp32 accumulation (1e-4).
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_fused_recurrent_gdn2_fwd_kernel_performance，
  参数化用例与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；输入按精度用例
  的构造方式（seed=1044、同 dtype/数值范围）直接建在目标设备上，fn_triton 只调用 _launch_fr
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
# ----- upstream_repos/flash-linear-attention/fla/ops/utils/op.py#L44-L47 -----
@triton.jit
def exp(x): return tl.exp(x.to(tl.float32))
@triton.jit
def exp2(x): return tl.math.exp2(x.to(tl.float32))


# ----- upstream_repos/flash-linear-attention/fla/ops/utils/softplus.py#L89-L97 -----
@triton.jit
def softplus_triton(x):
    # Adding exp(x) to 1 loses precision in the negative tail; use exp(x)
    # directly there, where log(1 + exp(x)) is close to exp(x).
    return tl.where(
        x < -8.0,
        tl.math.exp(x),
        tl.where(x < 20.0, tl.math.log(1.0 + tl.math.exp(x)), x),
    )


# ----- upstream_repos/flash-linear-attention/fla/ops/gdn2/fused_recurrent.py#L49-L251 -----
@triton.heuristics(
    {
        'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
        'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
        'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
        'IS_CONTINUOUS_BATCHING': lambda args: args['ssm_state_indices'] is not None,
        'IS_SPEC_DECODING': lambda args: args['num_accepted_tokens'] is not None,
        'HAS_A': lambda args: args['A_log'] is not None,
        'HAS_BIAS': lambda args: args['dt_bias'] is not None,
        'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    }
)
@triton.jit(do_not_specialize=['N', 'T'])
def fused_recurrent_gdn2_fwd_kernel(
    q,
    k,
    v,
    g,
    b,
    w,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    lower_bound,
    scale: tl.constexpr,
    N: tl.int64,
    T: tl.int64,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    num_stages: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    NK = tl.cdiv(K, BK)
    i_k = pid % NK
    pid_rest = pid // NK

    i_v = pid_rest % NV
    i_nh = pid_rest // NV
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    if T == 0 and IS_CONTINUOUS_BATCHING:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_b = b + (bos * HV + i_hv) * K + o_k
    p_w = w + (bos * HV + i_hv) * V + o_v
    p_g = g + (bos * HV + i_hv) * K + o_k
    p_o = o + (bos * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    if STATE_V_FIRST:
        mask_h = mask_v[:, None] & mask_k[None, :]
    else:
        mask_h = mask_k[:, None] & mask_v[None, :]

    if STATE_V_FIRST:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)
    else:
        b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            p_h0 = (
                h0
                + tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(tl.int64)
                * stride_init_state_token
            )
            if STATE_V_FIRST:
                p_h0 = p_h0 + i_hv * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_h0 = p_h0 + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
        else:
            if STATE_V_FIRST:
                p_h0 = h0 + (i_n * HV + i_hv) * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_h0 = h0 + (i_n * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in tl.range(0, T, num_stages=num_stages):
        b_q = tl.load(p_q, mask=mask_k, other=0, eviction_policy='evict_last').to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0, eviction_policy='evict_last').to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0, eviction_policy='evict_first').to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        b_g = tl.load(p_g, mask=mask_k, other=0, eviction_policy='evict_last').to(tl.float32)

        if USE_GATE_IN_KERNEL:
            b_A = tl.load(A_log + i_hv).to(tl.float32) if HAS_A else 1.0

            if HAS_BIAS:
                b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=mask_k, other=0).to(tl.float32)
                b_g = b_g + b_bias

            if USE_LOWER_BOUND:
                b_gk = lower_bound * tl.sigmoid((exp(b_A) if HAS_A else b_A) * b_g)
            else:
                b_gk = -exp(b_A) * softplus(b_g)
        else:
            b_gk = b_g

        # Per-channel decay on the running state.
        if STATE_V_FIRST:
            b_h *= exp(b_gk[None, :])
        else:
            b_h *= exp(b_gk[:, None])

        b_b = tl.load(p_b, mask=mask_k, other=0, eviction_policy='evict_last').to(tl.float32)
        b_bk = b_b * b_k

        # erase contribution along V: (b * k)^T S
        if STATE_V_FIRST:
            erase_d = tl.sum(b_h * b_bk[None, :], 1)
        else:
            erase_d = tl.sum(b_h * b_bk[:, None], 0)

        b_w = tl.load(p_w, mask=mask_v, other=0, eviction_policy='evict_first').to(tl.float32)
        b_v_new = b_w * b_v - erase_d

        if STATE_V_FIRST:
            b_h += b_v_new[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1)
        else:
            b_h += b_k[:, None] * b_v_new[None, :]
            b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v, eviction_policy='evict_first')

        if IS_CONTINUOUS_BATCHING and STORE_FINAL_STATE:
            if INPLACE_FINAL_STATE:
                p_ht = (
                    ht
                    + tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(tl.int64)
                    * stride_final_state_token
                )
            else:
                p_ht = ht + (bos + i_t) * stride_final_state_token
            if STATE_V_FIRST:
                p_ht = p_ht + i_hv * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_ht = p_ht + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_g += HV * K
        p_b += HV * K
        p_w += HV * V

    if not IS_CONTINUOUS_BATCHING:
        if STORE_FINAL_STATE:
            if STATE_V_FIRST:
                p_ht = ht + (i_n * HV + i_hv) * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_ht = ht + (i_n * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)



# ===== launcher / PyTorch golden / 泛化性测试 =====
softplus = softplus_triton


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    else:
        torch.npu.synchronize()


def _launch_fr(q, k, v, g, b, w, A_log, dt_bias, h0, ht, scale, lower_bound, cu_seqlens, ssm_idx, v_first, l2norm, gate):
    # mirrors fused_recurrent_gdn2_fwd: BK=next_pow2(K), BV=min(32, next_pow2(V)), num_warps=4, num_stages=2
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    BK, BV = triton.next_power_of_2(K), min(32, triton.next_power_of_2(V))
    grid = (triton.cdiv(V, BV), N * HV)
    o = torch.empty_like(v)
    fused_recurrent_gdn2_fwd_kernel[grid](
        q=q, k=k, v=v, g=g, b=b, w=w, o=o, h0=h0, ht=ht, cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_idx, num_accepted_tokens=None, lower_bound=lower_bound, scale=scale,
        N=N, T=T, H=H, HV=HV, K=K, V=V, BK=BK, BV=BV,
        stride_init_state_token=h0.stride(0) if h0 is not None else 0,
        stride_final_state_token=ht.stride(0) if ht is not None else 0,
        stride_indices_seq=ssm_idx.stride(0) if ssm_idx is not None else 0,
        stride_indices_tok=0,
        INPLACE_FINAL_STATE=False, USE_QK_L2NORM_IN_KERNEL=l2norm, USE_GATE_IN_KERNEL=gate,
        STATE_V_FIRST=v_first, num_warps=4, num_stages=2,
    )
    return o


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _softplus_ref(x):
    # same branches as the sliced softplus_triton
    return torch.where(x < -8.0, torch.exp(x), torch.where(x < 20.0, torch.log(1.0 + torch.exp(x)), x))


def _golden_fr(q, k, v, g, b, w, A_log, dt_bias, h0, scale, lower_bound, l2norm, gate, seqs, v_first):
    # state S kept as [K, V]; per token: S *= exp(gk)[:, None]; v_new = w*v - S^T (b*k); S += k v_new^T; o = S^T q
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    o = torch.zeros(B, T, HV, V)
    ht = torch.zeros(len(seqs), HV, V, K) if v_first else torch.zeros(len(seqs), HV, K, V)
    for idx, (i, s, e) in enumerate(seqs):
        for hv in range(HV):
            h = hv // (HV // H)
            if h0 is None:
                S = torch.zeros(K, V)
            else:
                S = h0[idx, hv].float().t() if v_first else h0[idx, hv].float()
            for t in range(s, e):
                qt, kt = q[i, t, h].float(), k[i, t, h].float()
                if l2norm:
                    qt = qt / torch.sqrt((qt * qt).sum() + 1e-6)
                    kt = kt / torch.sqrt((kt * kt).sum() + 1e-6)
                qt = qt * scale
                gt = g[i, t, hv].float()
                if gate:
                    A = A_log[hv].float() if A_log is not None else 1.0
                    if dt_bias is not None:
                        gt = gt + dt_bias[hv * K:(hv + 1) * K].float()
                    if lower_bound is None:
                        gk = -torch.exp(A) * _softplus_ref(gt)
                    else:
                        gk = lower_bound * torch.sigmoid((torch.exp(A) if A_log is not None else A) * gt)
                else:
                    gk = gt
                S = S * torch.exp(gk)[:, None]
                bk = b[i, t, hv].float() * kt
                v_new = w[i, t, hv].float() * v[i, t, hv].float() - S.t() @ bk
                S = S + torch.outer(kt, v_new)
                o[i, t, hv] = S.t() @ qt
            ht[idx, hv] = S.t() if v_first else S
    return o, ht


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
        pytest.param(dict(dtype="bf16", B=2, T=37, H=1, HV=2, K=32, V=40, cu=None, h0=False, l2=False,
                          gate=False, bias=False, lower=None, ssm=None, vf=False), id="bf16_gva_v40"),
        pytest.param(dict(dtype="fp32", B=1, T=64, H=2, HV=2, K=64, V=32, cu=[0, 30, 64], h0=True, l2=True,
                          gate=True, bias=True, lower=None, ssm=None, vf=False), id="fp32_varlen_gate_l2norm"),
        pytest.param(dict(dtype="bf16", B=3, T=1, H=1, HV=1, K=32, V=32, cu=None, h0=True, l2=False,
                          gate=True, bias=False, lower=0.01, ssm=[2, 0, 1], vf=True), id="bf16_decode_lower_bound_vfirst"),
    ],
)
def test_fused_recurrent_gdn2_fwd_kernel(case):
    dt, B, T, H, HV, K, V = (_DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["HV"], case["K"], case["V"])
    gen = torch.Generator().manual_seed(1044)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=DEVICE)
    N = B if cu is None else len(cu) - 1

    def rnd(*shape, scale=0.5):
        return (torch.randn(*shape, generator=gen) * scale).to(DEVICE, dt)

    q, k = rnd(B, T, H, K), rnd(B, T, H, K)
    v, w = rnd(B, T, HV, V), rnd(B, T, HV, V)
    g = rnd(B, T, HV, K)
    b = torch.rand(B, T, HV, K, generator=gen).to(DEVICE, dt)
    h0 = rnd(N, HV, V, K, 0.3) if (case["h0"] and case["vf"]) else (rnd(N, HV, K, V, 0.3) if case["h0"] else None)
    ssm = None if case["ssm"] is None else torch.tensor(case["ssm"], dtype=torch.int32, device=DEVICE)
    ht = torch.empty(len(case["ssm"]) if ssm is not None else N, HV, V if case["vf"] else K, K if case["vf"] else V,
                     dtype=torch.float32, device=DEVICE)
    A_log = rnd(HV) if case["lower"] is not None else None
    dt_bias = rnd(HV * K, 0.2) if case["bias"] else None
    o = _launch_fr(q, k, v, g, b, w, A_log, dt_bias, h0, ht, K ** -0.5, case["lower"], cu, ssm,
                    case["vf"], case["l2"], case["gate"])
    _sync()
    if cu is None:
        seqs = [(i, 0, T) for i in range(B)]
    else:
        seqs = [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    go, ght = _golden_fr(q.cpu(), k.cpu(), v.cpu(), g.cpu(), b.cpu(), w.cpu(),
                        None if A_log is None else A_log.cpu(), None if dt_bias is None else dt_bias.cpu(),
                        None if h0 is None else h0.cpu(), K ** -0.5, case["lower"], case["l2"], case["gate"],
                        seqs, case["vf"])
    assert o.dtype == dt and ht.dtype == torch.float32
    _compare(o, go, case["dtype"], "o")
    _compare(ht, ght, "fp32", "ht")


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
    pytest.param(dict(dtype="bf16", B=2, T=37, H=1, HV=2, K=32, V=40, cu=None, h0=False, l2=False,
                      gate=False, bias=False, lower=None, ssm=None, vf=False), id="bf16_gva_v40"),
    pytest.param(dict(dtype="fp32", B=1, T=64, H=2, HV=2, K=64, V=32, cu=[0, 30, 64], h0=True, l2=True,
                      gate=True, bias=True, lower=None, ssm=None, vf=False), id="fp32_varlen_gate_l2norm"),
    pytest.param(dict(dtype="bf16", B=3, T=1, H=1, HV=1, K=32, V=32, cu=None, h0=True, l2=False,
                      gate=True, bias=False, lower=0.01, ssm=[2, 0, 1], vf=True), id="bf16_decode_lower_bound_vfirst"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（seed=1044、同 dtype/数值范围）直接建在目标设备上。"""
    dt, B, T, H, HV, K, V = (_DTYPES[case["dtype"]], case["B"], case["T"], case["H"], case["HV"], case["K"], case["V"])
    torch.manual_seed(1044)
    cu = None if case["cu"] is None else torch.tensor(case["cu"], dtype=torch.int64, device=device)
    N = B if cu is None else len(cu) - 1

    def rnd(*shape, scale=0.5):
        return (torch.randn(*shape, device=device) * scale).to(dt)

    q, k = rnd(B, T, H, K), rnd(B, T, H, K)
    v, w = rnd(B, T, HV, V), rnd(B, T, HV, V)
    g = rnd(B, T, HV, K)
    b = torch.rand(B, T, HV, K, device=device).to(dt)
    h0 = rnd(N, HV, V, K, 0.3) if (case["h0"] and case["vf"]) else (rnd(N, HV, K, V, 0.3) if case["h0"] else None)
    ssm = None if case["ssm"] is None else torch.tensor(case["ssm"], dtype=torch.int32, device=device)
    ht = torch.empty(len(case["ssm"]) if ssm is not None else N, HV, V if case["vf"] else K, K if case["vf"] else V,
                     dtype=torch.float32, device=device)
    A_log = rnd(HV) if case["lower"] is not None else None
    dt_bias = rnd(HV * K, 0.2) if case["bias"] else None
    return q, k, v, g, b, w, A_log, dt_bias, h0, ht, cu, ssm


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_fused_recurrent_gdn2_fwd_kernel_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_fr。"""
    device = torch.device(DEVICE)
    device_type = device.type
    q, k, v, g, b, w, A_log, dt_bias, h0, ht, cu, ssm = _make_perf_inputs(case, device)
    K = case["K"]

    def fn_triton():
        _launch_fr(q, k, v, g, b, w, A_log, dt_bias, h0, ht, K ** -0.5, case["lower"], cu, ssm,
                   case["vf"], case["l2"], case["gate"])

    fn_triton()  # 预热一次（触发编译缓存/首轮分配）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)
