# SPDX-License-Identifier: Apache-2.0
"""_score_centering_kernel 的泛化性精度测试。

Source: https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_linear_score_centering.py#L93
Local source: upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_linear_score_centering.py#L93 (commit b8acbbe)
Semantics: Per row of logits X (BT, V): z = X * inv_temperature; online logsumexp gives lse and entropy = lse - E_p[z]. ids = [sampled token, n_head distinct sampler top-k ids]. Token IS weight w = exp(_log_mass(clamp(logp_token - logq_token))) and loss = -advantage * score, where score = w * logp_token and, with SCORE_CENTER, minus sum over head of (mass - alpha * p_head) * logp_head plus alpha * entropy (tail modeled as rho * p). Also emits entropy, KL(q || p) over the head plus modeled tail, and masked = (w == 0). With HAS_GRADIENTS the row of X is overwritten in place by grad_scale * d loss / d logits.
Generalization: 4 variants: no correction / TIS clamp / MIS drop / PPO; SCORE_CENTER on and off; fp32 and bf16 logits; V = 2, 130, 300 and 2050 (tail and multi-block online LSE); n_head = 1, 2, 3, 5; temperature 0.7-1.3; contiguous and column-strided X; gradient path on and off; sampled token inside and outside the head.
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: Kernel, helper _log_mass and the DUAL_CLIP constants are sliced verbatim. The launcher reproduces the launch in fused_linear_score_centering_forward (grid = rows, BLOCK_SIZE / BLOCK_HEAD / num_warps, correction flags) but skips the lm_head matmul and takes materialized logits; is_hip() is replaced by torch.version.hip check. No autotune. fp32 outputs use rtol=atol=1e-4; masked is exact; the bf16 in-place gradient is compared with rtol=2e-2, atol=1e-5 because it is rounded to bf16 on store. Head ids are distinct per the upstream contract.
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
import math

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
# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_linear_score_centering.py#L27-L28 -----
DUAL_CLIP = 3.0
_LOG_DUAL_CLIP: tl.constexpr = tl.constexpr(math.log(DUAL_CLIP))


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_linear_score_centering.py#L52-L89 -----
@triton.jit
def _log_mass(
    log_p,
    log_q,
    positive,
    LOG_LOW: tl.constexpr,
    LOG_HIGH: tl.constexpr,
    HAS_CORRECTION: tl.constexpr,
    HAS_LOW: tl.constexpr,
    HAS_HIGH: tl.constexpr,
    CLAMP: tl.constexpr,
    PPO: tl.constexpr,
):
    """
    log(q * w(p / q)), the effective sampling mass of a token. The same function gives the IS weight w(r) at
    (p, q) = (r, 1) and the top-k tail factor rho * w(1 / rho) at (p, q) = (1, rho).
    """
    if HAS_CORRECTION:
        if HAS_LOW:
            lo = log_q + LOG_LOW
        else:
            lo = log_q - float("inf")
        if HAS_HIGH:
            hi = log_q + LOG_HIGH
        else:
            hi = log_q + float("inf")
        if PPO:
            in_band = tl.where(positive, log_p <= hi, (log_p >= lo) & (log_p <= log_q + _LOG_DUAL_CLIP))
        else:
            in_band = (log_p >= lo) & (log_p <= hi)
        if CLAMP:
            outside = tl.minimum(tl.maximum(log_p, lo), hi)
        else:
            outside = log_p - float("inf")
        log_m = tl.where(in_band, log_p, outside)
    else:
        log_m = log_q + tl.zeros_like(log_p)
    return log_m


# ----- upstream_repos/Liger-Kernel/src/liger_kernel/ops/fused_linear_score_centering.py#L92-L216 -----
@triton.jit
def _score_centering_kernel(
    X_ptr,
    X_stride,
    ids_ptr,
    ids_stride,
    sampler_token_logps_ptr,
    sampler_topk_logps_ptr,
    sampler_topk_logps_stride,
    advantages_ptr,
    loss_ptr,
    entropy_ptr,
    kl_head_ptr,
    masked_ptr,
    n_cols,
    n_head,
    inv_temperature,
    grad_scale,
    eps,
    LOG_LOW: tl.constexpr,
    LOG_HIGH: tl.constexpr,
    HAS_CORRECTION: tl.constexpr,
    HAS_LOW: tl.constexpr,
    HAS_HIGH: tl.constexpr,
    CLAMP: tl.constexpr,
    PPO: tl.constexpr,
    SCORE_CENTER: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
):
    """
    Computes the loss and metrics of one row of logits and, if HAS_GRADIENTS, overwrites the row with
    grad_scale * d loss / d logits. ids holds the sampled token in column 0 and the sampler's top-k head after it.
    """
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * X_stride
    ids_ptr += row * ids_stride
    sampler_topk_logps_ptr += row * sampler_topk_logps_stride

    # online logsumexp, plus sum(exp(z - m) * z) for the entropy
    m = float("-inf")
    d = 0.0
    s = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        valid = offsets < n_cols
        z = tl.load(X_ptr + offsets, mask=valid, other=float("-inf")).to(tl.float32) * inv_temperature
        m_new = tl.maximum(m, tl.max(z))
        rescale = tl.exp(m - m_new)
        e = tl.exp(z - m_new)
        d = d * rescale + tl.sum(e)
        s = s * rescale + tl.sum(tl.where(valid, e * z, 0.0))
        m = m_new
    lse = m + tl.log(d)
    entropy = lse - s / d

    token = tl.load(ids_ptr)
    logp_token = tl.load(X_ptr + token).to(tl.float32) * inv_temperature - lse
    head_offsets = tl.arange(0, BLOCK_HEAD)
    head_valid = head_offsets < n_head
    head_ids = tl.load(ids_ptr + 1 + head_offsets, mask=head_valid, other=0)
    logp_head = tl.load(X_ptr + head_ids, mask=head_valid, other=0.0).to(tl.float32) * inv_temperature - lse
    logq_head = tl.load(sampler_topk_logps_ptr + head_offsets, mask=head_valid, other=0.0).to(tl.float32)
    logq_token = tl.load(sampler_token_logps_ptr + row).to(tl.float32)
    advantage = tl.load(advantages_ptr + row).to(tl.float32)
    positive = advantage >= 0

    zero = tl.zeros_like(lse)
    log_ratio = tl.minimum(tl.maximum(logp_token - logq_token, -20.0), 20.0)
    token_weight = tl.exp(
        _log_mass(log_ratio, zero, positive, LOG_LOW, LOG_HIGH, HAS_CORRECTION, HAS_LOW, HAS_HIGH, CLAMP, PPO)
    )

    p_head = tl.where(head_valid, tl.exp(logp_head), 0.0)
    q_head = tl.where(head_valid, tl.exp(logq_head), 0.0)
    q_tail = 1.0 - tl.sum(q_head)
    rho = tl.maximum(q_tail, 0.0) / tl.maximum(1.0 - tl.sum(p_head), eps)
    kl_head = tl.sum(tl.where(head_valid, q_head * (logq_head - logp_head), 0.0)) + q_tail * tl.log(
        tl.maximum(rho, 1e-9)
    )

    score = token_weight * logp_token
    if SCORE_CENTER:
        alpha = tl.exp(
            _log_mass(zero, tl.log(rho), positive, LOG_LOW, LOG_HIGH, HAS_CORRECTION, HAS_LOW, HAS_HIGH, CLAMP, PPO)
        )
        mass = tl.exp(
            _log_mass(logp_head, logq_head, positive, LOG_LOW, LOG_HIGH, HAS_CORRECTION, HAS_LOW, HAS_HIGH, CLAMP, PPO)
        )
        residual = tl.where(head_valid, mass - alpha * p_head, 0.0)
        # The sampler's tail is modeled as rho * p, so its centering term alpha * E_p[log p] = -alpha * entropy has
        # zero gradient: it only makes the loss value fully centered.
        score = score - tl.sum(residual * logp_head) + alpha * entropy
    else:
        residual = tl.zeros((BLOCK_HEAD,), dtype=tl.float32)

    tl.store(loss_ptr + row, -advantage * score)
    tl.store(entropy_ptr + row, entropy)
    tl.store(kl_head_ptr + row, kl_head)
    tl.store(masked_ptr + row, (token_weight == 0).to(tl.float32))

    if HAS_GRADIENTS:
        # With g_j = d loss / d logp_j for the k + 1 gathered ids, d loss / d logits = scatter(g) - sum(g) * softmax.
        g_token = -advantage * token_weight * grad_scale
        g_head = advantage * residual * grad_scale
        g_sum = g_token + tl.sum(g_head)
        # Head ids are distinct but the sampled token can be one of them, so fold it into that head slot to avoid
        # two stores to the same address.
        token_in_head = head_valid & (head_ids == token)
        g_head += tl.where(token_in_head, g_token, 0.0)
        g_token = tl.where(tl.sum(token_in_head.to(tl.int32)) > 0, 0.0, g_token)

        for start in range(0, n_cols, BLOCK_SIZE):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            valid = offsets < n_cols
            z = tl.load(X_ptr + offsets, mask=valid, other=float("-inf")).to(tl.float32) * inv_temperature
            grad = -g_sum * tl.exp(z - lse) * inv_temperature
            tl.store(X_ptr + offsets, grad.to(X_ptr.dtype.element_ty), mask=valid)
        # The sparse stores below overwrite slots written by other threads in the dense loop above.
        tl.debug_barrier()
        head_grad = (g_head - g_sum * p_head) * inv_temperature
        tl.store(X_ptr + head_ids, head_grad.to(X_ptr.dtype.element_ty), mask=head_valid)
        token_grad = (g_token - g_sum * tl.exp(logp_token)) * inv_temperature
        tl.store(X_ptr + token, token_grad.to(X_ptr.dtype.element_ty), mask=g_token != 0)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬 fused_linear_score_centering_forward 的启动逻辑）=====
_MAX_FUSED_SIZE = 2048 if DEVICE == "npu" else 16384


def _sync():
    if DEVICE == "npu":
        torch_npu.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _correction_flags(spec):
    """Mirror upstream correction_flags built from ISCorrection(low, high, outside, sign)."""
    if spec is None:
        return dict(LOG_LOW=0.0, LOG_HIGH=0.0, HAS_CORRECTION=False, HAS_LOW=False,
                    HAS_HIGH=False, CLAMP=False, PPO=False)
    low, high = spec["low"], spec["high"]
    return dict(
        LOG_LOW=math.log(low) if low > 0 else 0.0,
        LOG_HIGH=math.log(high) if high < math.inf else 0.0,
        HAS_CORRECTION=True,
        HAS_LOW=low > 0,
        HAS_HIGH=high < math.inf,
        CLAMP=spec["outside"] == "clamp",
        PPO=spec["sign"] == "ppo",
    )


def _run_score_centering(logits, ids, token_logps, topk_logps, advantages, score_center,
                          correction, temperature, grad_scale, eps, has_gradients):
    """Launch _score_centering_kernel on materialized logits (BT, V), one program per row.

    Upstream feeds logits_chunk = input_chunk @ weight.t() (+ bias) and overwrites it with
    d loss / d logits when gradients are requested; the lm_head matmul is outside this test.
    """
    BT, V = logits.shape
    n_head = ids.shape[1] - 1
    outs = [torch.empty(BT, dtype=torch.float32, device=logits.device) for _ in range(4)]
    _score_centering_kernel[(BT,)](
        logits,
        logits.stride(0),
        ids,
        ids.stride(0),
        token_logps,
        topk_logps,
        topk_logps.stride(0),
        advantages,
        outs[0],
        outs[1],
        outs[2],
        outs[3],
        V,
        n_head,
        1.0 / temperature,
        grad_scale,
        eps,
        SCORE_CENTER=score_center,
        HAS_GRADIENTS=has_gradients,
        BLOCK_SIZE=min(_MAX_FUSED_SIZE, triton.next_power_of_2(V)),
        BLOCK_HEAD=triton.next_power_of_2(max(n_head, 1)),
        num_warps=16 if torch.version.hip is not None else 32,
        **_correction_flags(correction),
    )
    return tuple(outs)


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference =====
def _log_mass_ref(log_p, log_q, positive, fl):
    """Pure-torch copy of _log_mass semantics (w = exp(log_m))."""
    if not fl["HAS_CORRECTION"]:
        return log_q + torch.zeros_like(log_p)
    lo = log_q + fl["LOG_LOW"] if fl["HAS_LOW"] else log_q - float("inf")
    hi = log_q + fl["LOG_HIGH"] if fl["HAS_HIGH"] else log_q + float("inf")
    if fl["PPO"]:
        if positive:
            in_band = log_p <= hi
        else:
            in_band = (log_p >= lo) & (log_p <= log_q + math.log(3.0))
    else:
        in_band = (log_p >= lo) & (log_p <= hi)
    if fl["CLAMP"]:
        outside = torch.minimum(torch.maximum(log_p, lo), hi)
    else:
        outside = log_p - float("inf")
    return torch.where(in_band, log_p, outside)


def _golden(logits, ids, token_logps, topk_logps, advantages, fl, score_center, temperature,
            grad_scale, eps):
    """Row-wise fp32 reference: loss, entropy, kl_head, masked and the logits gradient."""
    BT, V = logits.shape
    x = logits.float()
    inv_t = 1.0 / temperature
    loss = torch.empty(BT)
    entropy = torch.empty(BT)
    kl_head = torch.empty(BT)
    masked = torch.empty(BT)
    grad = torch.zeros_like(x)
    zero = torch.zeros((), dtype=torch.float32)
    for r in range(BT):
        z = x[r] * inv_t
        lse = torch.logsumexp(z, dim=0)
        p = torch.exp(z - lse)
        ent = lse - torch.sum(p * z)
        head_ids = ids[r, 1:]
        token = int(ids[r, 0])
        logp_token = x[r, token] * inv_t - lse
        logp_head = x[r, head_ids] * inv_t - lse
        logq_head = topk_logps[r]
        adv = advantages[r]
        positive = bool(adv >= 0)
        log_ratio = torch.clamp(logp_token - token_logps[r], -20.0, 20.0)
        token_weight = torch.exp(_log_mass_ref(log_ratio, zero, positive, fl))
        p_head = torch.exp(logp_head)
        q_head = torch.exp(logq_head)
        q_tail = 1.0 - torch.sum(q_head)
        rho = torch.clamp(q_tail, min=0.0) / torch.clamp(1.0 - torch.sum(p_head), min=eps)
        kl_head[r] = torch.sum(q_head * (logq_head - logp_head)) + q_tail * torch.log(
            torch.clamp(rho, min=1e-9)
        )
        score = token_weight * logp_token
        if score_center:
            alpha = torch.exp(_log_mass_ref(zero, torch.log(rho), positive, fl))
            mass = torch.exp(_log_mass_ref(logp_head, logq_head, positive, fl))
            residual = mass - alpha * p_head
            score = score - torch.sum(residual * logp_head) + alpha * ent
        else:
            residual = torch.zeros(ids.shape[1] - 1)
        loss[r] = -adv * score
        entropy[r] = ent
        masked[r] = float(token_weight == 0)
        g_token = -adv * token_weight * grad_scale
        g_head = adv * residual * grad_scale
        g_sum = g_token + torch.sum(g_head)
        in_head = head_ids == token
        g_head = g_head + torch.where(in_head, g_token, zero)
        if bool(in_head.any()):
            g_token = zero
        grad[r] = -g_sum * p * inv_t
        grad[r, head_ids] = (g_head - g_sum * p_head) * inv_t
        if float(g_token) != 0.0:
            grad[r, token] = (g_token - g_sum * torch.exp(logp_token)) * inv_t
    return loss, entropy, kl_head, masked, grad


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== 泛化性测试 =====
_CORRECTIONS = {
    "tis": dict(low=0.0, high=2.0, outside="clamp", sign="both"),
    "mis": dict(low=0.5, high=5.0, outside="drop", sign="both"),
    "ppo": dict(low=0.8, high=1.2, outside="drop", sign="ppo"),
}


def _build_ids(bt, v, n_head, in_head):
    """Row = [sampled token, n_head distinct sampler top-k ids]; token optionally inside the head."""
    rows = []
    for r in range(bt):
        head = torch.randperm(v)[:n_head]
        if in_head and r % 2 == 0:
            token = int(head[r % n_head])
        else:
            token = 0
            while token in head.tolist():
                token += 1
        rows.append(torch.cat([torch.tensor([token], dtype=head.dtype), head]))
    return torch.stack(rows)


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=30)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(bt=5, v=300, n_head=3, dtype=torch.float32, center=True, corr=None, temp=1.0,
                          grad=True, strided=False, in_head=False), id="no_correction_center_fp32_grad"),
        pytest.param(dict(bt=4, v=130, n_head=5, dtype=torch.bfloat16, center=True, corr="tis", temp=1.0,
                          grad=True, strided=True, in_head=True), id="tis_clamp_center_bf16_grad_strided"),
        pytest.param(dict(bt=1, v=2, n_head=1, dtype=torch.float32, center=False, corr="ppo", temp=0.7,
                          grad=False, strided=False, in_head=False), id="ppo_nocenter_tiny"),
        pytest.param(dict(bt=3, v=2050, n_head=2, dtype=torch.float32, center=True, corr="mis", temp=1.3,
                          grad=True, strided=False, in_head=True), id="mis_drop_center_multiblock"),
    ],
)
def test_score_centering_kernel(case):
    device = torch.device(DEVICE)
    torch.manual_seed(0)
    bt, v, n_head = case["bt"], case["v"], case["n_head"]
    corr = _CORRECTIONS[case["corr"]] if case["corr"] is not None else None
    grad_scale, eps = 1.0 / bt, 1e-6
    logits = torch.randn(bt, v).to(case["dtype"])
    ids = _build_ids(bt, v, n_head, case["in_head"])
    token_logps = torch.randn(bt) * 0.5 - 2.0
    topk_logps = torch.randn(bt, n_head) * 0.5 - 2.5
    advantages = torch.randn(bt)
    if case["corr"] == "ppo":
        advantages[0] = -abs(advantages[0])
    if case["strided"]:
        x = torch.zeros(bt, 2 * v, dtype=case["dtype"], device=device)[:, ::2]
        x.copy_(logits.to(device))
    else:
        x = logits.clone().to(device)
    outs = _run_score_centering(x, ids.to(device), token_logps.to(device), topk_logps.to(device),
                                advantages.to(device), case["center"], corr, case["temp"], grad_scale, eps,
                                case["grad"])
    _sync()
    ref = _golden(logits, ids, token_logps, topk_logps, advantages, _correction_flags(corr), case["center"],
                  case["temp"], grad_scale, eps)
    assert outs[0].shape == (bt,) and outs[0].dtype == torch.float32
    for got, exp in zip(outs[:3], ref[:3]):
        got = got.cpu()
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, exp, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(outs[3].cpu(), ref[3], rtol=0, atol=0)
    if case["grad"]:
        got = x.float().cpu()
        assert got.shape == (bt, v) and torch.isfinite(got).all()
        rtol, atol = (2e-2, 1e-5) if case["dtype"] == torch.bfloat16 else (1e-4, 1e-4)
        torch.testing.assert_close(got, ref[4], rtol=rtol, atol=atol)
