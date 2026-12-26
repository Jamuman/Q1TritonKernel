# SPDX-License-Identifier: Apache-2.0
"""_gdn_recoverssm_verify_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py#L16
Local source: upstream_repos/vllm-ascend/vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py#L16 (commit ce2c39a)
Semantics: GDN RecoverSSM verify: per program (value tile, head, request) the checkpoint state[block, head, V, K] is read-only; for each token t of the request: x = a[t,h] + dt_bias[h], softplus(x, beta, threshold), decay = exp(-exp(A_log[h]) * softplus), beta_t = sigmoid(b[t,h]), optional L2 norm on q/k with rsqrt(sum + 1e-6) then q * scale, dec_state = state * decay, correction = (v - dec_state . k) * beta_t, state = dec_state + correction outer k, out[t,h] = state . q; fp32 replay[state_idx, h, pos, :] = [correction (V), normalized_k (K), decay (1)]. Requests with bos == eos are skipped; state_idx <= null_block_id (0) writes zeros to out and no records; the checkpoint is never written.
Generalization: 3 variants: (1) bf16 q/k/v/gates and bf16 checkpoint, GQA hk=1/hv=4, K=48 (BK=64, ragged) x V=100 (BV=64, ragged V, 2 value tiles), 3 requests including an empty request and a null-block request (state_idx 0), strided gate token stride, int32 indices, default scale dk^-0.5, L2 norm on; (2) fp32 q/k/v/gates and fp32 checkpoint, bf16 A_log/dt_bias, hk=2/hv=4, K=64=V=64 full tiles (no masks), gates given as [1,T,HV], int64 indices, explicit scale 0.2, softplus_beta 0.5, L2 norm off; (3) bf16, MHA hk=hv=4, K=32 full x V=96 ragged with the A5 large tile BV=128, requests of 1 and 6 tokens, linear softplus branch (beta * x > threshold), softplus_beta 2.0, L2 norm on.
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: Launcher is the minimal Triton launch logic of upstream gdn_recoverssm_verify: the vllm-ascend is_950 device query is dropped and the value tile is passed explicitly (64 = RECOVERSSM_VALUE_TILE, 128 = RECOVERSSM_VALUE_TILE_LARGE, i.e. the A5 large-tile path); no autotune. The kernel uses only standard Triton (tuple constexpr strides, num_warps=4, enable_fp_fusion=False), no Ascend-only Triton feature. Golden is pure torch in float64 from the same quantized inputs. fp32 outputs use rtol 1e-3 / atol 1e-4 because of the sequential recurrent reduction plus exp/log/sigmoid/rsqrt on device; bf16 out uses rtol 1e-2 / atol 1e-3 (bf16 rounding of an fp32 result). out is prefilled with NaN to expose unwritten elements; replay is compared only at positions the kernel writes (all other positions must keep the NaN prefill); the checkpoint must stay unchanged. Not covered: the K-ragged with V % BV == 0 mask_state branch. Not run on hardware (no accelerator locally).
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
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py#L10-L12 -----
RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_VALUE_TILE_LARGE = 128
RECOVERSSM_LARGE_TILE_MIN_PROGRAMS = 96


# ----- upstream_repos/vllm-ascend/vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py#L15-L171 -----
@triton.jit
def _gdn_recoverssm_verify_kernel(
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    state_ptr,
    replay_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    out_ptr,
    null_block_id,
    scale,
    softplus_beta,
    softplus_threshold,
    stride_a_token: tl.constexpr,
    stride_a_head: tl.constexpr,
    stride_b_token: tl.constexpr,
    stride_b_head: tl.constexpr,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_k_token: tl.constexpr,
    stride_k_head: tl.constexpr,
    stride_v_token: tl.constexpr,
    stride_v_head: tl.constexpr,
    state_strides: tl.constexpr,
    replay_strides: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_query_start_loc: tl.constexpr,
    stride_state_indices: tl.constexpr,
    NUM_KEY_HEADS: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    # Preserve physical page layouts, including padding between blocks or heads.
    # State: [block, head, value, key]; records: [block, head, pos, dim].
    stride_state_block: tl.constexpr = state_strides[0]
    stride_state_head: tl.constexpr = state_strides[1]
    stride_state_v: tl.constexpr = state_strides[2]
    stride_state_k: tl.constexpr = state_strides[3]
    stride_replay_block: tl.constexpr = replay_strides[0]
    stride_replay_head: tl.constexpr = replay_strides[1]
    stride_replay_position: tl.constexpr = replay_strides[2]
    stride_replay_dim: tl.constexpr = replay_strides[3]
    # Advance a register-held checkpoint and record each token's compact
    # correction/key/gate; persistent checkpoint pages remain read-only.
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(2)
    pid_h = tl.program_id(1)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    if bos == eos:
        return
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    # Provably-full tiles (K a power of two, BV dividing V) drop their
    # predication masks entirely; ragged shapes keep the original masks.
    if K == BK:
        mask_k = None
    else:
        mask_k = offs_k < K
    if V % BV == 0:
        mask_v = None
    else:
        mask_v = offs_v < V
    if (K == BK) and (V % BV == 0):
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]

    if state_idx <= null_block_id:
        for token_offset in range(query_len):
            tl.store(out_ptr + (bos + token_offset) * stride_out_token + pid_h * stride_out_head + offs_v, 0.0, mask_v)
        return

    state_ptrs = (
        state_ptr
        + state_idx * stride_state_block
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)

    key_head = pid_h // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    neg_A = -tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    q_start = q_ptr + bos * stride_q_token + key_head * stride_q_head + offs_k
    k_start = k_ptr + bos * stride_k_token + key_head * stride_k_head + offs_k
    qk_other = 0.0 if mask_k is not None else None
    next_q = tl.load(q_start, mask_k, qk_other)
    next_k = tl.load(k_start, mask_k, qk_other)
    for token_offset in range(query_len):
        token = bos + token_offset
        q = next_q.to(tl.float32)
        k = next_k.to(tl.float32)
        # Load the next Q/K before the current state update so the backend
        # can overlap them. Keep the prefetched values in the input dtype.
        next_offset = token_offset + 1
        if next_offset < query_len:
            next_q = tl.load(q_start + next_offset * stride_q_token, mask_k, qk_other)
            next_k = tl.load(k_start + next_offset * stride_k_token, mask_k, qk_other)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * stride_v_head + offs_v,
            mask_v,
            0.0 if mask_v is not None else None,
        ).to(tl.float32)
        x = tl.load(a_ptr + token * stride_a_token + pid_h * stride_a_head).to(tl.float32) + dt_bias
        softplus_x = tl.where(
            softplus_beta * x <= softplus_threshold,
            tl.log(1.0 + tl.exp(softplus_beta * x)) / softplus_beta,
            x,
        )
        gdn_gate = neg_A * softplus_x
        beta = tl.sigmoid(tl.load(b_ptr + token * stride_b_token + pid_h * stride_b_head).to(tl.float32))
        if USE_QK_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * scale

        # Store the same FP32 decay that is multiplied into the state.
        decay = tl.exp(gdn_gate)
        normalized_k = k

        decayed_state = state * decay
        correction = (v - tl.sum(decayed_state * normalized_k[None, :], axis=1)) * beta
        # GDN output consumes the updated state, including for the last token.
        state = decayed_state + correction[:, None] * normalized_k[None, :]
        out = tl.sum(state * q[None, :], axis=1)
        tl.store(out_ptr + token * stride_out_token + pid_h * stride_out_head + offs_v, out, mask_v)

        record_ptr = (
            replay_ptr
            + state_idx * stride_replay_block
            + pid_h * stride_replay_head
            + token_offset * stride_replay_position
        )
        tl.store(record_ptr + offs_v * stride_replay_dim, correction, mask_v)
        if pid_v == 0:
            tl.store(record_ptr + (V + offs_k) * stride_replay_dim, normalized_k, mask_k)
            tl.store(record_ptr + (V + K) * stride_replay_dim, decay)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 gdn_recoverssm_verify 的 Triton 启动逻辑）=====
def _launch(A_log, a, b, dt_bias, q, k, v, state, replay, query_start_loc,
            state_indices, scale, softplus_beta, softplus_threshold,
            use_qk_l2norm, value_tile):
    tokens, hk, dk = q.shape[1], q.shape[2], q.shape[3]
    hv, dv = v.shape[2], v.shape[3]
    if a.dim() == 3:  # upstream: a.reshape(tokens, hv); [T, HV] keeps its strides
        a = a.reshape(tokens, hv)
    if b.dim() == 3:
        b = b.reshape(tokens, hv)
    # Upstream uses torch.empty_like(v); the NaN prefill exposes unwritten outputs.
    out = torch.full_like(v, float("nan"), memory_format=torch.contiguous_format)
    rows = state_indices.numel()
    block_v = min(triton.next_power_of_2(dv), value_tile)
    grid = (triton.cdiv(dv, block_v), hv, rows)
    _gdn_recoverssm_verify_kernel[grid](
        A_log_ptr=A_log, a_ptr=a, b_ptr=b, dt_bias_ptr=dt_bias,
        q_ptr=q, k_ptr=k, v_ptr=v, state_ptr=state, replay_ptr=replay,
        query_start_loc_ptr=query_start_loc, state_indices_ptr=state_indices,
        out_ptr=out, null_block_id=0, scale=scale, softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        stride_a_token=a.stride(0), stride_a_head=a.stride(1),
        stride_b_token=b.stride(0), stride_b_head=b.stride(1),
        stride_q_token=q.stride(1), stride_q_head=q.stride(2),
        stride_k_token=k.stride(1), stride_k_head=k.stride(2),
        stride_v_token=v.stride(1), stride_v_head=v.stride(2),
        state_strides=state.stride(), replay_strides=replay.stride(),
        stride_out_token=out.stride(1), stride_out_head=out.stride(2),
        stride_query_start_loc=query_start_loc.stride(0),
        stride_state_indices=state_indices.stride(0),
        NUM_KEY_HEADS=hk, NUM_VALUE_HEADS=hv, K=dk, V=dv,
        BK=triton.next_power_of_2(dk), BV=block_v, USE_QK_L2NORM=use_qk_l2norm,
        num_warps=4, enable_fp_fusion=False,
    )
    return out


# ===== PyTorch golden reference（纯 torch，float64，按源码契约复算）=====
def _golden(A_log, a, b, dt_bias, q, k, v, state, replay, query_start_loc,
            state_indices, scale, softplus_beta, softplus_threshold, use_qk_l2norm):
    T, hk, dk = q.shape[1], q.shape[2], q.shape[3]
    hv, dv = v.shape[2], v.shape[3]
    gqa = hv // hk
    nb, spec_len, dims = replay.shape[0], replay.shape[2], replay.shape[3]
    out = torch.full((1, T, hv, dv), float("nan"), dtype=torch.float64)
    rec = torch.full((nb, hv, spec_len, dims), float("nan"), dtype=torch.float64)
    written = torch.zeros(nb, hv, spec_len, dtype=torch.bool)
    qf, kf, vf = q[0].double(), k[0].double(), v[0].double()
    af, bf = a.reshape(T, hv).double(), b.reshape(T, hv).double()
    for row in range(state_indices.numel()):
        bos, eos = int(query_start_loc[row]), int(query_start_loc[row + 1])
        if bos == eos:
            continue
        idx = int(state_indices[row])
        if idx <= 0:  # null block: zero output, no records
            out[0, bos:eos] = 0.0
            continue
        for h in range(hv):
            x = af[bos:eos, h] + dt_bias[h].double()
            bx = softplus_beta * x
            sp = torch.where(bx <= softplus_threshold,
                             torch.log(1.0 + torch.exp(bx)) / softplus_beta, x)
            decay = torch.exp(-torch.exp(A_log[h].double()) * sp)
            beta = torch.sigmoid(bf[bos:eos, h])
            qq, kk = qf[bos:eos, h // gqa], kf[bos:eos, h // gqa]
            if use_qk_l2norm:
                qq = qq * torch.rsqrt((qq * qq).sum(-1, keepdim=True) + 1e-6)
                kk = kk * torch.rsqrt((kk * kk).sum(-1, keepdim=True) + 1e-6)
            qq = qq * scale
            st = state[idx, h].double()
            for t in range(eos - bos):
                dec = st * decay[t]
                corr = (vf[bos + t, h] - (dec * kk[t]).sum(-1)) * beta[t]
                st = dec + corr[:, None] * kk[t][None, :]
                out[0, bos + t, h] = (st * qq[t]).sum(-1)
                rec[idx, h, t, :dv] = corr
                rec[idx, h, t, dv:dv + dk] = kk[t]
                rec[idx, h, t, dv + dk] = decay[t]
                written[idx, h, t] = True
    return out, rec, written


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _make_inputs(p):
    g = torch.Generator().manual_seed(p.get("seed", 0))

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=g).to(dtype)

    hk, hv, dk, dv, nb = p["hk"], p["hv"], p["dk"], p["dv"], p["blocks"]
    it = torch.int32 if p["idx_dtype"] == "int32" else torch.int64
    T = sum(p["lens"])
    inp = {
        "q": rand(1, T, hk, dk, p["dtype"]), "k": rand(1, T, hk, dk, p["dtype"]),
        "v": rand(1, T, hv, dv, p["dtype"]),
        "A_log": rand(hv, dtype=p["ab_dtype"]) * 0.7,
        "dt_bias": rand(hv, dtype=p["ab_dtype"]) * 0.1,
        "state": rand(nb, hv, dv, dk, p["state_dtype"]),
    }
    if p.get("strided_gate"):  # token stride 2 * hv, heads stay contiguous
        a = (rand(T, 2 * hv, dtype=p["gate_dtype"]) * 0.5)[:, :hv]
    else:
        a = rand(T, hv, dtype=p["gate_dtype"]) * 0.5
    b = rand(T, hv, dtype=p["gate_dtype"])
    if p.get("gate_3d"):  # upstream also accepts [1, T, HV]
        a, b = a[None], b[None]
    if "a_boost_head" in p:  # beta * x > threshold -> linear softplus branch
        a[..., p["a_boost_head"]] += 12.0
    inp["a"], inp["b"] = a, b
    qsl = [0]
    for n in p["lens"]:
        qsl.append(qsl[-1] + n)
    inp["query_start_loc"] = torch.tensor(qsl, dtype=it)
    inp["state_indices"] = torch.tensor(p["sidx"], dtype=it)
    inp["replay"] = torch.full((nb, hv, p["spec_len"], dv + dk + 1), float("nan"))
    return inp


# V1: K/V both ragged + empty request + null block; V2: full tiles, fp32, no L2 norm;
# V3: K full + V ragged with the A5 large tile (BV=128), 1-token and 6-token requests.
_CASES = [
    pytest.param(dict(hk=1, hv=4, dk=48, dv=100, blocks=4, lens=[5, 0, 3], sidx=[2, 1, 0],
                      spec_len=5, dtype=torch.bfloat16, gate_dtype=torch.bfloat16,
                      ab_dtype=torch.float32, state_dtype=torch.bfloat16,
                      idx_dtype="int32", strided_gate=True, scale=None,
                      softplus_beta=1.0, l2norm=True, tile=64),
                 id="bf16_ragged_kv_gqa4_empty_null_row"),
    pytest.param(dict(hk=2, hv=4, dk=64, dv=64, blocks=4, lens=[3, 4], sidx=[1, 3],
                      spec_len=4, dtype=torch.float32, gate_dtype=torch.float32,
                      ab_dtype=torch.bfloat16, state_dtype=torch.float32,
                      idx_dtype="int64", gate_3d=True, scale=0.2,
                      softplus_beta=0.5, l2norm=False, tile=64),
                 id="fp32_fulltile_gqa2_no_l2norm"),
    pytest.param(dict(hk=4, hv=4, dk=32, dv=96, blocks=3, lens=[1, 6], sidx=[1, 2],
                      spec_len=8, dtype=torch.bfloat16, gate_dtype=torch.bfloat16,
                      ab_dtype=torch.float32, state_dtype=torch.float32,
                      idx_dtype="int32", a_boost_head=1, scale=0.3,
                      softplus_beta=2.0, l2norm=True, tile=128),
                 id="bf16_kfull_vragged_tile128_single_token"),
]


# ===== launcher / PyTorch golden / 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("case", _CASES)
def test_gdn_recoverssm_verify_kernel(case):
    inp = _make_inputs(case)
    scale = case["dk"] ** -0.5 if case["scale"] is None else case["scale"]
    exp_out, exp_rec, written = _golden(
        inp["A_log"], inp["a"], inp["b"], inp["dt_bias"], inp["q"], inp["k"],
        inp["v"], inp["state"], inp["replay"], inp["query_start_loc"],
        inp["state_indices"], scale, case["softplus_beta"], 20.0, case["l2norm"])
    dev = {name: t.to(DEVICE) for name, t in inp.items()}
    out = _launch(
        dev["A_log"], dev["a"], dev["b"], dev["dt_bias"], dev["q"], dev["k"],
        dev["v"], dev["state"], dev["replay"], dev["query_start_loc"],
        dev["state_indices"], scale, case["softplus_beta"], 20.0,
        case["l2norm"], case["tile"])
    torch.npu.synchronize()
    assert out.shape == inp["v"].shape and out.dtype == inp["v"].dtype
    # bf16 out: bf16 rounding of an fp32 result; fp32: recurrent reduction tolerance.
    rtol, atol = (1e-2, 1e-3) if out.dtype == torch.bfloat16 else (1e-3, 1e-4)
    out_c, rec_c = out.cpu().double(), dev["replay"].cpu()
    assert torch.isfinite(out_c).all()
    torch.testing.assert_close(out_c, exp_out, rtol=rtol, atol=atol)
    wm = written[..., None].expand_as(rec_c)
    assert torch.isnan(rec_c[~wm]).all()  # untouched records keep the prefill
    assert torch.isfinite(rec_c[wm]).all()
    torch.testing.assert_close(rec_c[wm].double(), exp_rec[wm], rtol=1e-3, atol=1e-4)
    assert torch.equal(dev["state"].cpu(), inp["state"])  # checkpoint stays read-only
