# SPDX-License-Identifier: Apache-2.0
"""_kda_recoverssm_verify_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/ops/recoverssm.py#L64
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/recoverssm.py#L64 (commit 59e27f2)
上游参考: test_bak/upstream_cuda/vllm__test_recoverssm_kernels.py
  （归档的 vllm 链接测试；上游测试为 CUDA 专用：CuTe RecoverSSM 需 SM10x + cutlass 且从 vllm
  导入，同时覆盖 causal_conv1d_update / verify / state commit 整条链路，无法拆成单 kernel
  用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/vllm/016_test__kda_recoverssm_verify_kernel.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: Kimi-K3 RecoverSSM 的 KDA 投机验证（不修改 checkpoint）。输入
  q/k/raw_g: [1, tokens, H, K]，v: [1, tokens, H, V]，raw_beta: [1, tokens, H]，
  A_log: [H]，dt_bias: [H, K]，checkpoint_state: [num_blocks, H, V, K]，
  query_start_loc: [batch+1]（累计 token 偏移），state_indices: [batch]
  （<= null_block_id 视为无效请求）。grid = (cdiv(V, BV), batch, H)。对每个
  请求 b 的前 query_len 个 token（最多 SPEC_QUERY_LEN 个）：null_block 请求把
  out 写 0；否则从 state_indices[b] 读出状态 `state [V, K]`，按 token 依次做
  KDA 递归：`k_hat = k * rsqrt(sum(k^2)+1e-6)`，`gate = _kda_gate(raw_g,
  dt_bias, A=exp(A_log))`（USE_LOWER_BOUND 时 `lower_bound*sigmoid(A*g)`，否则
  `-A*softplus(g)`），`state *= exp(gate)`，`corr = (v - sum(state*k_hat)) *
  sigmoid(raw_beta)`，`state += corr * k_hat`，`q_hat = q*rsqrt(sum(q^2)+1e-6)
  * K^-0.5`，`out = sum(state * q_hat)`；同时把 corr 写入 correction cache
  [b, h, pos, V]（fp32），把 [k, raw_g] 拼接写入 kg cache [b, h, pos, 2K]
  （pid_v==0 时，激活 dtype）。
Generalization: 覆盖 dtype fp32/bf16（q/k/v/raw_g/raw_beta/state/caches）、
  K 非 2 的幂（48 -> BK=64 尾 mask）、V 非 2 的幂（40/96 -> BV=32 多 v block 与
  尾 mask）、多 head（1/2/3）、batch 2–3、spec_query_len 1–4、query_len 含
  短于 spec 窗口与为 0 的请求、state_indices 含 null_block(0)、
  USE_LOWER_BOUND True/False。
Device: cuda
Notes:
  - kernel 与 _kda_gate / _kda_recurrent_step 从源码逐行照搬，无 autotune 改动；
    host launcher 只提取 `kda_recoverssm_verify` 的校验/启动逻辑（去掉
    KDARecoverSSMRecords dataclass 与框架 import，用显式 cache 张量代替），
    grid/BK/BV/num_warps/num_stages 与上游一致。
  - golden 用 fp32 torch 独立沿时间步递推；kernel 用 tl.rsqrt/tl.exp/tl.log，
    与 torch 的 FP32 实现可能有 1–2 ulp 差异，故 fp32 数学输出（out、corr）
    使用 rtol=1e-4/atol=1e-4；v 为 bf16 时 out（bf16 舍入主导）使用
    rtol=2e-2/atol=2e-2。kg cache 只是 k/raw_g 的 dtype 往返保存，要求逐位相等。
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_kda_recoverssm_verify_kernel_performance，参数化与精度用例完全一致（同一 _CASES 列表
  = _case_spec()：同参数、同数量、同顺序）；输入按精度用例的构造方式（同 seed/dtype/数值范围）
  直接建在目标设备上，fn_triton 只调用 _launch_recoverssm_verify launcher（不含 golden/断言），
  热身一次后统一交给 test_common.profiling_test(fn_triton, "cuda", torch.device("cuda"))
  采集；_profiling_test 不可用或 CUDA 不可用时 skip。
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


def _select_device():
    if torch.cuda.is_available():
        return "cuda"
    return None


DEVICE = _select_device()

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# 与 vllm.v1.attention.backends.utils.NULL_BLOCK_ID 相同
_NULL_BLOCK_ID = 0


@triton.jit
def _kda_gate(
    raw_g,
    dt_bias,
    A,
    lower_bound,
    USE_LOWER_BOUND: tl.constexpr,
):
    gate_input = raw_g + dt_bias
    if USE_LOWER_BOUND:
        return lower_bound * tl.sigmoid(A * gate_input)
    softplus_gate = tl.where(
        gate_input > 20.0,
        gate_input,
        tl.log(1.0 + tl.exp(gate_input)),
    )
    return -A * softplus_gate


@triton.jit
def _kda_recurrent_step(
    state,
    k,
    v,
    raw_g,
    raw_beta,
    dt_bias,
    A,
    lower_bound,
    USE_LOWER_BOUND: tl.constexpr,
):
    normalized_k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
    gate = _kda_gate(
        raw_g,
        dt_bias,
        A,
        lower_bound,
        USE_LOWER_BOUND,
    )

    state *= tl.exp(gate)[None, :]
    correction = v - tl.sum(state * normalized_k[None, :], axis=1)
    correction *= tl.sigmoid(raw_beta)
    return state + correction[:, None] * normalized_k[None, :], correction


@triton.jit
def _kda_recoverssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    lower_bound,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_row,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_row,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    stride_query_start_loc,
    stride_state_indices,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(
        tl.int64
    )
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]

    if state_idx <= null_block_id:
        for token_offset in tl.static_range(SPEC_QUERY_LEN):
            token_valid = token_offset < query_len
            tl.store(
                out_ptr + (bos + token_offset) * stride_out_token + pid_h * V + offs_v,
                tl.zeros([BV], dtype=tl.float32),
                mask=token_valid & mask_v,
            )
        return

    state_ptrs = (
        state_ptr
        + state_idx * stride_state_block
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    state = tl.load(state_ptrs, mask=mask_state, other=0.0).to(tl.float32)
    A = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))

    for token_offset in tl.static_range(SPEC_QUERY_LEN):
        token_valid = token_offset < query_len
        token = bos + token_offset
        q = tl.load(
            q_ptr + token * stride_q_token + pid_h * K + offs_k,
            mask=token_valid & mask_k,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + token * stride_k_token + pid_h * K + offs_k,
            mask=token_valid & mask_k,
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * V + offs_v,
            mask=token_valid & mask_v,
            other=0.0,
        ).to(tl.float32)
        raw_g = tl.load(
            raw_g_ptr + token * stride_g_token + pid_h * K + offs_k,
            mask=token_valid & mask_k,
            other=0.0,
        ).to(tl.float32)
        raw_beta = tl.load(
            raw_beta_ptr + token * stride_beta_token + pid_h,
            mask=token_valid,
            other=0.0,
        ).to(tl.float32)

        q *= tl.rsqrt(tl.sum(q * q) + 1e-6) * (K**-0.5)
        dt_bias = tl.load(dt_bias_ptr + pid_h * K + offs_k, mask=mask_k, other=0.0).to(
            tl.float32
        )
        updated_state, correction = _kda_recurrent_step(
            state,
            k,
            v,
            raw_g,
            raw_beta,
            dt_bias,
            A,
            lower_bound,
            USE_LOWER_BOUND,
        )
        state = tl.where(token_valid, updated_state, state)

        out = tl.sum(state * q[None, :], axis=1)
        tl.store(
            out_ptr + token * stride_out_token + pid_h * V + offs_v,
            out,
            mask=token_valid & mask_v,
        )

        correction_ptr = (
            correction_cache_ptr
            + pid_b * stride_correction_row
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=token_valid & mask_v,
        )
        if pid_v == 0:
            kg_ptr = (
                kg_cache_ptr
                + pid_b * stride_kg_row
                + pid_h * stride_kg_head
                + token_offset * stride_kg_pos
            )
            tl.store(
                kg_ptr + offs_k * stride_kg_dim,
                k,
                mask=token_valid & mask_k,
            )
            tl.store(
                kg_ptr + (K + offs_k) * stride_kg_dim,
                raw_g,
                mask=token_valid & mask_k,
            )


# ===== host launcher（照搬 kda_recoverssm_verify 的启动逻辑）=====
def _launch_recoverssm_verify(
    q,
    k,
    v,
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    lower_bound,
    checkpoint_state,
    correction_cache,
    kg_cache,
    out,
    query_start_loc,
    state_indices,
    spec_query_len,
):
    _, total_tokens, num_heads, key_dim = q.shape
    value_dim = v.shape[-1]
    batch = state_indices.shape[0]
    block_k = triton.next_power_of_2(key_dim)
    block_v = min(triton.next_power_of_2(value_dim), 32)
    grid = (triton.cdiv(value_dim, block_v), batch, num_heads)
    _kda_recoverssm_verify_kernel[grid](
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        checkpoint_state,
        correction_cache,
        kg_cache,
        out,
        query_start_loc,
        state_indices,
        lower_bound or 0.0,
        _NULL_BLOCK_ID,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        raw_g.stride(1),
        raw_beta.stride(1),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        correction_cache.stride(0),
        correction_cache.stride(1),
        correction_cache.stride(2),
        correction_cache.stride(3),
        kg_cache.stride(0),
        kg_cache.stride(1),
        kg_cache.stride(2),
        kg_cache.stride(3),
        out.stride(1),
        query_start_loc.stride(0),
        state_indices.stride(0),
        K=key_dim,
        V=value_dim,
        BK=block_k,
        BV=block_v,
        SPEC_QUERY_LEN=spec_query_len,
        USE_LOWER_BOUND=lower_bound is not None,
        num_warps=4,
        num_stages=2,
    )


# ===== PyTorch golden reference =====
def _golden_recoverssm_verify(
    q,
    k,
    v,
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    lower_bound,
    checkpoint_state,
    query_start_loc,
    state_indices,
    spec_query_len,
):
    total_tokens = q.shape[1]
    num_heads = q.shape[2]
    key_dim = q.shape[3]
    value_dim = v.shape[3]
    batch = state_indices.shape[0]

    out = torch.zeros((1, total_tokens, num_heads, value_dim), dtype=v.dtype)
    corr = torch.zeros(
        (batch, num_heads, spec_query_len, value_dim), dtype=torch.float32
    )
    kg = torch.zeros(
        (batch, num_heads, spec_query_len, 2 * key_dim), dtype=q.dtype
    )
    written = torch.zeros((batch, num_heads, spec_query_len), dtype=torch.bool)

    dt_bias_2d = dt_bias.float().view(num_heads, key_dim)
    for b in range(batch):
        bos = int(query_start_loc[b])
        eos = int(query_start_loc[b + 1])
        qlen = eos - bos
        sidx = int(state_indices[b])
        for h in range(num_heads):
            if sidx <= _NULL_BLOCK_ID:
                n_valid = min(qlen, spec_query_len)
                if n_valid > 0:
                    out[0, bos : bos + n_valid, h, :] = 0
                continue
            state = checkpoint_state[sidx, h].float().clone()  # [V, K]
            A = torch.exp(A_log[h].float())
            dtb = dt_bias_2d[h]
            for off in range(min(qlen, spec_query_len)):
                t = bos + off
                qv = q[0, t, h].float()
                kv = k[0, t, h].float()
                vv = v[0, t, h].float()
                gv = raw_g[0, t, h].float()
                beta = raw_beta[0, t, h].float()
                q_hat = qv * torch.rsqrt(torch.sum(qv * qv) + 1e-6) * (key_dim**-0.5)
                nk_hat = kv * torch.rsqrt(torch.sum(kv * kv) + 1e-6)
                gate_input = gv + dtb
                if lower_bound is not None:
                    gate = lower_bound * torch.sigmoid(A * gate_input)
                else:
                    sp = torch.where(
                        gate_input > 20.0,
                        gate_input,
                        torch.log(1.0 + torch.exp(gate_input)),
                    )
                    gate = -A * sp
                state = state * torch.exp(gate)[None, :]
                correction = vv - torch.sum(state * nk_hat[None, :], dim=1)
                correction = correction * torch.sigmoid(beta)
                state = state + correction[:, None] * nk_hat[None, :]
                out_f = torch.sum(state * q_hat[None, :], dim=1)
                out[0, t, h, :] = out_f.to(v.dtype)
                corr[b, h, off, :] = correction
                kg[b, h, off, :key_dim] = kv.to(q.dtype)
                kg[b, h, off, key_dim:] = gv.to(q.dtype)
                written[b, h, off] = True
    return out, corr, kg, written


def _case_spec():
    return [
        pytest.param(
            dict(
                dtype=torch.float32,
                state_dtype=torch.float32,
                num_heads=2,
                key_dim=32,
                value_dim=32,
                query_lens=[3, 2],
                spec_query_len=4,
                state_indices=[1, 3],
                num_blocks=5,
                lower_bound=None,
                seed=11,
            ),
            id="fp32_softplus_batch2",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                state_dtype=torch.bfloat16,
                num_heads=3,
                key_dim=48,
                value_dim=40,
                query_lens=[3, 1],
                spec_query_len=3,
                state_indices=[2, 0],
                num_blocks=4,
                lower_bound=-5.0,
                seed=22,
            ),
            id="bf16_tailK48V40_lowerbound_null",
        ),
        pytest.param(
            dict(
                dtype=torch.float32,
                state_dtype=torch.float32,
                num_heads=1,
                key_dim=64,
                value_dim=96,
                query_lens=[2, 0, 1],
                spec_query_len=2,
                state_indices=[1, 2, 0],
                num_blocks=3,
                lower_bound=-3.0,
                seed=33,
            ),
            id="fp32_empty_req_null_req",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                state_dtype=torch.bfloat16,
                num_heads=2,
                key_dim=16,
                value_dim=64,
                query_lens=[1],
                spec_query_len=1,
                state_indices=[2],
                num_blocks=3,
                lower_bound=None,
                seed=44,
            ),
            id="bf16_decode_single_token",
        ),
    ]


def _build_case(conf):
    g = torch.Generator(device="cpu").manual_seed(conf["seed"])
    dtype = conf["dtype"]
    state_dtype = conf["state_dtype"]
    num_heads = conf["num_heads"]
    key_dim = conf["key_dim"]
    value_dim = conf["value_dim"]
    query_lens = conf["query_lens"]
    spec_query_len = conf["spec_query_len"]
    batch = len(query_lens)
    total_tokens = sum(query_lens)
    num_blocks = conf["num_blocks"]
    lower_bound = conf["lower_bound"]

    query_start_loc = torch.tensor(
        [0] + [sum(query_lens[: i + 1]) for i in range(batch)], dtype=torch.int32
    )
    state_indices = torch.tensor(conf["state_indices"], dtype=torch.int32)

    q = (torch.randn(1, total_tokens, num_heads, key_dim, generator=g)).to(dtype)
    k = (torch.randn(1, total_tokens, num_heads, key_dim, generator=g)).to(dtype)
    v = (torch.randn(1, total_tokens, num_heads, value_dim, generator=g)).to(dtype)
    raw_g = (torch.randn(1, total_tokens, num_heads, key_dim, generator=g) * 0.5).to(
        dtype
    )
    raw_beta = (torch.randn(1, total_tokens, num_heads, generator=g) * 0.5).to(dtype)
    A_log = (torch.randn(num_heads, generator=g) * 0.3 - 0.5).to(torch.float32)
    dt_bias = (torch.randn(num_heads, key_dim, generator=g) * 0.2).to(torch.float32)
    checkpoint_state = (
        torch.randn(num_blocks, num_heads, value_dim, key_dim, generator=g) * 0.5
    ).to(state_dtype)

    corr_sentinel = -999.0
    kg_sentinel = -7.0
    out_sentinel = -1234.0
    correction_cache = torch.full(
        (batch, num_heads, spec_query_len, value_dim),
        corr_sentinel,
        dtype=torch.float32,
    )
    kg_cache = torch.full(
        (batch, num_heads, spec_query_len, 2 * key_dim),
        kg_sentinel,
        dtype=dtype,
    )
    out = torch.full_like(v, out_sentinel)

    gold_out, gold_corr, gold_kg, written = _golden_recoverssm_verify(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        query_start_loc,
        state_indices,
        spec_query_len,
    )

    dev = torch.device(DEVICE)
    args_dev = dict(
        q=q.to(dev),
        k=k.to(dev),
        v=v.to(dev),
        raw_g=raw_g.to(dev),
        raw_beta=raw_beta.to(dev),
        A_log=A_log.to(dev),
        dt_bias=dt_bias.to(dev),
        checkpoint_state=checkpoint_state.to(dev),
        correction_cache=correction_cache.to(dev),
        kg_cache=kg_cache.to(dev),
        out=out.to(dev),
        query_start_loc=query_start_loc.to(dev),
        state_indices=state_indices.to(dev),
    )
    _launch_recoverssm_verify(
        args_dev["q"],
        args_dev["k"],
        args_dev["v"],
        args_dev["raw_g"],
        args_dev["raw_beta"],
        args_dev["A_log"],
        args_dev["dt_bias"],
        lower_bound,
        args_dev["checkpoint_state"],
        args_dev["correction_cache"],
        args_dev["kg_cache"],
        args_dev["out"],
        args_dev["query_start_loc"],
        args_dev["state_indices"],
        spec_query_len,
    )
    torch.cuda.synchronize()

    return dict(
        dtype=dtype,
        batch=batch,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        spec_query_len=spec_query_len,
        corr_sentinel=corr_sentinel,
        kg_sentinel=kg_sentinel,
        out=args_dev["out"].cpu(),
        corr=args_dev["correction_cache"].cpu(),
        kg=args_dev["kg_cache"].cpu(),
        gold_out=gold_out,
        gold_corr=gold_corr,
        gold_kg=gold_kg,
        written=written,
    )


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize("conf", _case_spec())
def test_kda_recoverssm_verify_kernel(conf):
    res = _build_case(conf)
    dtype = res["dtype"]
    corr_sentinel = torch.tensor(res["corr_sentinel"], dtype=torch.float32)
    kg_sentinel = torch.tensor(res["kg_sentinel"], dtype=dtype)
    written = res["written"]

    out = res["out"]
    gold_out = res["gold_out"]
    corr = res["corr"]
    gold_corr = res["gold_corr"]
    kg = res["kg"]
    gold_kg = res["gold_kg"]

    # (1) 形状 / dtype
    assert out.shape == gold_out.shape
    assert out.dtype == dtype
    assert corr.shape == gold_corr.shape
    assert corr.dtype == torch.float32
    assert kg.shape == gold_kg.shape
    assert kg.dtype == dtype

    # (2) out：fp32 数学路径（v 为 fp32）用 1e-4；v 为 bf16 时由 bf16 舍入主导
    out_tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(
        out.float(),
        gold_out.float(),
        rtol=out_tol,
        atol=out_tol,
        equal_nan=False,
    )

    # (3) correction cache：已写位置与 golden 一致（fp32），未写位置保持哨兵
    w4 = written[:, :, :, None].expand_as(corr)
    assert torch.isfinite(corr[w4]).all()
    torch.testing.assert_close(
        corr[w4],
        gold_corr[w4],
        rtol=1e-4,
        atol=1e-4,
        equal_nan=False,
    )
    assert torch.all(corr[~w4] == corr_sentinel), "unwritten corr slots must stay sentinel"

    # (4) kg cache：只是 k/raw_g 的 dtype 往返保存，要求逐位相等；未写位置哨兵
    w4k = written[:, :, :, None].expand_as(kg)
    assert torch.equal(kg[w4k], gold_kg[w4k])
    assert torch.all(kg[~w4k] == kg_sentinel), "unwritten kg slots must stay sentinel"


# ---------------------------------------------------------------------------
# 性能用例：复用 Q1TritonKernel/test_common.py 的 profiling_test（Q4 格式）
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# 必须与精度用例的 parametrize 完全一致：同参数、同数量、同顺序
_CASES = _case_spec()


def _make_perf_inputs(conf, device):
    """按精度用例的构造方式（同 seed/dtype/数值范围）直接建在目标设备上。"""
    dtype = conf["dtype"]
    state_dtype = conf["state_dtype"]
    num_heads = conf["num_heads"]
    key_dim = conf["key_dim"]
    value_dim = conf["value_dim"]
    query_lens = conf["query_lens"]
    spec_query_len = conf["spec_query_len"]
    batch = len(query_lens)
    total_tokens = sum(query_lens)
    num_blocks = conf["num_blocks"]

    torch.manual_seed(conf["seed"])
    query_start_loc = torch.tensor(
        [0] + [sum(query_lens[: i + 1]) for i in range(batch)],
        dtype=torch.int32,
        device=device,
    )
    state_indices = torch.tensor(
        conf["state_indices"], dtype=torch.int32, device=device
    )

    q = torch.randn(1, total_tokens, num_heads, key_dim, device=device).to(dtype)
    k = torch.randn(1, total_tokens, num_heads, key_dim, device=device).to(dtype)
    v = torch.randn(1, total_tokens, num_heads, value_dim, device=device).to(dtype)
    raw_g = (
        torch.randn(1, total_tokens, num_heads, key_dim, device=device) * 0.5
    ).to(dtype)
    raw_beta = (
        torch.randn(1, total_tokens, num_heads, device=device) * 0.5
    ).to(dtype)
    A_log = (torch.randn(num_heads, device=device) * 0.3 - 0.5).to(torch.float32)
    dt_bias = (torch.randn(num_heads, key_dim, device=device) * 0.2).to(
        torch.float32
    )
    checkpoint_state = (
        torch.randn(num_blocks, num_heads, value_dim, key_dim, device=device) * 0.5
    ).to(state_dtype)

    correction_cache = torch.full(
        (batch, num_heads, spec_query_len, value_dim),
        -999.0,
        dtype=torch.float32,
        device=device,
    )
    kg_cache = torch.full(
        (batch, num_heads, spec_query_len, 2 * key_dim),
        -7.0,
        dtype=dtype,
        device=device,
    )
    out = torch.full(v.shape, -1234.0, dtype=dtype, device=device)

    return (
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        conf["lower_bound"],
        checkpoint_state,
        correction_cache,
        kg_cache,
        out,
        query_start_loc,
        state_indices,
        spec_query_len,
    )


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("conf", _CASES)
def test_kda_recoverssm_verify_kernel_performance(conf):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_recoverssm_verify。"""
    device = torch.device(DEVICE)
    device_type = DEVICE
    perf_args = _make_perf_inputs(conf, device)

    def fn_triton():
        _launch_recoverssm_verify(*perf_args)

    fn_triton()  # 预热一次（完成 JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, device_type, device)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
