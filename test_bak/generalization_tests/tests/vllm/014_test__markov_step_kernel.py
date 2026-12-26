# SPDX-License-Identifier: Apache-2.0
"""_markov_step_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/specialized_decode/drafter/markov.py#L125
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/specialized_decode/drafter/markov.py#L125 (commit 59e27f2)
Semantics: DSpark Markov 链单步转移。每个 program 负责一个 [VB] 词表区间与
  [RB] 行：按上一 token 取 markov_w1 嵌入 `emb = w1[prev]`，流式读取 markov_w2
  的 [VT, RANK] tile 做 `acc = tl.dot(emb, w2.T)`（FP32 累加），把 acc 舍入到
  base logits 的 dtype 后与 base logits 做一次 FP32 加法（`_add_rn`）再舍入回
  该 dtype，写入 draft logits cache 的 `[crow, STEP, :]`，并对该区间内每个
  token 计算 Gumbel key（`_gumbel_key`：murmur3 keyed by request seed ^ step<<32、
  position-1+SALT、token id；temp==0 时为普通 logits），求区间最大值/索引写入
  `out_max`/`out_arg`；`_markov_select_kernel` 再对每个 row 取各 program 最大值中
  的第一个（tie-break left）得到该步 token。
Generalization: 覆盖 STEP=0（读 input_ids[anchor]）/STEP=1（读 prev_tok）、
  vocab 非 VT 整数倍尾部（96，VB=64 -> 末尾 32 列被 mask）、RANK=16/32/64、
  base dtype bf16/fp32、temp 含 0（贪心）与非 0（Gumbel）、precomputed noise
  分支（NOISE=True）、row_mapping 分片 cache（含 crow=-1 与 -1 无效请求行）、
  USE_FP64 True/False、以及 rows 不足 RB=16 的行 mask 与 rs_cap 尾行不写。
Device: cuda（kernel 含 PTX 内联汇编 `add.rn.f32`，仅 CUDA GPU；无 CUDA 时 skip）
Notes:
  - 上游 @triton.autotune 不存在；`FusedMarkov.run` 的启动配置（VB=256, RB=16,
    num_warps=4, num_stages=2）中仅把 VB 缩小为 64/128 以满足小词表测试，未改变
    数学语义；`_markov_select_kernel` 作为同文件依赖一并照搬并执行。
  - golden 独立用 torch 实现 murmur3 hash / `_log1p_neg_stable` / Gumbel key /
    FP32 dot + 舍入；由于 `tl.dot` 与 torch matmul 的 FP32 求和顺序不同，bf16
    base 的 logits 可能差 1 个 bf16 ulp，因此 bf16 变体比较 cache 用
    rtol=2e-2/atol=3e-2，out_max 用 rtol=2e-2/atol=1e-1；fp32 变体用
    rtol=1e-4/atol=1e-4（cache）与 1e-3（out_max）。
  - 选中 token 用“其 golden key 不低于 golden 最大值减容差”的判定（bf16 容差
    0.1、fp32 容差 1e-3），避免接近平局时因 1 ulp logits 差异造成假失败，同时
    仍能抓出 token 选错。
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
    # 仅 CUDA：kernel 使用 PTX 内联汇编 add.rn.f32
    if torch.cuda.is_available():
        return "cuda"
    return None


DEVICE = _select_device()

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# 词表 tile 宽度（tensor-core N）。
VT = 64
_DRAFT_NOISE_SALT = 1 << 30


@triton.jit
def _add_rn(a, b):
    # One rounded FP32 add, kept apart from the dot: the compiler would otherwise
    # fold the base logits into the dot's accumulator (another summation order).
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gumbel_key(lf, temp, seed, pos, v, USE_FP64: tl.constexpr):
    """`gumbel_noised_argmax`'s key of FP32 logits `lf` (temperature applied
    in FP32, then the draft-salted noise; plain logits at temperature 0)."""
    noisy = temp != 0.0
    lf = tl.where(noisy, lf / temp, lf)
    if USE_FP64:
        lf = lf.to(tl.float64)
        u = murmur3_uniform64(seed, pos, v)
        g = -tl.log(-tl.log(u))
    else:
        u = murmur3_uniform32(seed, pos, v)
        g = -tl.log(-_log1p_neg_stable(u))
    return tl.where(noisy, lf + g, lf)


@triton.jit
def spec_step_seed(seed, step):
    """Mix a speculative step into the high bits of a request seed."""
    return seed ^ (tl.cast(step, tl.int64) << 32)


@triton.jit
def _murmur3_rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _murmur3_rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _murmur3_rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_fmix32(h):
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def murmur3_hash32(seed, pos, offset, domain: tl.constexpr = 0):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.uint32)
    # Keep the request-wide prefix scalar until the token offset is mixed in.
    h = (seed ^ seed).to(tl.uint32)
    h ^= domain
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, offset)
    return _murmur3_fmix32(h ^ 16)


@triton.jit
def murmur3_uniform32(seed, pos, offset):
    random32 = murmur3_hash32(seed, pos, offset)
    hi16 = (random32 >> 16).to(tl.int32)
    lo16 = (random32 & 0xFFFF).to(tl.int32)
    return (
        hi16.to(tl.float32) * 1.52587890625e-05
        + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


@triton.jit
def _uniform64_from_random53(random53):
    uniform = (random53.to(tl.float64) + 0.5) * 1.1102230246251565e-16
    # The largest midpoint rounds to 1.0 in fp64; keep the uniform open without
    # relying on a near-one literal that Triton may materialize in fp32.
    return tl.where(uniform == 1.0, uniform - 1.1102230246251565e-16, uniform)


@triton.jit
def murmur3_uniform64(seed, pos, offset):
    lo = murmur3_hash32(seed, pos, offset).to(tl.uint64)
    hi = murmur3_hash32(seed, pos, offset, domain=0x9E3779B9).to(tl.uint64)
    random53 = ((hi << 32) | lo) >> 11
    return _uniform64_from_random53(random53)


@triton.jit
def _log1p_neg_stable(value):
    # Preserve precision for the positive Gumbel tail without relying on a
    # backend-specific libdevice log1p. The degree-8 series has absolute error
    # below 6e-7 on [0, 0.25]; subtraction is well-conditioned elsewhere for
    # the part of the distribution that can win the argmax.
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial

    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, series, direct)


@triton.jit
def draft_logits_row(req_state_idx, row_mapping_ptr):
    """Row of a request in this rank's draft logits cache, or -1 if no row.

    `row_mapping_ptr` is None for a replicated cache, which is indexed by request
    state. Otherwise it is `DraftLogitsCache.row_mapping`.
    """
    row = req_state_idx
    if row_mapping_ptr is not None:
        row = tl.load(
            row_mapping_ptr + req_state_idx, mask=req_state_idx >= 0, other=-1
        )
    return row.to(tl.int64)


@triton.jit
def _markov_step_kernel(
    prev_tok_ptr,  # [rows_cap] the previous step's tokens (select kernel)
    input_ids_ptr,
    anchor_idx_ptr,  # [rows] step 0's previous token: input_ids[anchor_idx[r]]
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # markov_w2 [V, RANK]
    base_ptr,  # this step's base logits of row r at r * base_stride + v
    base_stride,
    cache_ptr,  # draft logits [rows, k, V]
    cache_stride0,
    cache_stride1,
    row_map_ptr,  # DraftLogitsCache.row_mapping or None
    idx_map_ptr,  # [rows, k] the row's request state index
    idx_stride,
    pos_ptr,  # [rows, k] the sampled token's position
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,  # [rows_cap, NB] this step's per-program maxima
    out_arg_ptr,
    noise_ptr,  # [rows_cap, k, V] FP32 ``_gumbel_log_arg32`` (``_markov_noise_kernel``)
    noise_stride0,
    noise_stride1,
    num_rows,
    vocab,
    NB,
    STEP: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,  # vocabulary entries a program owns (multiple of VT)
    VT: tl.constexpr,
    RB: tl.constexpr,  # rows a program holds (tensor-core M)
    USE_FP64: tl.constexpr,
    SALT: tl.constexpr,
    NOISE: tl.constexpr,  # read the precomputed noise instead of hashing
):
    # Row chunks of one vocabulary range run as neighbouring programs, so the
    # range's markov_w2 tiles come from L2 for all but the first.
    pid = tl.program_id(1)
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    # The previous token of each row: the anchor at step 0, else the select
    # launch's token of the previous step.
    if STEP == 0:
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    else:
        prev = tl.load(prev_tok_ptr + rows64, mask=rmask, other=0)
    k = tl.arange(0, RANK)
    # [RB, RANK] Markov embeddings of the previous tokens.
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
    )
    req = tl.load(idx_map_ptr + rows64 * idx_stride + STEP, mask=rmask, other=-1)
    req = req.to(tl.int64)
    valid = req >= 0
    crow = draft_logits_row(req, row_map_ptr)
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
    pos = tl.load(pos_ptr + rows64 * pos_stride + STEP, mask=rmask, other=1) - 1
    pos = pos.to(tl.int64) + SALT
    cmask = rmask & valid & (crow >= 0)

    best_val = tl.full([RB], float("-inf"), tl.float64 if USE_FP64 else tl.float32)
    best_idx = tl.zeros([RB], tl.int64)
    v0 = pid * VB
    for t in range(0, VB, VT):
        v = v0 + t + tl.arange(0, VT)
        vmask = v < vocab
        w = tl.load(
            w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vmask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        # The bias: one FP32 dot product per (row, token), rounded to the logits
        # dtype like the GEMV output; the add rounds once like a tensor add.
        acc = tl.dot(emb, tl.trans(w))
        bmask = rmask[:, None] & vmask[None, :]
        base = tl.load(
            base_ptr + rows64[:, None] * base_stride + v[None, :],
            mask=bmask,
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
        tl.store(
            cache_ptr
            + crow[:, None] * cache_stride0
            + STEP * cache_stride1
            + v[None, :],
            logits,
            mask=cmask[:, None] & vmask[None, :],
        )
        if NOISE:
            # ``_gumbel_key``'s FP32 path with the hash and the inner log read
            # back: the same operations, in the same kernel, from the outer log on.
            noisy = temp[:, None] != 0.0
            arg = tl.load(
                noise_ptr
                + rows64[:, None] * noise_stride0
                + STEP * noise_stride1
                + v[None, :],
                mask=bmask & noisy,
                other=1.0,
            )
            lf = logits.to(tl.float32)
            lf = tl.where(noisy, lf / temp[:, None], lf)
            x = tl.where(noisy, lf + -tl.log(arg), lf)
        else:
            x = _gumbel_key(
                logits.to(tl.float32),
                temp[:, None],
                seed[:, None],
                pos[:, None],
                v[None, :],
                USE_FP64,
            )
        x = tl.where(vmask[None, :], x, float("-inf"))
        bv, bi = tl.max(
            x, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        take = bv > best_val
        best_val = tl.where(take, bv, best_val)
        best_idx = tl.where(take, (v0 + t + bi).to(tl.int64), best_idx)
    tl.store(out_max_ptr + rows64 * NB + pid, best_val, mask=rmask)
    tl.store(out_arg_ptr + rows64 * NB + pid, best_idx, mask=rmask)


@triton.jit
def _markov_select_kernel(
    max_ptr,
    arg_ptr,
    prev_tok_ptr,
    tokens_ptr,
    tokens_stride,
    num_rows,
    NB,
    STEP: tl.constexpr,
    NB_POW2: tl.constexpr,
):
    # Row r's token of step STEP: the first of its largest per-program maxima.
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NB_POW2)
    m = tl.load(max_ptr + r * NB + j, mask=j < NB, other=float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    tok = tl.load(arg_ptr + r * NB + best)
    tl.store(prev_tok_ptr + r, tok)
    tl.store(tokens_ptr + r * tokens_stride + STEP, tok)

    return


# ===== host launcher（照搬 FusedMarkov.run 单步启动逻辑）=====
def _launch_markov_step(
    prev_tok,
    input_ids,
    anchor_idx,
    w1,
    w2,
    base3d,
    cache,
    row_map,
    idx_map,
    pos,
    temp,
    seeds,
    out_max,
    out_arg,
    noise,
    num_rows,
    vocab,
    nb,
    step,
    rank,
    vb,
    use_fp64,
    noise_on,
    rb=16,
):
    grid = (triton.cdiv(num_rows, rb), nb)
    base_step = base3d[:, step]
    if noise is None:
        noise_t = prev_tok
        noise_strides = (0, 0)
    else:
        noise_t = noise
        noise_strides = (noise.stride(0), noise.stride(1))
    _markov_step_kernel[grid](
        prev_tok,
        input_ids,
        anchor_idx,
        w1,
        w2,
        base_step,
        base3d.stride(0),
        cache,
        cache.stride(0),
        cache.stride(1),
        row_map,
        idx_map,
        idx_map.stride(0),
        pos,
        pos.stride(0),
        temp,
        seeds,
        out_max,
        out_arg,
        noise_t,
        *noise_strides,
        num_rows,
        vocab,
        nb,
        STEP=step,
        RANK=rank,
        VB=vb,
        VT=VT,
        RB=rb,
        USE_FP64=use_fp64,
        SALT=_DRAFT_NOISE_SALT,
        NOISE=noise_on,
        num_warps=4,
        num_stages=2,
    )


def _launch_select(out_max, out_arg, prev_tok, tokens, num_rows, nb, step):
    _markov_select_kernel[(num_rows,)](
        out_max,
        out_arg,
        prev_tok,
        tokens,
        tokens.stride(0),
        num_rows,
        nb,
        STEP=step,
        NB_POW2=triton.next_power_of_2(nb),
    )


# ===== PyTorch golden reference =====
# murmur3 / _log1p_neg_stable / _gumbel_key 的纯 torch（CPU int64/fp32）复现
def _rotl32(x, shift):
    return ((x << shift) | (x >> (32 - shift))) & 0xFFFFFFFF


def _mul32(a, b):
    lo = a & 0xFFFF
    hi = (a >> 16) & 0xFFFF
    return (lo * b + (((hi * b) & 0xFFFF) << 16)) & 0xFFFFFFFF


def _murmur_mix(h, key):
    key = _mul32(key, 0xCC9E2D51)
    key = _rotl32(key, 15)
    key = _mul32(key, 0x1B873593)
    h = h ^ key
    h = _rotl32(h, 13)
    return (_mul32(h, 5) + 0xE6546B64) & 0xFFFFFFFF


def _murmur_fmix32(h):
    h = h ^ (h >> 16)
    h = _mul32(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul32(h, 0xC2B2AE35)
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def _murmur_hash32(seed, pos, offset, domain=0):
    seed = seed.to(torch.int64)
    pos = pos.to(torch.int64)
    offset = offset.to(torch.int64)
    h = torch.full((), domain, dtype=torch.int64, device=seed.device)
    h = _murmur_mix(h, seed & 0xFFFFFFFF)
    h = _murmur_mix(h, (seed >> 32) & 0xFFFFFFFF)
    h = _murmur_mix(h, pos & 0xFFFFFFFF)
    h = _murmur_mix(h, offset & 0xFFFFFFFF)
    return _murmur_fmix32(h ^ 16)


def _g_murmur_uniform32(seed, pos, offset):
    random32 = _murmur_hash32(seed, pos, offset)
    hi16 = (random32 >> 16) & 0xFFFF
    lo16 = random32 & 0xFFFF
    return (
        hi16.float() * 1.52587890625e-05
        + (lo16.float() + 0.5) * 2.3283064365386963e-10
    )


def _g_murmur_uniform64(seed, pos, offset):
    lo = _murmur_hash32(seed, pos, offset)
    hi = _murmur_hash32(seed, pos, offset, domain=0x9E3779B9)
    random53 = (hi << 21) | (lo >> 11)
    uniform = (random53.double() + 0.5) * 1.1102230246251565e-16
    return torch.where(
        uniform == 1.0, uniform - 1.1102230246251565e-16, uniform
    )


def _g_log1p_neg_stable(value):
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial
    direct = torch.log(torch.clamp(1.0 - value, min=5.960464477539063e-08))
    return torch.where(value < 0.25, series, direct)


def _gumbel_key_golden(lf, temp, seed, pos, v, use_fp64):
    noisy = temp != 0.0
    lf = torch.where(noisy, lf / temp, lf)
    if use_fp64:
        lf = lf.double()
        u = _g_murmur_uniform64(seed, pos, v)
        g = -torch.log(-torch.log(u))
    else:
        u = _g_murmur_uniform32(seed, pos, v)
        g = -torch.log(-_g_log1p_neg_stable(u))
    return torch.where(noisy, lf + g, lf)


def _noise_arg_golden(seed, pos, v):
    u = _g_murmur_uniform32(seed, pos, v)
    return -_g_log1p_neg_stable(u)


def _case_spec():
    return [
        pytest.param(
            dict(
                num_rows=2,
                n_spec=1,
                vocab=96,
                rank=16,
                vb=64,
                step=0,
                use_fp64=False,
                noise_on=False,
                base_dtype=torch.bfloat16,
                row_map=None,
                cache_rows=2,
                idx_map=[[0], [1]],
                temps=[0.0, 1.1],
                seed=101,
            ),
            id="bf16_step0_vocab96_tail",
        ),
        pytest.param(
            dict(
                num_rows=3,
                n_spec=2,
                vocab=128,
                rank=32,
                vb=64,
                step=1,
                use_fp64=True,
                noise_on=False,
                base_dtype=torch.bfloat16,
                row_map=[2, 0, -1, 1],
                cache_rows=4,
                idx_map=[[0, 1], [2, 3], [-1, -1]],
                temps=[0.8, 0.0, 1.5, 0.9],
                seed=202,
            ),
            id="bf16_step1_fp64_rowmap",
        ),
        pytest.param(
            dict(
                num_rows=2,
                n_spec=2,
                vocab=96,
                rank=16,
                vb=64,
                step=0,
                use_fp64=False,
                noise_on=True,
                base_dtype=torch.bfloat16,
                row_map=None,
                cache_rows=2,
                idx_map=[[0], [1]],
                temps=[1.3, 0.7],
                seed=303,
            ),
            id="bf16_noise_precomputed_tail",
        ),
        pytest.param(
            dict(
                num_rows=1,
                n_spec=2,
                vocab=64,
                rank=64,
                vb=64,
                step=1,
                use_fp64=False,
                noise_on=False,
                base_dtype=torch.float32,
                row_map=None,
                cache_rows=1,
                idx_map=[[0], [0]],
                temps=[0.6],
                seed=404,
            ),
            id="fp32_step1_rank64_single",
        ),
    ]


def _build_case(conf):
    g = torch.Generator(device="cpu").manual_seed(conf["seed"])
    num_rows = conf["num_rows"]
    n_spec = conf["n_spec"]
    vocab = conf["vocab"]
    rank = conf["rank"]
    vb = conf["vb"]
    step = conf["step"]
    base_dtype = conf["base_dtype"]
    use_fp64 = conf["use_fp64"]
    noise_on = conf["noise_on"]
    num_req = len(conf["temps"])
    cache_rows = conf["cache_rows"]
    rows_cap = num_rows + 1
    nb = triton.cdiv(vocab, vb)
    sentinel = -1024.0

    w1 = (torch.randn(vocab, rank, generator=g) * 0.5).to(torch.bfloat16)
    w2 = (torch.randn(vocab, rank, generator=g) * 0.5).to(torch.bfloat16)
    input_ids = torch.randint(0, vocab, (8,), generator=g, dtype=torch.int32)
    anchor_idx = torch.tensor([i % 8 for i in range(num_rows)], dtype=torch.int32)
    prev_tok = torch.randint(0, vocab, (rows_cap,), generator=g, dtype=torch.int64)
    idx_map = torch.tensor(conf["idx_map"], dtype=torch.int32)
    pos = torch.randint(1, 64, (num_rows, n_spec), generator=g, dtype=torch.int32)
    temp = torch.tensor(conf["temps"], dtype=torch.float32)
    seeds = torch.randint(1, 1 << 40, (num_req,), generator=g, dtype=torch.int64)
    base = (torch.randn(rows_cap, n_spec, vocab, generator=g) * 2.0).to(base_dtype)
    cache = torch.full((cache_rows, n_spec, vocab), sentinel, dtype=base_dtype)
    row_map = (
        None
        if conf["row_map"] is None
        else torch.tensor(conf["row_map"], dtype=torch.int32)
    )
    out_dtype = torch.float64 if use_fp64 else torch.float32
    out_max = torch.full((rows_cap, nb), -12345.0, dtype=out_dtype)
    out_arg = torch.zeros((rows_cap, nb), dtype=torch.int64)
    tokens = torch.full((rows_cap, n_spec), -1, dtype=torch.int64)

    # ---- golden: precomputed noise arg（NOISE=True 时的 _gumbel_log_arg32） ----
    noise = None
    if noise_on:
        noise = torch.empty((rows_cap, n_spec, vocab), dtype=torch.float32)
        v = torch.arange(vocab, dtype=torch.int64)[None, :]
        for r in range(num_rows):
            for s in range(n_spec):
                req = int(idx_map[r, s])
                valid = req >= 0
                seed_v = int(seeds[req]) if valid else 0
                seed = torch.tensor(seed_v ^ (s << 32), dtype=torch.int64)
                p = torch.tensor(
                    int(pos[r, s]) - 1 + _DRAFT_NOISE_SALT, dtype=torch.int64
                )
                noise[r, s] = _noise_arg_golden(seed, p, v)[0]

    # ---- golden: logits / cache / per-program max & arg / token ----
    w2_f = w2.float()
    v_all = torch.arange(vocab, dtype=torch.int64)[None, :]
    gold_cache = {}
    gold_max = torch.full((num_rows, nb), float("-inf"), dtype=torch.float64)
    gold_arg = torch.zeros((num_rows, nb), dtype=torch.int64)
    gold_keys = torch.empty((num_rows, vocab), dtype=torch.float64)
    for r in range(num_rows):
        if step == 0:
            prev = int(input_ids[int(anchor_idx[r])])
        else:
            prev = int(prev_tok[r])
        emb = w1[prev].float()
        acc = emb @ w2_f.T  # [vocab] FP32
        base_row = base[r, step, :vocab].float()
        acc_dt = acc.to(base_dtype).float()
        logits_dt = (base_row + acc_dt).to(base_dtype)
        lf = logits_dt.float()

        if row_map is None:
            crow = int(idx_map[r, step])
        else:
            crow = int(row_map[int(idx_map[r, step])]) if int(idx_map[r, step]) >= 0 else -1
        if int(idx_map[r, step]) >= 0 and crow >= 0:
            gold_cache[crow] = logits_dt

        req = int(idx_map[r, step])
        valid = req >= 0
        t = float(temp[req]) if valid else 0.0
        seed_v = int(seeds[req]) if valid else 0
        seed_t = torch.tensor(seed_v ^ (step << 32), dtype=torch.int64)
        pos_t = torch.tensor(
            int(pos[r, step]) - 1 + _DRAFT_NOISE_SALT, dtype=torch.int64
        )
        temp_t = torch.tensor([[t]], dtype=torch.float32)
        if noise is not None:
            noisy = temp_t != 0.0
            lf_t = lf[None, :]
            lf_t = torch.where(noisy, lf_t / temp_t, lf_t)
            arg = noise[r, step][None, :]
            x = torch.where(noisy, lf_t + -torch.log(arg), lf_t)
            keys = x[0]
        else:
            keys = _gumbel_key_golden(
                lf[None, :], temp_t, seed_t, pos_t, v_all, use_fp64
            )[0]
        if use_fp64:
            keys_g = keys.double()
        else:
            keys_g = keys.float().double()
        gold_keys[r] = keys_g
        for p in range(nb):
            lo = p * vb
            hi = min((p + 1) * vb, vocab)
            seg = keys_g[lo:hi]
            best_val = torch.max(seg)
            best_i = int(torch.argmax(seg))
            gold_max[r, p] = float(best_val)
            gold_arg[r, p] = lo + best_i

    # ---- move to device & launch ----
    dev = torch.device(DEVICE)
    w1_d = w1.to(dev)
    w2_d = w2.to(dev)
    input_ids_d = input_ids.to(dev)
    anchor_idx_d = anchor_idx.to(dev)
    prev_tok_d = prev_tok.to(dev)
    idx_map_d = idx_map.to(dev)
    pos_d = pos.to(dev)
    temp_d = temp.to(dev)
    seeds_d = seeds.to(dev)
    base_d = base.to(dev)
    cache_d = cache.to(dev)
    row_map_d = None if row_map is None else row_map.to(dev)
    out_max_d = out_max.to(dev)
    out_arg_d = out_arg.to(dev)
    tokens_d = tokens.to(dev)
    noise_d = None if noise is None else noise.to(dev)

    _launch_markov_step(
        prev_tok_d,
        input_ids_d,
        anchor_idx_d,
        w1_d,
        w2_d,
        base_d,
        cache_d,
        row_map_d,
        idx_map_d,
        pos_d,
        temp_d,
        seeds_d,
        out_max_d,
        out_arg_d,
        noise_d,
        num_rows,
        vocab,
        nb,
        step,
        rank,
        vb,
        use_fp64,
        noise_on,
    )
    _launch_select(out_max_d, out_arg_d, prev_tok_d, tokens_d, num_rows, nb, step)
    torch.cuda.synchronize()

    out_max = out_max_d.cpu()
    out_arg = out_arg_d.cpu()
    tokens = tokens_d.cpu()
    prev_tok_after = prev_tok_d.cpu()
    cache = cache_d.cpu()
    return dict(
        num_rows=num_rows,
        n_spec=n_spec,
        vocab=vocab,
        nb=nb,
        vb=vb,
        step=step,
        base_dtype=base_dtype,
        use_fp64=use_fp64,
        sentinel=sentinel,
        cache_rows=cache_rows,
        out_max=out_max,
        out_arg=out_arg,
        tokens=tokens,
        prev_tok_after=prev_tok_after,
        cache=cache,
        gold_cache=gold_cache,
        gold_max=gold_max,
        gold_arg=gold_arg,
        gold_keys=gold_keys,
    )


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize("conf", _case_spec())
def test_markov_step_kernel(conf):
    res = _build_case(conf)
    num_rows = res["num_rows"]
    vocab = res["vocab"]
    nb = res["nb"]
    vb = res["vb"]
    step = res["step"]
    row_map = conf["row_map"]
    idx_map = torch.tensor(conf["idx_map"], dtype=torch.int32)
    base_bf16 = res["base_dtype"] == torch.bfloat16
    is_fp64 = res["use_fp64"]

    cache_atol = 3e-2 if base_bf16 else 1e-4
    cache_rtol = 2e-2 if base_bf16 else 1e-4
    max_atol = 1e-1 if base_bf16 else 1e-3
    max_rtol = 2e-2 if base_bf16 else 1e-3
    sel_tol = 1e-1 if base_bf16 else 1e-3

    gold_max = res["gold_max"].to(res["out_max"].dtype)

    # (1) out_max / out_arg shape, dtype, padding rows untouched
    out_max = res["out_max"]
    out_arg = res["out_arg"]
    assert out_max.shape == (num_rows + 1, nb)
    assert out_arg.shape == (num_rows + 1, nb)
    assert out_arg.dtype == torch.int64
    assert out_max.dtype == (torch.float64 if is_fp64 else torch.float32)
    assert torch.isfinite(out_max[:num_rows]).all()
    assert torch.all(out_max[num_rows:] == torch.tensor(-12345.0, dtype=out_max.dtype))
    assert torch.all(out_arg[num_rows:] == 0)

    # (2) per-program maxima match golden
    torch.testing.assert_close(
        out_max[:num_rows],
        gold_max[:num_rows],
        rtol=max_rtol,
        atol=max_atol,
        equal_nan=False,
    )

    # (3) out_arg 落在本 program 的合法区间，且其 golden key 接近区间最大 key
    gold_keys = res["gold_keys"]
    for r in range(num_rows):
        for p in range(nb):
            lo = p * vb
            hi = min((p + 1) * vb, vocab)
            idx = int(out_arg[r, p])
            assert lo <= idx < hi, f"row {r} prog {p}: arg {idx} not in [{lo}, {hi})"
            gk = float(gold_keys[r, idx])
            assert gk >= float(res["gold_max"][r, p]) - sel_tol, (
                f"row {r} prog {p}: golden key of selected token {idx} "
                f"({gk}) below golden max ({float(res['gold_max'][r, p])})"
            )

    # (4) select kernel: 每个 row 的 token == golden 全局 argmax（容差内）
    tokens = res["tokens"]
    assert tokens[:num_rows, step].tolist() == res["prev_tok_after"][:num_rows].tolist()
    for r in range(num_rows):
        tok = int(tokens[r, step])
        assert 0 <= tok < vocab
        gk = float(gold_keys[r, tok])
        gmax = float(torch.max(gold_keys[r]))
        assert gk >= gmax - sel_tol, (
            f"row {r}: selected token {tok} golden key {gk} < global max {gmax}"
        )
    assert torch.all(tokens[num_rows:] == -1)

    # (5) draft logits cache：写到的行与 golden 一致，其余位置保持哨兵
    cache = res["cache"]
    sentinel_t = torch.tensor(res["sentinel"], dtype=cache.dtype)
    for crow in range(res["cache_rows"]):
        if crow in res["gold_cache"]:
            torch.testing.assert_close(
                cache[crow, step, :vocab],
                res["gold_cache"][crow],
                rtol=cache_rtol,
                atol=cache_atol,
                equal_nan=False,
            )
        else:
            assert torch.all(cache[crow, step, :vocab] == sentinel_t), (
                f"cache row {crow} should have stayed untouched"
            )
        for s in range(res["n_spec"]):
            if s != step:
                assert torch.all(cache[crow, s, :vocab] == sentinel_t), (
                    f"cache row {crow} step {s} should have stayed untouched"
                )
    # row_map 下 crow=-1 的请求不应写 cache
    if row_map is not None:
        mapped = set(res["gold_cache"].keys())
        for r in range(num_rows):
            req = int(idx_map[r, step])
            if req >= 0 and int(row_map[req]) < 0:
                assert req not in mapped


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
