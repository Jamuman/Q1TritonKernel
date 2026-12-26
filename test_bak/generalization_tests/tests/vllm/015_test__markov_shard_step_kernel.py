# SPDX-License-Identifier: Apache-2.0
"""_markov_shard_step_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/specialized_decode/drafter/markov.py#L585
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/specialized_decode/drafter/markov.py#L585 (commit 59e27f2)
Semantics: 词表分片版的 Markov 单步转移。每个 TP rank 只持有 markov_w2 的一段
  [voff, voff + vs)（本地行 [vs, RANK]）与本地 base logits [rows, k, vs]。
  program 负责 [VB] 个本地词表项与 [RB] 行：`acc = tl.dot(w1[prev], w2_local.T)`
  （FP32 累加）→ 舍入到 base dtype → `_add_rn` 加 base logits → 舍入回该 dtype
  写入本地 out logits `[row, STEP, v]`；Gumbel key 用 FP32 路径（`USE_FP64`
  在分片路径固定为 False），hash 的 token id 为全局 id `v + voff`（NOISE=False）
  或读取预先算好的 `noise[row, STEP, v]`（NOISE=True，其内已用全局 id 做 hash）；
  每个 program 输出本地区间最大 key 与该最大对应的**全局** token id
  （`voff + v0 + t + bi`）到 `out_max`/`out_arg`。
Generalization: 覆盖 STEP=0/1、voff 非零（分片偏移）、vs 非 VT 整数倍尾部、
  VB=128（VT=64 的多 tile 循环）/VB=64、RANK=16/32、base dtype bf16/fp32、
  temp 含 0 与非 0、无效请求行（idx=-1 → temp=0/seed=0 但该行仍写 out）、
  NOISE=True/False、以及 rows 少于 RB=16 的行 mask。
Device: cuda（kernel 使用 PTX 内联汇编 add.rn.f32，仅 CUDA GPU；无 CUDA 时 skip）
Notes:
  - 上游无 autotune；照搬 `ShardedMarkov.run` 的单步启动参数（RB=16, VT=64,
    num_warps=4, num_stages=2），仅缩小 VB 以适配小词表；未改变数学语义。
  - 分片路径只把 out_arg 写回本 rank，_markov_local_select_kernel /
    _markov_global_select_kernel / _markov_cache_scatter_kernel 属于额外的
    跨 rank 选择/回写阶段，不在本用例范围内，因此只校验本 kernel 的输出。
  - golden 用 torch 复现 murmur3_uniform32 / `_log1p_neg_stable` / Gumbel key /
    FP32 dot + 舍入；tl.dot 与 torch matmul 求和顺序不同可能导致 bf16 logits
    差 1 ulp，故 bf16 变体 out 比较 rtol=2e-2/atol=3e-2、out_max 比较
    rtol=2e-2/atol=1e-1；fp32 变体分别用 1e-4 与 1e-3。out_arg 用“其 golden
    key 不低于该 program golden 最大 key 减容差（bf16 0.1 / fp32 1e-3）”判定。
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
def _markov_shard_step_kernel(
    prev_tok_ptr,
    input_ids_ptr,
    anchor_idx_ptr,
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # this rank's markov_w2 rows [V / TP, RANK]
    base_ptr,  # this step's local base logits of row r at r * base_stride + v
    base_stride,
    out_ptr,  # local final logits [rows, k, V / TP]
    out_stride0,
    out_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,
    out_arg_ptr,
    noise_ptr,  # [rows_cap, k, V / TP] FP32 (``_markov_noise_shard_kernel``)
    noise_stride0,
    noise_stride1,
    num_rows,
    vocab,  # the range's length
    NB,
    voff,  # the range's first token id
    STEP: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    SALT: tl.constexpr,
    NOISE: tl.constexpr,
):
    # ``_markov_step_kernel`` (FP32 keys) over the rank's range: the same bias, add,
    # rounding and key per token; the logits go to the local buffer (gathered into
    # the cache after the last step) and the maxima carry global token ids.
    pid = tl.program_id(1)
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    if STEP == 0:
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    else:
        prev = tl.load(prev_tok_ptr + rows64, mask=rmask, other=0)
    k = tl.arange(0, RANK)
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
    )
    req = tl.load(idx_map_ptr + rows64 * idx_stride + STEP, mask=rmask, other=-1)
    req = req.to(tl.int64)
    valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
    pos = tl.load(pos_ptr + rows64 * pos_stride + STEP, mask=rmask, other=1) - 1
    pos = pos.to(tl.int64) + SALT

    best_val = tl.full([RB], float("-inf"), tl.float32)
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
            out_ptr + rows64[:, None] * out_stride0 + STEP * out_stride1 + v[None, :],
            logits,
            mask=bmask,
        )
        if NOISE:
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
                (v + voff)[None, :],
                False,
            )
        x = tl.where(vmask[None, :], x, float("-inf"))
        bv, bi = tl.max(
            x, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        take = bv > best_val
        best_val = tl.where(take, bv, best_val)
        best_idx = tl.where(take, (voff + v0 + t + bi).to(tl.int64), best_idx)
    tl.store(out_max_ptr + rows64 * NB + pid, best_val, mask=rmask)
    tl.store(out_arg_ptr + rows64 * NB + pid, best_idx, mask=rmask)


# ===== host launcher（照搬 ShardedMarkov.run 单步启动逻辑）=====
def _launch_shard_step(
    prev_tok,
    input_ids,
    anchor_idx,
    w1,
    w2_local,
    base3d,
    out,
    idx_map,
    pos,
    temp,
    seeds,
    out_max,
    out_arg,
    noise,
    num_rows,
    vs,
    nb,
    voff,
    step,
    rank,
    vb,
    rb=16,
):
    grid = (triton.cdiv(num_rows, rb), nb)
    base_step = base3d[:, step]
    if noise is None:
        noise_t = prev_tok
        ns = (0, 0)
    else:
        noise_t = noise
        ns = (noise.stride(0), noise.stride(1))
    _markov_shard_step_kernel[grid](
        prev_tok,
        input_ids,
        anchor_idx,
        w1,
        w2_local,
        base_step,
        base3d.stride(0),
        out,
        out.stride(0),
        out.stride(1),
        idx_map,
        idx_map.stride(0),
        pos,
        pos.stride(0),
        temp,
        seeds,
        out_max,
        out_arg,
        noise_t,
        *ns,
        num_rows,
        vs,
        nb,
        voff,
        STEP=step,
        RANK=rank,
        VB=vb,
        VT=VT,
        RB=rb,
        SALT=_DRAFT_NOISE_SALT,
        NOISE=noise is not None,
        num_warps=4,
        num_stages=2,
    )


# ===== PyTorch golden reference =====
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


def _gumbel_key_golden_fp32(lf, temp, seed, pos, v):
    noisy = temp != 0.0
    lf = torch.where(noisy, lf / temp, lf)
    u = _g_murmur_uniform32(seed, pos, v)
    g = -torch.log(-_g_log1p_neg_stable(u))
    return torch.where(noisy, lf + g, lf)


def _case_spec():
    return [
        pytest.param(
            dict(
                num_rows=2,
                n_spec=1,
                vs=160,
                voff=0,
                vb=128,
                rank=16,
                step=0,
                noise_on=False,
                base_dtype=torch.bfloat16,
                idx_map=[[0], [1]],
                temps=[0.0, 1.2],
                seed=111,
            ),
            id="bf16_step0_vb128_multitile_tail",
        ),
        pytest.param(
            dict(
                num_rows=3,
                n_spec=2,
                vs=96,
                voff=128,
                vb=64,
                rank=32,
                step=1,
                noise_on=False,
                base_dtype=torch.bfloat16,
                idx_map=[[0, 1], [2, 3], [-1, -1]],
                temps=[0.9, 0.0, 1.4, 0.8],
                seed=222,
            ),
            id="bf16_step1_voff128_tail_invalidrow",
        ),
        pytest.param(
            dict(
                num_rows=2,
                n_spec=2,
                vs=96,
                voff=64,
                vb=64,
                rank=16,
                step=0,
                noise_on=True,
                base_dtype=torch.bfloat16,
                idx_map=[[0], [1]],
                temps=[1.3, 0.7],
                seed=333,
            ),
            id="bf16_noise_precomputed_voff64",
        ),
        pytest.param(
            dict(
                num_rows=1,
                n_spec=2,
                vs=64,
                voff=0,
                vb=64,
                rank=16,
                step=1,
                noise_on=False,
                base_dtype=torch.float32,
                idx_map=[[0], [0]],
                temps=[0.5],
                seed=444,
            ),
            id="fp32_step1_single",
        ),
    ]


def _build_case(conf):
    g = torch.Generator(device="cpu").manual_seed(conf["seed"])
    num_rows = conf["num_rows"]
    n_spec = conf["n_spec"]
    vs = conf["vs"]
    voff = conf["voff"]
    vb = conf["vb"]
    rank = conf["rank"]
    step = conf["step"]
    base_dtype = conf["base_dtype"]
    noise_on = conf["noise_on"]
    num_req = len(conf["temps"])
    rows_cap = num_rows + 1
    nb = triton.cdiv(vs, vb)
    sentinel = -1024.0
    # w1 的行数（上一 token 的词表范围）只要覆盖测试用到的 token id 即可
    w1_rows = max(voff + vs, 192)

    w1 = (torch.randn(w1_rows, rank, generator=g) * 0.5).to(torch.bfloat16)
    w2_local = (torch.randn(vs, rank, generator=g) * 0.5).to(torch.bfloat16)
    input_ids = torch.randint(0, w1_rows, (8,), generator=g, dtype=torch.int32)
    anchor_idx = torch.tensor([i % 8 for i in range(num_rows)], dtype=torch.int32)
    prev_tok = torch.randint(0, w1_rows, (rows_cap,), generator=g, dtype=torch.int64)
    idx_map = torch.tensor(conf["idx_map"], dtype=torch.int32)
    pos = torch.randint(1, 64, (num_rows, n_spec), generator=g, dtype=torch.int32)
    temp = torch.tensor(conf["temps"], dtype=torch.float32)
    seeds = torch.randint(1, 1 << 40, (num_req,), generator=g, dtype=torch.int64)
    base = (torch.randn(rows_cap, n_spec, vs, generator=g) * 2.0).to(base_dtype)
    out = torch.full((rows_cap, n_spec, vs), sentinel, dtype=base_dtype)
    out_max = torch.full((rows_cap, nb), -12345.0, dtype=torch.float32)
    out_arg = torch.zeros((rows_cap, nb), dtype=torch.int64)

    # ---- golden: precomputed noise arg（用全局 token id 做 hash） ----
    noise = None
    if noise_on:
        noise = torch.empty((rows_cap, n_spec, vs), dtype=torch.float32)
        v_global = (torch.arange(vs, dtype=torch.int64) + voff)[None, :]
        for r in range(num_rows):
            for s in range(n_spec):
                req = int(idx_map[r, s])
                valid = req >= 0
                seed_v = int(seeds[req]) if valid else 0
                seed_t = torch.tensor(seed_v ^ (s << 32), dtype=torch.int64)
                p = torch.tensor(
                    int(pos[r, s]) - 1 + _DRAFT_NOISE_SALT, dtype=torch.int64
                )
                u = _g_murmur_uniform32(seed_t, p, v_global)
                noise[r, s] = (-_g_log1p_neg_stable(u))[0]

    # ---- golden: local logits / out / per-program max & global arg ----
    w2_f = w2_local.float()
    v_local = torch.arange(vs, dtype=torch.int64)[None, :]
    v_global = (v_local + voff)
    gold_out = torch.full((num_rows, vs), sentinel, dtype=base_dtype)
    gold_max = torch.full((num_rows, nb), float("-inf"), dtype=torch.float32)
    gold_arg = torch.zeros((num_rows, nb), dtype=torch.int64)
    gold_keys = torch.empty((num_rows, vs), dtype=torch.float32)
    for r in range(num_rows):
        if step == 0:
            prev = int(input_ids[int(anchor_idx[r])])
        else:
            prev = int(prev_tok[r])
        emb = w1[prev].float()
        acc = emb @ w2_f.T  # [vs] FP32
        base_row = base[r, step, :vs].float()
        acc_dt = acc.to(base_dtype).float()
        logits_dt = (base_row + acc_dt).to(base_dtype)
        lf = logits_dt.float()
        gold_out[r] = logits_dt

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
            keys = _gumbel_key_golden_fp32(
                lf[None, :], temp_t, seed_t, pos_t, v_global
            )[0]
        gold_keys[r] = keys
        for p in range(nb):
            lo = p * vb
            hi = min((p + 1) * vb, vs)
            seg = keys[lo:hi]
            best_val = torch.max(seg)
            best_i = int(torch.argmax(seg))
            gold_max[r, p] = float(best_val)
            gold_arg[r, p] = voff + lo + best_i

    dev = torch.device(DEVICE)
    w1_d = w1.to(dev)
    w2_d = w2_local.to(dev)
    input_ids_d = input_ids.to(dev)
    anchor_idx_d = anchor_idx.to(dev)
    prev_tok_d = prev_tok.to(dev)
    idx_map_d = idx_map.to(dev)
    pos_d = pos.to(dev)
    temp_d = temp.to(dev)
    seeds_d = seeds.to(dev)
    base_d = base.to(dev)
    out_d = out.to(dev)
    out_max_d = out_max.to(dev)
    out_arg_d = out_arg.to(dev)
    noise_d = None if noise is None else noise.to(dev)

    _launch_shard_step(
        prev_tok_d,
        input_ids_d,
        anchor_idx_d,
        w1_d,
        w2_d,
        base_d,
        out_d,
        idx_map_d,
        pos_d,
        temp_d,
        seeds_d,
        out_max_d,
        out_arg_d,
        noise_d,
        num_rows,
        vs,
        nb,
        voff,
        step,
        rank,
        vb,
    )
    torch.cuda.synchronize()

    return dict(
        num_rows=num_rows,
        n_spec=n_spec,
        vs=vs,
        voff=voff,
        nb=nb,
        vb=vb,
        step=step,
        base_dtype=base_dtype,
        sentinel=sentinel,
        out=out_d.cpu(),
        out_max=out_max_d.cpu(),
        out_arg=out_arg_d.cpu(),
        gold_out=gold_out,
        gold_max=gold_max,
        gold_keys=gold_keys,
    )


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize("conf", _case_spec())
def test_markov_shard_step_kernel(conf):
    res = _build_case(conf)
    num_rows = res["num_rows"]
    vs = res["vs"]
    voff = res["voff"]
    nb = res["nb"]
    vb = res["vb"]
    step = res["step"]
    base_bf16 = res["base_dtype"] == torch.bfloat16

    out_atol = 3e-2 if base_bf16 else 1e-4
    out_rtol = 2e-2 if base_bf16 else 1e-4
    max_atol = 1e-1 if base_bf16 else 1e-3
    max_rtol = 2e-2 if base_bf16 else 1e-3
    sel_tol = 1e-1 if base_bf16 else 1e-3

    out = res["out"]
    out_max = res["out_max"]
    out_arg = res["out_arg"]
    gold_keys = res["gold_keys"]

    # (1) 形状 / dtype / 填充行未写
    assert out.shape == (num_rows + 1, res["n_spec"], vs)
    assert out_max.shape == (num_rows + 1, nb)
    assert out_arg.shape == (num_rows + 1, nb)
    assert out_max.dtype == torch.float32
    assert out_arg.dtype == torch.int64
    assert torch.isfinite(out_max[:num_rows]).all()
    assert torch.all(out_max[num_rows:] == torch.tensor(-12345.0, dtype=torch.float32))
    assert torch.all(out_arg[num_rows:] == 0)

    # (2) 本地 logits（out）与 golden 一致；其它 step 与填充行保持哨兵
    sentinel_t = torch.tensor(res["sentinel"], dtype=out.dtype)
    torch.testing.assert_close(
        out[:num_rows, step, :vs],
        res["gold_out"],
        rtol=out_rtol,
        atol=out_atol,
        equal_nan=False,
    )
    for s in range(res["n_spec"]):
        if s != step:
            assert torch.all(out[:num_rows, s, :vs] == sentinel_t)
    assert torch.all(out[num_rows:, :, :vs] == sentinel_t)

    # (3) 每 program 最大 key 与 golden 一致
    torch.testing.assert_close(
        out_max[:num_rows],
        res["gold_max"],
        rtol=max_rtol,
        atol=max_atol,
        equal_nan=False,
    )

    # (4) out_arg 为全局 token id，位于 [voff+p*VB, voff+min((p+1)*VB, vs))，
    #     且其 golden key 不低于该 program 的 golden 最大 key（容差内）
    for r in range(num_rows):
        for p in range(nb):
            lo = voff + p * vb
            hi = voff + min((p + 1) * vb, vs)
            idx = int(out_arg[r, p])
            assert lo <= idx < hi, f"row {r} prog {p}: arg {idx} not in [{lo}, {hi})"
            local = idx - voff
            gk = float(gold_keys[r, local])
            assert gk >= float(res["gold_max"][r, p]) - sel_tol, (
                f"row {r} prog {p}: golden key of selected token {idx} ({gk}) "
                f"below golden max ({float(res['gold_max'][r, p])})"
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
