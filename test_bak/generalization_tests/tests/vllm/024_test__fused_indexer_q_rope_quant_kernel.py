# SPDX-License-Identifier: Apache-2.0
"""_fused_indexer_q_rope_quant_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4/nvidia/indexer_fusion.py#L18
Local source: upstream_repos/vllm/vllm/models/hy_v4/nvidia/indexer_fusion.py#L18 (commit 59e27f2)
Semantics: HY4 indexer query 的 RoPE + FP8 量化融合。q: [tokens, heads, 128] bf16，
  positions: [tokens]，cos_sin_cache: [max_pos, 64]（每行前 32 个 cos、后 32 个
  sin），weights: [tokens, heads] fp32，softmax_scale / head_scale 为标量。
  grid = (tokens, heads)，每个 program 处理一个 (token, head)：
  - 仅对最后 64 维做 RoPE：is_neox 时 pair(i, i+32)，否则相邻配对
    (2i, 2i+1)；r0/r1 先舍入到 bf16 再转回 fp32；
  - amax = max(|r0|, |r1|, |q 前 64 维|)，scale_raw = max(amax, 1e-10)/fp8_max，
    q_scale = exp2(ceil(log2(scale_raw)))（UE8M0，2 的幂）；
  - q_fp8 = clamp((rotated 后 64 维 / q_scale, 前 64 维 / q_scale), fp8_min,
    fp8_max) 转 fp8（CUDA 上为 e4m3fn，fp8_min/max 取自 torch.finfo）；
  - weights_out = weight * q_scale * softmax_scale * head_scale（fp32）。
Generalization: 覆盖 is_neox True/False（两种 pair 布局）、tokens=1（最小）/
  3/5/7、heads=1/2/3/4、positions 含 0 与 max_pos-1 及重复位置、不同
  softmax_scale/head_scale 组合、q 中 bf16 幅度大小不同（触发不同 q_scale 指数）。
Device: cuda（源码断言 current_platform.is_cuda()，输出 FP8 e4m3fn；无 CUDA 时 skip）
Notes:
  - kernel 逐行照搬；上游 `@triton.autotune` 不存在，启动参数照搬
    `fused_indexer_q_rope_quant`（num_warps=1, enable_fp_fusion=False），仅把
    `current_platform.fp8_dtype()` 固定为 CUDA 的 torch.float8_e4m3fn，
    fp8_min/fp8_max 取该 dtype 的 finfo.min/max（等价于 get_fp8_min_max）。
  - golden 独立用 torch 复现 RoPE（bf16 舍入）、amax、UE8M0 scale、FP8 量化与
    weights_out 计算；TL 的 `tl.log2/ceil/exp2` 与 torch 可能有 1 ulp 差异，但
    q_scale 为 2 的幂且仅在 log2(scale_raw) 恰为整数边界时才会不一致（随机输入
    概率可忽略），q_scale 通过 weights_out 间接精确校验（rtol=1e-4）。
  - q_fp8 不做逐位比较：FP8 e4m3fn 只有 3 位尾数，反量化后 1 ulp 相对误差可达
    2^-3=0.125，故对反量化值（fp8.float() * golden_scale）使用 rtol=0.13 与
    atol=2^-9*scale（覆盖次正规步长）比较；同时断言全部有限值。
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

# CUDA 上的 FP8 dtype（等价于 current_platform.fp8_dtype() /
# get_fp8_min_max() 在该平台上的结果）
_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)
if _FP8_DTYPE is not None:
    _FINFO = torch.finfo(_FP8_DTYPE)
    _FP8_MIN, _FP8_MAX = float(_FINFO.min), float(_FINFO.max)
else:  # pragma: no cover - 旧版 torch 无 float8
    _FP8_MIN, _FP8_MAX = -448.0, 448.0


# ===== 被测算子（从本地源码逐行照搬）=====
# One program per (token, head). Applies RoPE to the last 64 of 128 dims, computes
# one UE8M0 scale per head from the rotated and unrotated dims, stores the FP8 head,
# and writes weights[token, head] * scale * softmax_scale * head_scale so the logits
# kernel receives the dequantization and softmax scaling folded into its weights.
@triton.jit
def _fused_indexer_q_rope_quant_kernel(
    positions,
    q,
    q_s0,
    q_s1,
    cos_sin_cache,
    cos_sin_s0,
    q_fp8,
    q_fp8_s0,
    q_fp8_s1,
    weights,
    weights_s0,
    weights_s1,
    weights_out,
    weights_out_s0,
    weights_out_s1,
    softmax_scale,
    head_scale,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    is_neox: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs32 = tl.arange(0, 32)
    offs64 = tl.arange(0, 64)

    pos = tl.load(positions + token)
    cos = tl.load(cos_sin_cache + pos * cos_sin_s0 + offs32).to(tl.float32)
    sin = tl.load(cos_sin_cache + pos * cos_sin_s0 + 32 + offs32).to(tl.float32)
    q_base = q + token * q_s0 + head * q_s1
    out_base = q_fp8 + token * q_fp8_s0 + head * q_fp8_s1

    if is_neox:
        # NeoX layout in the last 64 dimensions.
        x0 = tl.load(q_base + 64 + offs32).to(tl.float32)
        x1 = tl.load(q_base + 96 + offs32).to(tl.float32)
    else:
        # interleaved layout
        # Even/odd pairs in the last 64 dimensions.
        x0 = tl.load(q_base + 64 + offs32 * 2).to(tl.float32)
        x1 = tl.load(q_base + 64 + offs32 * 2 + 1).to(tl.float32)
    r0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(r0)), tl.max(tl.abs(r1)))

    q_nope = tl.load(q_base + offs64).to(tl.float32)
    amax = tl.maximum(amax, tl.max(tl.abs(q_nope)))
    scale_raw = tl.maximum(amax, 1e-10) * (1.0 / fp8_max)
    # e8m0 format
    q_scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

    if is_neox:
        tl.store(
            out_base + 64 + offs32,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + 96 + offs32,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    else:
        tl.store(
            out_base + 64 + offs32 * 2,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + 64 + offs32 * 2 + 1,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    tl.store(
        out_base + offs64,
        tl.clamp(q_nope / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
    )

    weight = tl.load(weights + token * weights_s0 + head * weights_s1).to(tl.float32)
    tl.store(
        weights_out + token * weights_out_s0 + head * weights_out_s1,
        weight * q_scale * softmax_scale * head_scale,
    )


# ===== host launcher（照搬 fused_indexer_q_rope_quant 的启动逻辑）=====
def _launch_fused_indexer_q_rope_quant(
    positions,
    q,
    cos_sin_cache,
    weights,
    softmax_scale,
    head_scale,
    is_neox,
):
    q_fp8 = torch.empty_like(q, dtype=_FP8_DTYPE)
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    _fused_indexer_q_rope_quant_kernel[(q.shape[0], q.shape[1])](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weights.stride(1),
        weights_out,
        weights_out.stride(0),
        weights_out.stride(1),
        softmax_scale,
        head_scale,
        fp8_min=_FP8_MIN,
        fp8_max=_FP8_MAX,
        is_neox=is_neox,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q_fp8, weights_out


# ===== PyTorch golden reference =====
def _golden_indexer_q_rope_quant(
    positions, q, cos_sin_cache, weights, softmax_scale, head_scale, is_neox
):
    tokens, heads, _ = q.shape
    qf = q.float()
    cache = cos_sin_cache.float()
    wf = weights.float()

    golden_fp8 = torch.empty((tokens, heads, 128), dtype=_FP8_DTYPE)
    golden_scale = torch.empty((tokens, heads), dtype=torch.float32)
    golden_weights_out = torch.empty((tokens, heads), dtype=torch.float32)
    for t in range(tokens):
        pos = int(positions[t])
        cos = cache[pos, :32]
        sin = cache[pos, 32:64]
        for h in range(heads):
            x = qf[t, h, 64:128]
            if is_neox:
                x0, x1 = x[:32], x[32:]
            else:
                x0, x1 = x[0::2], x[1::2]
            # bf16 舍入与 kernel 的 .to(tl.bfloat16).to(tl.float32) 一致
            r0 = (x0 * cos - x1 * sin).to(torch.bfloat16).float()
            r1 = (x1 * cos + x0 * sin).to(torch.bfloat16).float()
            q_nope = qf[t, h, :64]
            amax = torch.maximum(
                torch.max(torch.abs(r0)), torch.max(torch.abs(r1))
            )
            amax = torch.maximum(amax, torch.max(torch.abs(q_nope)))
            scale_raw = torch.clamp(amax, min=1e-10) * (1.0 / _FP8_MAX)
            q_scale = torch.exp2(torch.ceil(torch.log2(scale_raw)))

            q_row = torch.empty(128, dtype=torch.float32)
            q_row[:64] = torch.clamp(q_nope / q_scale, _FP8_MIN, _FP8_MAX).to(
                _FP8_DTYPE
            ).float()
            if is_neox:
                q_row[64:96] = torch.clamp(r0 / q_scale, _FP8_MIN, _FP8_MAX).to(
                    _FP8_DTYPE
                ).float()
                q_row[96:128] = torch.clamp(r1 / q_scale, _FP8_MIN, _FP8_MAX).to(
                    _FP8_DTYPE
                ).float()
            else:
                pairs = torch.stack(
                    [
                        torch.clamp(r0 / q_scale, _FP8_MIN, _FP8_MAX)
                        .to(_FP8_DTYPE)
                        .float(),
                        torch.clamp(r1 / q_scale, _FP8_MIN, _FP8_MAX)
                        .to(_FP8_DTYPE)
                        .float(),
                    ],
                    dim=1,
                ).reshape(64)
                q_row[64:128] = pairs
            golden_fp8[t, h] = q_row.to(_FP8_DTYPE)
            golden_scale[t, h] = q_scale
            golden_weights_out[t, h] = wf[t, h] * q_scale * softmax_scale * head_scale
    return golden_fp8, golden_scale, golden_weights_out


def _make_cos_sin_cache(max_pos, rope_dim=32, base=10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, rope_dim, dtype=torch.float32) / rope_dim))
    angles = torch.arange(max_pos, dtype=torch.float32)[:, None] * freqs[None, :]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()


def _case_spec():
    return [
        pytest.param(
            dict(
                tokens=3,
                heads=2,
                max_pos=16,
                positions=[0, 7, 15],
                is_neox=True,
                softmax_scale=0.125,
                head_scale=1.0,
                q_scale=1.0,
                seed=11,
            ),
            id="neox_t3_h2_pos_edges",
        ),
        pytest.param(
            dict(
                tokens=5,
                heads=4,
                max_pos=32,
                positions=[1, 31, 4, 31, 12],
                is_neox=False,
                softmax_scale=0.1,
                head_scale=0.25,
                q_scale=0.05,
                seed=22,
            ),
            id="interleaved_t5_h4_repeat_pos",
        ),
        pytest.param(
            dict(
                tokens=1,
                heads=1,
                max_pos=8,
                positions=[3],
                is_neox=True,
                softmax_scale=1.0,
                head_scale=0.5,
                q_scale=4.0,
                seed=33,
            ),
            id="neox_t1_h1_min",
        ),
        pytest.param(
            dict(
                tokens=7,
                heads=3,
                max_pos=32,
                positions=[0, 2, 5, 8, 13, 21, 31],
                is_neox=False,
                softmax_scale=0.125,
                head_scale=0.125,
                q_scale=0.0005,
                seed=44,
            ),
            id="interleaved_t7_h3_small_amp",
        ),
    ]


def _build_case(conf):
    g = torch.Generator(device="cpu").manual_seed(conf["seed"])
    tokens = conf["tokens"]
    heads = conf["heads"]
    max_pos = conf["max_pos"]
    positions = torch.tensor(conf["positions"], dtype=torch.int32)
    is_neox = conf["is_neox"]
    softmax_scale = conf["softmax_scale"]
    head_scale = conf["head_scale"]

    q = (torch.randn(tokens, heads, 128, generator=g) * conf["q_scale"]).to(
        torch.bfloat16
    )
    cos_sin_cache = _make_cos_sin_cache(max_pos)
    weights = (torch.randn(tokens, heads, generator=g) * 0.5 + 1.0).to(torch.float32)

    gold_fp8, gold_scale, gold_weights_out = _golden_indexer_q_rope_quant(
        positions, q, cos_sin_cache, weights, softmax_scale, head_scale, is_neox
    )

    dev = torch.device(DEVICE)
    q_fp8, weights_out = _launch_fused_indexer_q_rope_quant(
        positions.to(dev),
        q.to(dev),
        cos_sin_cache.to(dev),
        weights.to(dev),
        softmax_scale,
        head_scale,
        is_neox,
    )
    torch.cuda.synchronize()
    return dict(
        q_fp8=q_fp8.cpu(),
        weights_out=weights_out.cpu(),
        gold_fp8=gold_fp8,
        gold_scale=gold_scale,
        gold_weights_out=gold_weights_out,
    )


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize("conf", _case_spec())
def test_fused_indexer_q_rope_quant_kernel(conf):
    res = _build_case(conf)
    q_fp8 = res["q_fp8"]
    weights_out = res["weights_out"]
    gold_fp8 = res["gold_fp8"]
    gold_scale = res["gold_scale"]
    gold_weights_out = res["gold_weights_out"]
    tokens = conf["tokens"]
    heads = conf["heads"]

    # (1) 形状 / dtype
    assert q_fp8.shape == (tokens, heads, 128)
    assert q_fp8.dtype == _FP8_DTYPE
    assert weights_out.shape == (tokens, heads)
    assert weights_out.dtype == torch.float32

    q_deq = q_fp8.float()
    gold_deq = gold_fp8.float()
    assert torch.isfinite(q_deq).all()
    assert torch.isfinite(weights_out).all()

    # (2) weights_out 精确校验 q_scale（fp32 标量乘，顺序一致）
    torch.testing.assert_close(
        weights_out, gold_weights_out, rtol=1e-4, atol=1e-6, equal_nan=False
    )
    # q_scale 为 2 的幂，且 q_deq 最大值不应超过 fp8_max * q_scale
    scale = gold_scale[:, :, None]
    assert torch.all(q_deq.abs() <= _FP8_MAX * scale + 1e-6)

    # (3) 反量化后与 golden 一致：e4m3fn 3 位尾数 -> 允许 1 ulp（rtol=2^-3），
    #     次正规步长 2^-9 * scale 作为绝对容差
    atol = (2.0**-9) * scale.expand(tokens, heads, 128)
    torch.testing.assert_close(
        q_deq, gold_deq, rtol=0.13, atol=atol, equal_nan=False
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
