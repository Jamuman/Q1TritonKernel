# SPDX-License-Identifier: Apache-2.0
"""_k_norm_rope 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4/nvidia/indexer_fusion.py#L168
Local source: upstream_repos/vllm/vllm/models/hy_v4/nvidia/indexer_fusion.py#L168 (commit 59e27f2)
Semantics: HY4 indexer key 的 LayerNorm + RoPE 融合。k: [tokens, 128]（源码契约
  BF16），weight/bias: [128]，positions: [tokens]，cos_sin_cache: [max_pos, 64]
  （每行前 32 个 cos、后 32 个 sin），eps 为 constexpr。grid = (cdiv(tokens, 4),)，
  每个 program 处理 4 行（尾块用 rows < M 掩码）：
  - 对 128 维做无偏置 LayerNorm：mean = sum/128，var = sum(centered^2)/128，
    y = centered * rsqrt(var + eps) * weight + bias，然后舍入到 k 的 dtype 再转回
    fp32；
  - 仅对最后 64 维做 RoPE：NEOX 布局 partner = cols+32 (cols<96) / cols-32，
    pair = (cols-64)%32，negative = cols<96；否则 partner = cols^1，
    pair = (cols-64)//2，negative = cols 偶数；
  - rotated = y*cos + (negative ? -y[partner] : y[partner])*sin，
    前 64 维保持 y 不变；输出写回 k 的 dtype。
Generalization: 覆盖 NEOX True/False、tokens=1/5/7/8（含尾块与整块）、
  positions 含 0 与 max_pos-1 及重复值、eps 1e-6/1e-5、weight/bias 为恒等
  （全 1/全 0）与随机参数、k dtype bf16 与 fp16。
Device: cuda
Notes:
  - kernel 逐行照搬；无 autotune，启动参数照搬 `fused_indexer_k_norm_rope`
    （grid cdiv(M,4), enable_fp_fusion=False）。上游 launcher 的 `norm` 是
    vllm LayerNorm 模块，这里改为直接传入 weight/bias/eps 的张量版本，语义不变。
  - kernel 用 tl.rsqrt，与 torch.rsqrt 可能有 1–2 ulp 差异，随后 y 会舍入到
    k.dtype（bf16/fp16）；最终输出统一按 k.dtype 容差比较：bf16 用
    rtol=2e-2/atol=2e-2（bf16 量化主导），fp16 用 rtol=1e-2/atol=1e-2。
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
# Four rows per program. LayerNorm (weight and bias) over the 128-dim key, then
# RoPE on the last 64 dims, with the partner index and sign chosen by the pair
# layout. Dims below 64 pass through unrotated.
@triton.jit
def _k_norm_rope(
    K,
    W,
    B,
    POS,
    CACHE,
    OUT,
    M,
    KS: tl.constexpr,
    CS: tl.constexpr,
    EPS: tl.constexpr,
    NEOX: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 128)
    x = tl.load(K + rows[:, None] * KS + cols[None, :], rows[:, None] < M, 0).to(
        tl.float32
    )
    w = tl.load(W + cols).to(tl.float32)
    b = tl.load(B + cols).to(tl.float32)
    mean = tl.sum(x, 1) / 128
    centered = x - mean[:, None]
    var = tl.sum(centered * centered, 1) / 128
    y = centered * tl.rsqrt(var + EPS)[:, None] * w[None, :] + b[None, :]
    y = y.to(K.dtype.element_ty).to(tl.float32)
    if NEOX:
        partner = tl.where(cols < 96, cols + 32, cols - 32)
        pair = (cols - 64) % 32
        negative = cols < 96
    else:
        partner = cols ^ 1
        pair = (cols - 64) // 2
        negative = cols % 2 == 0
    other = tl.gather(
        y, tl.broadcast_to(tl.minimum(partner, 127)[None, :], (4, 128)), 1
    )
    pos = tl.load(POS + rows, rows < M, 0)
    cos = tl.load(
        CACHE + pos[:, None] * CS + pair[None, :],
        (rows[:, None] < M) & (cols[None, :] >= 64),
        0,
    ).to(tl.float32)
    sin = tl.load(
        CACHE + pos[:, None] * CS + 32 + pair[None, :],
        (rows[:, None] < M) & (cols[None, :] >= 64),
        0,
    ).to(tl.float32)
    rotated = y * cos + tl.where(negative[None, :], -other, other) * sin
    out = tl.where(cols[None, :] < 64, y, rotated)
    tl.store(OUT + rows[:, None] * 128 + cols[None, :], out, rows[:, None] < M)


# ===== host launcher（照搬 fused_indexer_k_norm_rope 的启动逻辑）=====
def _launch_k_norm_rope(
    k, weight, bias, positions, cos_sin_cache, out, eps, is_neox_style
):
    num_tokens = k.shape[0]
    if num_tokens:
        _k_norm_rope[(triton.cdiv(num_tokens, 4),)](
            k,
            weight,
            bias,
            positions,
            cos_sin_cache,
            out,
            num_tokens,
            k.stride(0),
            cos_sin_cache.stride(0),
            eps,
            is_neox_style,
            enable_fp_fusion=False,
        )
    return out


# ===== PyTorch golden reference =====
def _golden_k_norm_rope(k, weight, bias, positions, cos_sin_cache, eps, is_neox):
    tokens = k.shape[0]
    x = k.float()
    w = weight.float()
    b = bias.float()
    mean = x.mean(dim=1, keepdim=True)
    centered = x - mean
    var = (centered * centered).mean(dim=1, keepdim=True)
    y = centered * torch.rsqrt(var + eps) * w[None, :] + b[None, :]
    # kernel: y = y.to(K.dtype.element_ty).to(tl.float32)
    y = y.to(k.dtype).float()

    cols = torch.arange(128, dtype=torch.int64)
    if is_neox:
        partner = torch.where(cols < 96, cols + 32, cols - 32)
        pair = torch.remainder(cols - 64, 32)
        negative = cols < 96
    else:
        partner = cols ^ 1
        pair = torch.clamp((cols - 64) // 2, min=0, max=31)
        negative = (cols % 2) == 0
    pair = torch.clamp(pair, min=0, max=31)
    valid = cols >= 64

    cache = cos_sin_cache.float()
    pos = positions.long()
    base_cos = cache[pos][:, pair]  # [tokens, 128]
    base_sin = cache[pos][:, 32 + pair]
    vmask = valid[None, :]
    cos = torch.where(vmask, base_cos, torch.zeros_like(base_cos))
    sin = torch.where(vmask, base_sin, torch.zeros_like(base_sin))

    other = y[:, partner]
    signed_other = torch.where(negative[None, :], -other, other)
    rotated = y * cos + signed_other * sin
    out = torch.where(vmask, rotated, y)
    assert out.shape == (tokens, 128)
    return out.to(k.dtype)


def _make_cos_sin_cache(max_pos, rope_dim=32, base=10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, rope_dim, dtype=torch.float32) / rope_dim))
    angles = torch.arange(max_pos, dtype=torch.float32)[:, None] * freqs[None, :]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()


def _case_spec():
    return [
        pytest.param(
            dict(
                tokens=5,
                max_pos=16,
                positions=[0, 3, 15, 7, 3],
                is_neox=True,
                eps=1e-6,
                dtype=torch.bfloat16,
                identity_params=False,
                seed=11,
            ),
            id="neox_bf16_tail_rows",
        ),
        pytest.param(
            dict(
                tokens=1,
                max_pos=8,
                positions=[5],
                is_neox=False,
                eps=1e-6,
                dtype=torch.bfloat16,
                identity_params=True,
                seed=22,
            ),
            id="interleaved_bf16_t1_identity",
        ),
        pytest.param(
            dict(
                tokens=8,
                max_pos=32,
                positions=[0, 31, 1, 30, 2, 29, 3, 28],
                is_neox=True,
                eps=1e-5,
                dtype=torch.bfloat16,
                identity_params=False,
                seed=33,
            ),
            id="neox_bf16_full_rows_eps1e5",
        ),
        pytest.param(
            dict(
                tokens=7,
                max_pos=16,
                positions=[15, 0, 6, 6, 11, 2, 9],
                is_neox=False,
                eps=1e-6,
                dtype=torch.float16,
                identity_params=False,
                seed=44,
            ),
            id="interleaved_fp16_t7",
        ),
    ]


def _build_case(conf):
    g = torch.Generator(device="cpu").manual_seed(conf["seed"])
    tokens = conf["tokens"]
    max_pos = conf["max_pos"]
    dtype = conf["dtype"]
    is_neox = conf["is_neox"]
    eps = conf["eps"]
    positions = torch.tensor(conf["positions"], dtype=torch.int32)

    k = torch.randn(tokens, 128, generator=g).to(dtype)
    if conf["identity_params"]:
        weight = torch.ones(128, dtype=dtype)
        bias = torch.zeros(128, dtype=dtype)
    else:
        weight = (torch.randn(128, generator=g) * 0.2 + 1.0).to(dtype)
        bias = (torch.randn(128, generator=g) * 0.1).to(dtype)
    cos_sin_cache = _make_cos_sin_cache(max_pos)

    gold = _golden_k_norm_rope(
        k, weight, bias, positions, cos_sin_cache, eps, is_neox
    )

    dev = torch.device(DEVICE)
    out = torch.empty((tokens, 128), device=dev, dtype=dtype)
    out = _launch_k_norm_rope(
        k.to(dev),
        weight.to(dev),
        bias.to(dev),
        positions.to(dev),
        cos_sin_cache.to(dev),
        out,
        eps,
        is_neox,
    )
    torch.cuda.synchronize()
    return dict(out=out.cpu(), gold=gold, dtype=dtype, tokens=tokens)


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize("conf", _case_spec())
def test_k_norm_rope(conf):
    res = _build_case(conf)
    out = res["out"]
    gold = res["gold"]
    dtype = res["dtype"]
    tokens = res["tokens"]

    # (1) 形状 / dtype
    assert out.shape == (tokens, 128)
    assert out.dtype == dtype
    assert gold.shape == out.shape
    assert gold.dtype == dtype
    assert torch.isfinite(out.float()).all()

    # (2) 数值比较：输出为 bf16/fp16 量化值（内部 fp32 计算后一次舍入）
    if dtype == torch.float16:
        rtol, atol = 1e-2, 1e-2
    else:
        rtol, atol = 2e-2, 2e-2
    torch.testing.assert_close(
        out.float(), gold.float(), rtol=rtol, atol=atol, equal_nan=False
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
