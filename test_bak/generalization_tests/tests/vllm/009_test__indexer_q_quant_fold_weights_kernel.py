# SPDX-License-Identifier: Apache-2.0
"""_indexer_q_quant_fold_weights_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L179
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L179 (commit 59e27f2)
Semantics: 对 index_q `[T, H, D]` 每个 (token, head) 行做 UE8M0（2 的幂）per-head
    FP8(e4m3fn) 量化：scale = 2^ceil(log2(max(amax, 1e-10) / 448))，
    q_fp8 = clamp(q / scale, ±448) -> e4m3fn；同时把每头 scale 折进权重：
    w_out = w * scale * weight_scale（fp32）。输出 `q_fp8 [T, P, D]`、`w_out [T, P]`，
    P = padded_num_heads，`[H, P)` 头部为 0。
Generalization: 覆盖 padded_num_heads > num_heads（zero padding 分支）与 H == P
    （torch.empty 分支）、H 非 2 的幂、head_dim 64/128、dtype bf16/fp16/fp32、
    strided q（token/head stride 大于连续布局）、以及极小幅值触发 AMAX_FLOOR=1e-10。
Device: cuda（NVIDIA DSA indexer FP8 e4m3fn 量化；无 CUDA 则 skip）
Notes:
    - FP8 输出按反量化值比较，允许 1 个 fp8 ULP（rtol=0.14，atol=scale*2^-9），
      覆盖 e4m3fn 舍入边界上的 1-step 抖动；scale 为 2 的幂，权重经 w*scale*ws
      以 rtol=1e-4 + 相对 atol 比较。
    - `weight_scale` 为 Python float，按上游传入（Triton 侧为 fp32 标量）。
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


# ===== 设备选择（cuda-only）=====
def _select_device():
    if torch.cuda.is_available():
        return "cuda"
    return None


DEVICE = _select_device()

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires a CUDA GPU"),
]

_FP8_DTYPE = torch.float8_e4m3fn
_USE_FNUZ = False
_FP8_MAX = 448.0


# ===== 被测算子（从本地源码逐行照搬）=====
@triton.jit
def _ue8m0_scale(amax, AMAX_FLOOR: tl.constexpr, FP8_MAX: tl.constexpr):
    scale = tl.div_rn(tl.maximum(amax, AMAX_FLOOR), FP8_MAX)
    return tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))


@triton.jit
def _indexer_q_quant_fold_weights_kernel(
    q_ptr,
    q_stride0,
    q_stride1,
    w_ptr,
    w_stride,
    q_fp8_ptr,
    q_fp8_stride0,
    q_fp8_stride1,
    w_out_ptr,
    w_out_stride,
    weight_scale,
    HEAD_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + tok * q_stride0 + head * q_stride1 + offs).to(tl.float32)
    # Same math as per_token_group_quant_fp8(use_ue8m0=True) (eps=1e-10).
    scale = _ue8m0_scale(tl.max(tl.abs(q), axis=0), 1e-10, FP8_MAX)
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    q_fp8 = tl.clamp(tl.div_rn(q, scale), -FP8_MAX, FP8_MAX).to(fp8_dtype)
    tl.store(q_fp8_ptr + tok * q_fp8_stride0 + head * q_fp8_stride1 + offs, q_fp8)
    w = tl.load(w_ptr + tok * w_stride + head).to(tl.float32)
    tl.store(w_out_ptr + tok * w_out_stride + head, w * scale * weight_scale)


def indexer_q_quant_fold_weights(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    weight_scale: float,
    padded_num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `index_q` `[T, H, D]` to FP8 per head (ue8m0 scales) and
    fold each head's scale into `index_weights` `[T, H]` together with
    `weight_scale`.

    Returns `(q_fp8 [T, P, D], weights [T, P] fp32)` where `P =
    padded_num_heads`; heads `[H, P)` are zero.
    """
    num_tokens, num_heads, head_dim = index_q.shape
    assert index_q.stride(-1) == 1
    assert index_weights.shape == (num_tokens, num_heads)
    assert triton.next_power_of_2(head_dim) == head_dim
    alloc = torch.empty if padded_num_heads == num_heads else torch.zeros
    q_fp8 = alloc(
        (num_tokens, padded_num_heads, head_dim),
        dtype=_FP8_DTYPE,
        device=index_q.device,
    )
    weights = alloc(
        (num_tokens, padded_num_heads), dtype=torch.float32, device=index_q.device
    )
    if num_tokens == 0:
        return q_fp8, weights
    _indexer_q_quant_fold_weights_kernel[(num_tokens, num_heads)](
        index_q,
        index_q.stride(0),
        index_q.stride(1),
        index_weights,
        index_weights.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weight_scale,
        HEAD_DIM=head_dim,
        FP8_MAX=_FP8_MAX,
        USE_FNUZ=_USE_FNUZ,
        num_warps=1,
    )
    return q_fp8, weights


# ===== PyTorch golden reference（CPU）=====
def _golden_ue8m0_scale(amax: torch.Tensor, amax_floor: float) -> torch.Tensor:
    scale = torch.clamp(amax, min=amax_floor) / _FP8_MAX
    return torch.exp2(torch.ceil(torch.log2(scale)))


def _golden_indexer_q_quant_fold_weights(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    weight_scale: float,
    padded_num_heads: int,
):
    num_tokens, num_heads, head_dim = index_q.shape
    q_fp8 = torch.zeros(
        (num_tokens, padded_num_heads, head_dim), dtype=_FP8_DTYPE
    )
    weights = torch.zeros((num_tokens, padded_num_heads), dtype=torch.float32)
    q = index_q.float()
    scale = _golden_ue8m0_scale(q.abs().amax(dim=-1), 1e-10)  # [T, H]
    q_fp8[:, :num_heads] = torch.clamp(
        q / scale[..., None], min=-_FP8_MAX, max=_FP8_MAX
    ).to(_FP8_DTYPE)
    weights[:, :num_heads] = index_weights.float() * scale * weight_scale
    return q_fp8, weights, scale


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(
                num_tokens=3,
                num_heads=4,
                padded=8,
                head_dim=64,
                q_dtype=torch.bfloat16,
                strided=False,
                weight_scale=1.0 / 128.0,
                q_mag=1.0,
                seed=0,
            ),
            id="small_bf16_padded_heads",
        ),
        pytest.param(
            dict(
                num_tokens=5,
                num_heads=3,
                padded=4,
                head_dim=128,
                q_dtype=torch.float16,
                strided=True,
                weight_scale=1.0 / 64.0,
                q_mag=1.0,
                seed=1,
            ),
            id="odd_heads_strided_fp16",
        ),
        pytest.param(
            dict(
                num_tokens=2,
                num_heads=8,
                padded=8,
                head_dim=128,
                q_dtype=torch.bfloat16,
                strided=False,
                weight_scale=0.01,
                q_mag=1.0,
                seed=2,
            ),
            id="full_heads_bf16",
        ),
        pytest.param(
            dict(
                num_tokens=2,
                num_heads=2,
                padded=4,
                head_dim=64,
                q_dtype=torch.float32,
                strided=False,
                weight_scale=1.0,
                q_mag=1e-12,
                seed=3,
            ),
            id="fp32_amax_floor_tiny",
        ),
    ],
)
def test_indexer_q_quant_fold_weights_kernel(case):
    torch.manual_seed(case["seed"])
    dev = torch.device(DEVICE)
    num_tokens = case["num_tokens"]
    num_heads = case["num_heads"]
    head_dim = case["head_dim"]
    padded = case["padded"]

    if case["strided"]:
        # token/head stride 大于连续布局，最后一维 stride == 1
        storage = (torch.randn(num_tokens, num_heads, head_dim + 8, device=dev) * case["q_mag"]).to(
            case["q_dtype"]
        )
        index_q = storage[:, :, :head_dim]
    else:
        index_q = (
            torch.randn(num_tokens, num_heads, head_dim, device=dev) * case["q_mag"]
        ).to(case["q_dtype"])
    index_weights = torch.randn(num_tokens, num_heads, device=dev, dtype=torch.float32).to(
        case["q_dtype"]
    )
    assert index_q.stride(-1) == 1

    q_cpu = index_q.cpu()
    w_cpu = index_weights.cpu()

    q_fp8, weights = indexer_q_quant_fold_weights(
        index_q, index_weights, case["weight_scale"], padded
    )
    torch.cuda.synchronize()

    g_q, g_w, g_scale = _golden_indexer_q_quant_fold_weights(
        q_cpu, w_cpu, case["weight_scale"], padded
    )

    assert q_fp8.dtype == _FP8_DTYPE
    assert tuple(q_fp8.shape) == (num_tokens, padded, head_dim)
    assert tuple(weights.shape) == (num_tokens, padded)
    assert weights.dtype == torch.float32

    a_q = q_fp8.cpu()
    a_w = weights.cpu()

    # 有效头部：FP8 反量化比较（允许 1 step），权重相对比较
    a_q_valid = a_q[:, :num_heads, :].float()
    assert torch.isfinite(a_q_valid).all()
    atol = g_scale[..., None] * (2.0**-9)
    torch.testing.assert_close(
        a_q_valid, g_q[:, :num_heads, :].float(), rtol=0.14, atol=atol
    )

    g_w_valid = g_w[:, :num_heads]
    g_max = max(g_w_valid.abs().max().item(), 1e-30)
    torch.testing.assert_close(a_w[:, :num_heads], g_w_valid, rtol=1e-4, atol=g_max * 1e-6)

    # 填充头部：必须精确为 0（q_fp8 的 0 字节与 weights 的 0.0）
    if padded > num_heads:
        pad_q = a_q[:, num_heads:, :].view(torch.uint8)
        assert bool((pad_q == 0).all()), "padded q_fp8 heads are not zero"
        assert bool((a_w[:, num_heads:] == 0).all()), "padded weights are not zero"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
