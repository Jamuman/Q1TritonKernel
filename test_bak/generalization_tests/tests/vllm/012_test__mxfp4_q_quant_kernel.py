# SPDX-License-Identifier: Apache-2.0
"""_mxfp4_q_quant_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L211
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L211 (commit 59e27f2)
Semantics: 每个 program 处理一个 token 的 HEADS_PER_PROGRAM 个头（head_dim == 128，即
    4 个 MXFP4 32-wide block，block 不跨头）。把 fp16/bf16 的 q 转 fp32 后做 MXFP4 量化：
    ue8m0 scale = 2^clip(ceil(log2(max(amax, 6*2^-126)/6)), -127, 127)，E2M1 值按
    RTNE 饱和量化，偶数位在低 nibble，打包为 `[T, P, D/2]` uint8；每个头的 4 个 ue8m0
    字节连续写入 `q_scale`（int32 `[T, P]`，小端）；`weights = w * weight_scale`（fp32）。
    padded heads `[H, P)` 由 launcher 置零。
Generalization: 覆盖 P > H 与 P == H、H 非 2 的幂（HEADS_PER_PROGRAM mask 分支：
    EVEN_HEADS=False）、小 token 数（hb=2）与 T=128（hb=8 且 H=6 触发 mask）、
    bf16/fp16 输入、strided q（head stride > D）、不同 weight_scale。
Device: cuda（kernel 使用 PTX `cvt.rn.satfinite.e2m1x2.f32` inline asm，必须 CUDA；无 CUDA 则 skip）
Notes:
    - q 量化前没有归约（只做 max/scale，均为精确 2 的幂缩放），因此打包 nibble 与
      ue8m0 scale 预期逐位一致；比较仍允许相邻 1 个 E2M1 code 且 0 允许 ±0，避免
      `-0.0` 符号位差异带来的误报。
    - weights 用 rtol=1e-4 + 相对 max 的 atol 比较；padded heads 必须精确为 0。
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

MXFP4_BLOCK_SIZE = 32
_MXFP4_BLOCK = tl.constexpr(MXFP4_BLOCK_SIZE)


# ===== 被测算子（从本地源码逐行照搬，含同文件 helper）=====
@triton.jit
def _fp32x2_to_fp4x2(x_lo, x_hi):
    # $1 is the high nibble, $2 the low nibble.
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b8 tmp;
            cvt.rn.satfinite.e2m1x2.f32 tmp, $1, $2;
            cvt.u32.u8 $0, tmp;
        }
        """,
        constraints="=r,f,f",
        args=[x_hi, x_lo],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _mxfp4_quant(x, HEAD_DIM: tl.constexpr):
    """MXFP4 of one `HEAD_DIM` fp32 row, same math as DeepSeek V4's
    `_quantize_mxfp4_pair`. Returns `(packed [HEAD_DIM // 2] uint8 with the
    even element in the low nibble, ue8m0 [HEAD_DIM // 32] uint8)`.

    cutedsl/dsa/index.py (mxfp4_scale) replays the PTX Triton emits for this
    scale: keep the two in step."""
    NUM_BLOCKS: tl.constexpr = HEAD_DIM // _MXFP4_BLOCK
    x_lo, x_hi = tl.split(tl.reshape(x, (NUM_BLOCKS, _MXFP4_BLOCK // 2, 2)))
    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=1), tl.max(tl.abs(x_hi), axis=1))
    # ue8m0 block scale 2^ceil(log2(amax / 6)), floored at 6 * 2^-126.
    log2_scale = tl.math.ceil(tl.math.log2(tl.maximum(amax, 6.0 * (2**-126)) / 6.0))
    log2_scale = tl.minimum(tl.maximum(log2_scale, -127.0), 127.0)
    inv_scale = (1.0 / tl.math.exp2(log2_scale))[:, None]
    packed = _fp32x2_to_fp4x2(x_lo * inv_scale, x_hi * inv_scale)
    return tl.reshape(packed, (HEAD_DIM // 2,)), (log2_scale + 127.0).to(tl.uint8)


@triton.jit
def _mxfp4_q_quant_kernel(
    q_ptr,
    q_stride0,
    q_stride1,
    w_ptr,
    w_stride,
    q_out_ptr,
    q_out_stride0,
    q_scale_ptr,
    q_scale_stride0,
    w_out_ptr,
    w_out_stride,
    weight_scale,
    num_heads,
    HEAD_DIM: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    EVEN_HEADS: tl.constexpr,
):
    """HEADS_PER_PROGRAM heads of one token. The MXFP4 blocks never straddle two
    heads, so the heads quantize as one row, each block exactly as alone."""
    HB: tl.constexpr = HEADS_PER_PROGRAM
    NUM_SCALES: tl.constexpr = HEAD_DIM // _MXFP4_BLOCK
    tok = tl.program_id(0).to(tl.int64)
    head0 = tl.program_id(1) * HB
    offs = tl.arange(0, HB * HEAD_DIM)
    head = head0 + offs // HEAD_DIM
    q_in = q_ptr + tok * q_stride0 + head * q_stride1 + offs % HEAD_DIM
    q = tl.load(q_in) if EVEN_HEADS else tl.load(q_in, mask=head < num_heads, other=0.0)
    # The ue8m0 block scales go to q_scale; the logits kernel applies them.
    packed, ue8m0 = _mxfp4_quant(q.to(tl.float32), HB * HEAD_DIM)
    # Packed rows of the output heads are contiguous (q_out [T, P, D / 2]).
    out = head0 * (HEAD_DIM // 2) + tl.arange(0, HB * HEAD_DIM // 2)
    scale = head0 * NUM_SCALES + tl.arange(0, HB * NUM_SCALES)
    heads = head0 + tl.arange(0, HB)
    q_out = q_out_ptr + tok * q_out_stride0 + out
    q_scale = q_scale_ptr + tok * q_scale_stride0 + scale
    w_in = w_ptr + tok * w_stride + heads
    w_out = w_out_ptr + tok * w_out_stride + heads
    if EVEN_HEADS:
        tl.store(q_out, packed)
        tl.store(q_scale, ue8m0)
        tl.store(w_out, tl.load(w_in).to(tl.float32) * weight_scale)
    else:
        tl.store(q_out, packed, mask=out < num_heads * (HEAD_DIM // 2))
        tl.store(q_scale, ue8m0, mask=scale < num_heads * NUM_SCALES)
        w = tl.load(w_in, mask=heads < num_heads)
        tl.store(w_out, w.to(tl.float32) * weight_scale, mask=heads < num_heads)


def mxfp4_q_quant(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    weight_scale: float,
    padded_num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `index_q` `[T, H, D]` to MXFP4 (one ue8m0 scale per 32
    values), the query format of the MXFP4 indexer key cache, and scale
    `index_weights` `[T, H]` by `weight_scale`.

    Returns `(q_packed [T, P, D // 2] uint8, q_scale [T, P] int32 packing the
    four ue8m0 bytes of each head, weights [T, P] fp32)` where `P =
    padded_num_heads`; heads `[H, P)` are zero.
    """
    num_tokens, num_heads, head_dim = index_q.shape
    assert index_q.stride(-1) == 1
    assert index_weights.shape == (num_tokens, num_heads)
    assert head_dim == 4 * MXFP4_BLOCK_SIZE
    alloc = torch.empty if padded_num_heads == num_heads else torch.zeros
    device = index_q.device
    q_packed = alloc(
        (num_tokens, padded_num_heads, head_dim // 2), dtype=torch.uint8, device=device
    )
    q_scale = alloc((num_tokens, padded_num_heads), dtype=torch.int32, device=device)
    weights = alloc((num_tokens, padded_num_heads), dtype=torch.float32, device=device)
    if num_tokens == 0:
        return q_packed, q_scale, weights
    q_scale_bytes = q_scale.view(torch.uint8)
    # One warp per program; heads per program by token count (GB300, 32 heads:
    # 2 at decode rows, 8 from 128 tokens, 16 from 1K; 16K tokens: 35 us
    # against 266 us at one head per program).
    hb = 2 if num_tokens < 128 else 8 if num_tokens < 1024 else 16
    heads_per_program = min(hb, triton.next_power_of_2(num_heads))
    grid = (num_tokens, triton.cdiv(num_heads, heads_per_program))
    _mxfp4_q_quant_kernel[grid](
        index_q,
        index_q.stride(0),
        index_q.stride(1),
        index_weights,
        index_weights.stride(0),
        q_packed,
        q_packed.stride(0),
        q_scale_bytes,
        q_scale_bytes.stride(0),
        weights,
        weights.stride(0),
        weight_scale,
        num_heads,
        HEAD_DIM=head_dim,
        HEADS_PER_PROGRAM=heads_per_program,
        EVEN_HEADS=num_heads % heads_per_program == 0,
        num_warps=1,
    )
    return q_packed, q_scale, weights


# ===== PyTorch golden reference（CPU）=====
_E2M1_MIDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]


def _golden_e2m1_nibbles(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> E2M1 4-bit codes（RNE，饱和到 ±6；sign-magnitude，偶数为 bit3）。"""
    mids = torch.tensor(_E2M1_MIDS, dtype=torch.float32)
    a = x.abs()
    idx = torch.bucketize(a, mids, right=False)  # 0..7（边界下界）
    tie = (idx < 7) & (a == mids[idx.clamp(max=6)])
    even = torch.where(idx % 2 == 1, idx + 1, idx)
    idx = torch.where(tie, even, idx)
    sign = torch.signbit(x).to(torch.uint8)
    return idx.to(torch.uint8) | (sign << 3)


def _golden_mxfp4_quant(x: torch.Tensor, head_dim: int):
    """x: fp32 `[..., head_dim]`；返回 (packed uint8 `[..., head_dim//2]`
    （偶数位低 nibble）, ue8m0 uint8 `[..., head_dim//32]`)。"""
    lead = x.shape[:-1]
    num_blocks = head_dim // 32
    blocks = x.reshape(-1, num_blocks, 32)
    amax = blocks.abs().amax(dim=-1)
    log2_scale = torch.ceil(
        torch.log2(torch.clamp(amax, min=6.0 * (2.0**-126)) / 6.0)
    )
    log2_scale = torch.clamp(log2_scale, min=-127.0, max=127.0)
    inv = (1.0 / torch.exp2(log2_scale))[..., None]
    nib = _golden_e2m1_nibbles(blocks * inv).reshape(-1, num_blocks, 16, 2)
    packed = ((nib[..., 1] << 4) | nib[..., 0]).reshape(*lead, head_dim // 2)
    ue8m0 = (log2_scale + 127.0).to(torch.uint8).reshape(*lead, num_blocks)
    return packed, ue8m0


def _assert_e2m1_packed_close(actual: torch.Tensor, golden: torch.Tensor, what: str = ""):
    """允许相邻 1 个 E2M1 code（舍入边界差异），mag==0 时允许 ±0 符号差异。"""
    assert actual.shape == golden.shape
    a = actual.to(torch.int16)
    g = golden.to(torch.int16)
    for a_nib, g_nib in ((a & 0xF, g & 0xF), ((a >> 4) & 0xF, (g >> 4) & 0xF)):
        a_mag, g_mag = a_nib & 7, g_nib & 7
        a_sgn, g_sgn = (a_nib >> 3) & 1, (g_nib >> 3) & 1
        ok = ((a_mag - g_mag).abs() <= 1) & (
            (a_sgn == g_sgn) | (a_mag == 0) | (g_mag == 0)
        )
        if not bool(ok.all()):
            bad = torch.nonzero(~ok.reshape(-1))[0].item()
            raise AssertionError(
                f"{what}: E2M1 nibble mismatch at {bad}: "
                f"actual=0x{int(actual.reshape(-1)[bad]):02x} "
                f"golden=0x{int(golden.reshape(-1)[bad]):02x}"
            )


def _golden_mxfp4_q_quant(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    weight_scale: float,
    padded_num_heads: int,
):
    num_tokens, num_heads, head_dim = index_q.shape
    q = index_q.float().reshape(num_tokens, num_heads * head_dim)
    packed_flat, ue8m0_flat = _golden_mxfp4_quant(q, num_heads * head_dim)
    packed = torch.zeros(
        (num_tokens, padded_num_heads, head_dim // 2), dtype=torch.uint8
    )
    scale_bytes = torch.zeros(
        (num_tokens, padded_num_heads, head_dim // 32), dtype=torch.uint8
    )
    weights = torch.zeros((num_tokens, padded_num_heads), dtype=torch.float32)
    packed[:, :num_heads] = packed_flat.reshape(num_tokens, num_heads, head_dim // 2)
    scale_bytes[:, :num_heads] = ue8m0_flat.reshape(
        num_tokens, num_heads, head_dim // 32
    )
    # 4 个 ue8m0 字节按小端打包成一个 int32
    q_scale = scale_bytes.reshape(num_tokens, padded_num_heads, head_dim // 32)
    q_scale = q_scale.view(torch.int32).reshape(num_tokens, padded_num_heads)
    weights[:, :num_heads] = index_weights.float() * weight_scale
    return packed, q_scale, weights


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
                q_dtype=torch.bfloat16,
                strided=False,
                weight_scale=1.0 / 128.0,
                seed=0,
            ),
            id="small_bf16_padded_heads",
        ),
        pytest.param(
            dict(
                num_tokens=5,
                num_heads=3,
                padded=4,
                q_dtype=torch.bfloat16,
                strided=True,
                weight_scale=1.0 / 64.0,
                seed=1,
            ),
            id="odd_heads_strided_bf16",
        ),
        pytest.param(
            dict(
                num_tokens=128,
                num_heads=6,
                padded=8,
                q_dtype=torch.bfloat16,
                strided=False,
                weight_scale=0.01,
                seed=2,
            ),
            id="t128_hb8_masked_heads",
        ),
        pytest.param(
            dict(
                num_tokens=4,
                num_heads=8,
                padded=8,
                q_dtype=torch.float16,
                strided=False,
                weight_scale=1.0 / 32.0,
                seed=3,
            ),
            id="fp16_full_heads",
        ),
    ],
)
def test_mxfp4_q_quant_kernel(case):
    torch.manual_seed(case["seed"])
    dev = torch.device(DEVICE)
    num_tokens = case["num_tokens"]
    num_heads = case["num_heads"]
    padded = case["padded"]
    head_dim = 128

    if case["strided"]:
        storage = torch.randn(
            num_tokens, num_heads, head_dim + 16, device=dev, dtype=case["q_dtype"]
        )
        index_q = storage[:, :, :head_dim]
    else:
        index_q = torch.randn(
            num_tokens, num_heads, head_dim, device=dev, dtype=case["q_dtype"]
        )
    index_weights = torch.randn(
        num_tokens, num_heads, device=dev, dtype=torch.float32
    ).to(case["q_dtype"])
    assert index_q.stride(-1) == 1

    q_cpu = index_q.cpu()
    w_cpu = index_weights.cpu()

    q_packed, q_scale, weights = mxfp4_q_quant(
        index_q, index_weights, case["weight_scale"], padded
    )
    torch.cuda.synchronize()

    g_packed, g_scale, g_weights = _golden_mxfp4_q_quant(
        q_cpu, w_cpu, case["weight_scale"], padded
    )

    a_packed = q_packed.cpu()
    a_scale = q_scale.cpu()
    a_weights = weights.cpu()

    assert tuple(a_packed.shape) == (num_tokens, padded, head_dim // 2)
    assert a_packed.dtype == torch.uint8
    assert tuple(a_scale.shape) == (num_tokens, padded)
    assert a_scale.dtype == torch.int32
    assert tuple(a_weights.shape) == (num_tokens, padded)
    assert a_weights.dtype == torch.float32

    # 有效头部：打包 nibble 允许相邻 1 code；scale 精确
    _assert_e2m1_packed_close(
        a_packed[:, :num_heads].reshape(-1),
        g_packed[:, :num_heads].reshape(-1),
        what="valid heads",
    )
    assert torch.equal(a_scale, g_scale), "q_scale (packed ue8m0) mismatch"

    g_w_valid = g_weights[:, :num_heads]
    g_max = max(g_w_valid.abs().max().item(), 1e-30)
    torch.testing.assert_close(
        a_weights[:, :num_heads], g_w_valid, rtol=1e-4, atol=g_max * 1e-6
    )

    # 填充头部必须精确为 0
    if padded > num_heads:
        pad_packed = a_packed[:, num_heads:]
        assert bool((pad_packed == 0).all()), "padded q_packed bytes are not zero"
        assert bool((a_scale[:, num_heads:] == 0).all()), "padded q_scale is not zero"
        assert bool((a_weights[:, num_heads:] == 0).all()), "padded weights are not zero"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
