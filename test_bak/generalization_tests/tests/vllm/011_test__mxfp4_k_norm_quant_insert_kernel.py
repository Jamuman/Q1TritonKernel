# SPDX-License-Identifier: Apache-2.0
"""_mxfp4_k_norm_quant_insert_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L118
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L118 (commit 59e27f2)
Semantics: 对 indexer key 做 LayerNorm（fp32 统计，结果回落到输入 dtype 再转 fp32），
    再按 32 宽 block 做 MXFP4 量化：ue8m0 scale = 2^clip(ceil(log2(max(amax,
    6*2^-126)/6)), -127, 127)，E2M1 值按 RTNE 饱和量化，两个值打包成 1 字节（偶数位
    在低 nibble）。写入 cache block 布局 `[block_size x D/2 packed | block_size x
    D/32 ue8m0]`；第二 program 维把 `topk_indices_buffer[:num_tokens, :]` 填 -1。
    负 slot 或超出 slot_mapping 长度的 token 不写入 cache。
Generalization: 覆盖 HEAD_DIM 64/128（2/4 个 scale block）、k dtype bf16/fp16/fp32、
    非 2 的幂 topk（TOPK_BLOCK 尾部 mask）、负 slot、slot_mapping 短于 num_tokens、
    k padding 行、topk buffer 多余行不被改写、以及 strided page-view cache。
Device: cuda（kernel 使用 PTX `cvt.rn.satfinite.e2m1x2.f32` inline asm，必须 CUDA；无 CUDA 则 skip）
Notes:
    - 打包的 E2M1 nibble 按「mag code 差 <= 1 且符号一致（0 允许 ±0）」比较：LayerNorm
      的 rsqrt/归约与 PyTorch 存在 ~1e-6 相对差，边界元素可能舍入到相邻 code。
    - ue8m0 scale 字节精确比较；topk 精确比较；未写入字节须保持哨兵值。
    - `MXFP4_BLOCK_SIZE` 从 sparse_attn_indexer 常量复制为 32；launcher 中
      `indexer_cache_entry_bytes(head_dim, True)` 本地内联为 head_dim//2 + head_dim//32。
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
def _fill_topk(row_ptr, TOPK: tl.constexpr, TOPK_BLOCK: tl.constexpr):
    for i in range(0, TOPK, TOPK_BLOCK):
        offs = i + tl.arange(0, TOPK_BLOCK)
        tl.store(row_ptr + offs, -1, mask=offs < TOPK)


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
def _mxfp4_k_insert(
    tok,
    k_ptr,
    norm_w_ptr,
    norm_b_ptr,
    norm_eps,
    slot_mapping_ptr,
    num_slots,
    cache_ptr,
    cache_block_size,
    cache_block_stride,
    HEAD_DIM: tl.constexpr,
):
    # Padded rows and (under DCP) tokens owned by another rank have no slot.
    slot = tl.load(slot_mapping_ptr + tok, mask=tok < num_slots, other=-1)
    if slot >= 0:
        # The stock FP8 insert's LayerNorm (dsa_indexer._index_k_insert), op for op.
        offs = tl.arange(0, HEAD_DIM)
        x = tl.load(k_ptr + offs).to(tl.float32)
        mean = tl.sum(x, axis=0) / HEAD_DIM
        diff = x - mean
        rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / HEAD_DIM + norm_eps)
        w = tl.load(norm_w_ptr + offs).to(tl.float32)
        b = tl.load(norm_b_ptr + offs).to(tl.float32)
        # Round to bf16 like the unfused path so the cached bytes match.
        y = (diff * rstd * w + b).to(k_ptr.dtype.element_ty).to(tl.float32)

        # Block layout: [block_size x HEAD_DIM / 2 packed e2m1 |
        # block_size x HEAD_DIM / 32 ue8m0], as DeepSeek V4's MXFP4 cache.
        NUM_SCALES: tl.constexpr = HEAD_DIM // _MXFP4_BLOCK
        packed, ue8m0 = _mxfp4_quant(y, HEAD_DIM)
        block_start = (slot // cache_block_size) * cache_block_stride
        block_off = slot % cache_block_size
        data = cache_ptr + block_start + block_off * (HEAD_DIM // 2)
        tl.store(data + tl.arange(0, HEAD_DIM // 2), packed)
        scale_byte = (
            block_start + cache_block_size * (HEAD_DIM // 2) + block_off * NUM_SCALES
        )
        tl.store(cache_ptr + scale_byte + tl.arange(0, NUM_SCALES), ue8m0)


@triton.jit
def _mxfp4_k_norm_quant_insert_kernel(
    k_ptr,
    k_stride,
    norm_w_ptr,
    norm_b_ptr,
    norm_eps,
    slot_mapping_ptr,
    num_slots,
    cache_ptr,
    cache_block_size,
    cache_block_stride,
    topk_ptr,
    topk_stride,
    HEAD_DIM: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tl.program_id(1) == 1:
        # Padding rows included.
        _fill_topk(topk_ptr + tok * topk_stride, TOPK, TOPK_BLOCK)
    else:
        _mxfp4_k_insert(
            tok,
            k_ptr + tok * k_stride,
            norm_w_ptr,
            norm_b_ptr,
            norm_eps,
            slot_mapping_ptr,
            num_slots,
            cache_ptr,
            cache_block_size,
            cache_block_stride,
            HEAD_DIM,
        )


# 本地内联 `vllm.models.kimi_k3.common.dsa_cache.indexer_cache_entry_bytes`（use_fp4_cache=True）
def indexer_cache_entry_bytes(head_dim: int, use_fp4_cache: bool) -> int:
    if use_fp4_cache:
        return head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
    return head_dim + 4


def _cache_bytes(kv_cache: torch.Tensor, head_dim: int) -> torch.Tensor:
    u8_cache = kv_cache.view(torch.uint8)
    assert u8_cache.dim() == 3
    assert u8_cache.shape[-1] == indexer_cache_entry_bytes(head_dim, True), (
        u8_cache.shape
    )
    return u8_cache


def mxfp4_k_norm_quant_insert(
    k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_eps: float,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    num_tokens: int,
) -> None:
    """`indexer_k_norm_quant_insert` for the MXFP4 cache: LayerNorm + MXFP4
    quant + cache insert of the indexer key, and the -1 fill of the top-k rows
    `[:num_tokens]`.

    `kv_cache` is `[num_blocks, block_size, indexer_cache_entry_bytes]` uint8,
    possibly a strided page view of a packed cache. Rows past `slot_mapping` or
    with a negative slot are not inserted.
    """
    if num_tokens == 0:
        return
    head_dim = k.shape[-1]
    assert k.stride(-1) == 1
    assert head_dim % MXFP4_BLOCK_SIZE == 0
    assert triton.next_power_of_2(head_dim) == head_dim
    cache = _cache_bytes(kv_cache, head_dim)
    topk = topk_indices_buffer.shape[-1]
    _mxfp4_k_norm_quant_insert_kernel[(num_tokens, 2)](
        k,
        k.stride(0),
        norm_weight,
        norm_bias,
        norm_eps,
        slot_mapping,
        slot_mapping.shape[0],
        cache,
        cache.shape[1],
        cache.stride(0),
        topk_indices_buffer,
        topk_indices_buffer.stride(0),
        HEAD_DIM=head_dim,
        TOPK=topk,
        TOPK_BLOCK=min(1024, triton.next_power_of_2(topk)),
        num_warps=1,
    )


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
    amax = blocks.abs().amax(dim=-1)  # [N, num_blocks]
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


def _golden_mxfp4_k_norm_quant_insert(
    k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_eps: float,
    slot_mapping: torch.Tensor,
    cache_init_u8: torch.Tensor,
    cache_block_size: int,
    cache_block_stride: int,
    topk_indices_buffer: torch.Tensor,
    num_tokens: int,
):
    head_dim = k.shape[-1]
    num_scales = head_dim // 32
    expected_topk = topk_indices_buffer.clone()
    expected_topk[:num_tokens] = -1
    records = []
    num_slots = slot_mapping.shape[0]
    for tok in range(num_tokens):
        slot = int(slot_mapping[tok]) if tok < num_slots else -1
        if slot < 0:
            continue
        x = k[tok].float()
        mean = x.mean()
        diff = x - mean
        rstd = torch.rsqrt((diff * diff).mean() + norm_eps)
        y = (diff * rstd * norm_weight.float() + norm_bias.float()).to(k.dtype).float()
        packed, ue8m0 = _golden_mxfp4_quant(y.reshape(1, head_dim), head_dim)
        packed, ue8m0 = packed[0], ue8m0[0]
        block_start = (slot // cache_block_size) * cache_block_stride
        block_off = slot % cache_block_size
        data_off = block_start + block_off * (head_dim // 2)
        scale_off = block_start + cache_block_size * (head_dim // 2) + block_off * num_scales
        records.append((slot, data_off, scale_off, packed, ue8m0))
    return expected_topk, records


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(
                num_tokens=3,
                k_rows=5,
                head_dim=128,
                topk=9,
                topk_rows=5,
                num_blocks=2,
                block_size=4,
                pad_blocks=0,
                slots=[0, 5, -1, 7],
                eps=1e-5,
                k_dtype=torch.bfloat16,
                seed=0,
            ),
            id="small_bf16_short_slots",
        ),
        pytest.param(
            dict(
                num_tokens=2,
                k_rows=2,
                head_dim=64,
                topk=4,
                topk_rows=2,
                num_blocks=3,
                block_size=2,
                pad_blocks=2,
                slots=[1, 4],
                eps=1e-5,
                k_dtype=torch.float16,
                seed=1,
            ),
            id="d64_fp16_strided_cache",
        ),
        pytest.param(
            dict(
                num_tokens=6,
                k_rows=6,
                head_dim=128,
                topk=17,
                topk_rows=6,
                num_blocks=4,
                block_size=4,
                pad_blocks=0,
                slots=[0, 7, 15, 4, 12, 3],
                eps=1e-6,
                k_dtype=torch.float32,
                seed=2,
            ),
            id="d128_fp32_many_slots_tail_topk",
        ),
    ],
)
def test_mxfp4_k_norm_quant_insert_kernel(case):
    torch.manual_seed(case["seed"])
    dev = torch.device(DEVICE)
    num_tokens = case["num_tokens"]
    head_dim = case["head_dim"]
    block_size = case["block_size"]
    pad_blocks = case["pad_blocks"]
    entry_bytes = indexer_cache_entry_bytes(head_dim, True)

    k = torch.randn(case["k_rows"], head_dim, device=dev, dtype=case["k_dtype"])
    norm_weight = (1.0 + 0.1 * torch.randn(head_dim, device=dev, dtype=torch.float32)).to(
        torch.bfloat16
    )
    norm_bias = (0.05 * torch.randn(head_dim, device=dev, dtype=torch.float32)).to(
        torch.bfloat16
    )
    slot_mapping = torch.tensor(case["slots"], dtype=torch.int64, device=dev)
    topk_buf = torch.randint(
        0, 1000, (case["topk_rows"], case["topk"]), dtype=torch.int32, device=dev
    )
    storage = torch.full(
        (case["num_blocks"], block_size + pad_blocks, entry_bytes),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )
    kv_cache = storage[:, :block_size, :] if pad_blocks else storage
    block_stride = int(kv_cache.stride(0))
    assert int(kv_cache.stride(1)) == entry_bytes

    storage_init_cpu = storage.cpu().clone()
    k_cpu, nw_cpu, nb_cpu = k.cpu(), norm_weight.cpu(), norm_bias.cpu()
    slots_cpu = slot_mapping.cpu()
    topk_init_cpu = topk_buf.cpu().clone()

    mxfp4_k_norm_quant_insert(
        k,
        norm_weight,
        norm_bias,
        case["eps"],
        slot_mapping,
        kv_cache,
        topk_buf,
        num_tokens,
    )
    torch.cuda.synchronize()

    golden_topk, records = _golden_mxfp4_k_norm_quant_insert(
        k_cpu,
        nw_cpu,
        nb_cpu,
        case["eps"],
        slots_cpu,
        storage_init_cpu,
        block_size,
        block_stride,
        topk_init_cpu,
        num_tokens,
    )

    # 1) topk 精确检查
    torch.testing.assert_close(topk_buf.cpu(), golden_topk, rtol=0, atol=0)

    # 2) cache 写入检查
    actual_flat = storage.cpu().reshape(-1)
    init_flat = storage_init_cpu.reshape(-1)
    written_mask = torch.zeros_like(actual_flat, dtype=torch.bool)
    num_scales = head_dim // 32
    for slot, data_off, scale_off, g_packed, g_ue8m0 in records:
        written_mask[data_off : data_off + head_dim // 2] = True
        written_mask[scale_off : scale_off + num_scales] = True

        a_packed = actual_flat[data_off : data_off + head_dim // 2]
        _assert_e2m1_packed_close(a_packed, g_packed, what=f"slot {slot}")

        a_ue8m0 = actual_flat[scale_off : scale_off + num_scales]
        assert torch.equal(a_ue8m0, g_ue8m0), f"slot {slot}: ue8m0 scale mismatch"

    # 3) 未写入字节保持哨兵值
    assert torch.equal(actual_flat[~written_mask], init_flat[~written_mask]), (
        "kernel modified cache bytes outside the written slots"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
