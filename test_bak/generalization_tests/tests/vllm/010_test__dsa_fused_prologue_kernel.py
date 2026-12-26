# SPDX-License-Identifier: Apache-2.0
"""_dsa_fused_prologue_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L265
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L265 (commit 59e27f2)
Semantics: grid=(num_tokens, 4)，每个 token 的 4 个 program 分别处理：
    pid0: indexer key 的 LayerNorm + UE8M0 FP8 量化 + 写入 index_cache
          `[block, off, :INDEX_DIM]` 及 fp32 scale（`[block, :, INDEX_DIM:]`）；
    pid1: kv_c 的 RMSNorm 写 kv_out（所有 token），当 mla slot >= 0 时把 bf16 舍入后的
          行按 128 宽 tile 做 2 的幂 per-tile scale 量化，写入 fp8_ds_mla cache：
          `[base, base+KV_DIM)` FP8 值、随后 `NUM_TILES` 个 fp32 tile scale、
          再随后 ROPE_DIM 个 bf16 k_pe；
    pid2: q_c 的 RMSNorm 写 q_out（Q_BLOCK=next_pow2(Q_DIM)，非 2 的幂 Q_DIM 走 mask 尾部）；
    pid3: topk_indices_buffer[:num_tokens, :] 填充 -1。
    负 slot 或超出 slot_mapping 长度的 token 不做 cache 插入。
Generalization: 覆盖非 2 的幂 Q_DIM（Q_BLOCK tail mask）、KV_DIM 128/256（NUM_TILES 1/2）、
    ROPE_DIM 32/64、INDEX_DIM 64/128、topk 7/16/3（TOPK_BLOCK tail）、bf16/fp32 激活与
    fp32/bf16 权重、负 slot、slot_mapping 短于 num_tokens、strided page-view mla_cache。
Device: cuda（kernel 使用 `tl.extra.cuda.gdc_wait`（USE_PDL）与 vLLM NVIDIA DSA prologue 布局；无 CUDA 则 skip）
Notes:
    - 上游 `USE_PDL = current_platform.is_arch_support_pdl()`、`MX_SCALE =
      mqa_logits_use_mx_scales()`；本测试的本地 launcher 固定 USE_PDL=False（PDL 只是
      launch 依赖优化，不改变数学语义）与 MX_SCALE=False（fp32 scale cache 格式）。
    - RMSNorm 输出（q_out/kv_out）用 dtype 容差（bf16/fp16 2e-2，fp32 1e-4）比较。
    - FP8 cache 值按反量化比较并允许 1 个 fp8 ULP（rtol=0.14，atol=scale*2^-9）；
      fp32/bf16 的 power-of-two scale 与 bf16 k_pe 精确比较；未写入字节须保持哨兵值。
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


# ===== 被测算子（从本地源码逐行照搬，含同文件 helper）=====
@triton.jit
def _ue8m0_scale(amax, AMAX_FLOOR: tl.constexpr, FP8_MAX: tl.constexpr):
    scale = tl.div_rn(tl.maximum(amax, AMAX_FLOOR), FP8_MAX)
    return tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))


@triton.jit
def _fill_topk(row_ptr, TOPK: tl.constexpr, TOPK_BLOCK: tl.constexpr):
    for i in range(0, TOPK, TOPK_BLOCK):
        offs = i + tl.arange(0, TOPK_BLOCK)
        tl.store(row_ptr + offs, -1, mask=offs < TOPK)


@triton.jit
def pack_ue8m0_x4(scale):
    """Encode a power-of-two fp32 scale as four equal packed UE8M0 bytes, the
    MX scales of a 128-wide row (see `mqa_logits_use_mx_scales`)."""
    return ((scale.to(tl.int32, bitcast=True) >> 23) & 0xFF) * 0x01010101


@triton.jit
def _index_k_insert(
    tok,
    k_ptr,
    norm_w_ptr,
    norm_b_ptr,
    norm_eps,
    slot_mapping_ptr,
    num_slots,
    cache_ptr,
    cache_scale_ptr,
    cache_block_size,
    cache_block_stride,
    HEAD_DIM: tl.constexpr,
    MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    # Padded rows and (under DCP) tokens owned by another rank have no slot.
    slot = tl.load(slot_mapping_ptr + tok, mask=tok < num_slots, other=-1)
    if slot >= 0:
        offs = tl.arange(0, HEAD_DIM)
        x = tl.load(k_ptr + offs).to(tl.float32)
        mean = tl.sum(x, axis=0) / HEAD_DIM
        diff = x - mean
        rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / HEAD_DIM + norm_eps)
        w = tl.load(norm_w_ptr + offs).to(tl.float32)
        b = tl.load(norm_b_ptr + offs).to(tl.float32)
        # Round to bf16 like the unfused path so the cached bytes match.
        y = (diff * rstd * w + b).to(k_ptr.dtype.element_ty).to(tl.float32)

        # Same math as the CUDA indexer_k_quant_and_cache kernel.
        scale = _ue8m0_scale(tl.max(tl.abs(y), axis=0), 1e-4, FP8_MAX)
        fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
        y_fp8 = tl.div_rn(y, scale).to(fp8_dtype)

        # Block layout: [block_size x HEAD_DIM fp8 values | block_size x 4B scale].
        block_start = (slot // cache_block_size) * cache_block_stride
        block_off = slot % cache_block_size
        tl.store(cache_ptr + block_start + block_off * HEAD_DIM + offs, y_fp8)
        scale_byte = block_start + cache_block_size * HEAD_DIM + block_off * 4
        if MX_SCALE:
            scale = pack_ue8m0_x4(scale)
        tl.store(cache_scale_ptr + scale_byte // 4, scale)


@triton.jit
def _rms_norm_row(x_ptr, w_ptr, eps, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < SIZE, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=offs < SIZE, other=0.0).to(tl.float32)
    return x * tl.rsqrt(tl.sum(x * x, axis=0) / SIZE + eps) * w


@triton.jit
def _dsa_fused_prologue_kernel(
    q_c_ptr,
    q_c_stride,
    q_norm_w_ptr,
    q_out_ptr,
    kv_c_ptr,
    kv_c_stride,
    kv_norm_w_ptr,
    kv_out_ptr,
    k_pe_ptr,
    k_pe_stride,
    index_k_ptr,
    index_k_stride,
    k_norm_w_ptr,
    k_norm_b_ptr,
    eps,
    mla_slot_ptr,
    num_mla_slots,
    mla_cache_ptr,
    mla_scale_ptr,
    mla_rope_ptr,
    mla_block_size,
    mla_block_stride,
    mla_entry_stride,
    index_slot_ptr,
    num_index_slots,
    index_cache_ptr,
    index_scale_ptr,
    index_block_size,
    index_block_stride,
    topk_ptr,
    topk_stride,
    Q_DIM: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    KV_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    INDEX_DIM: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    MX_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    if pid == 0:
        _index_k_insert(
            tok,
            index_k_ptr + tok * index_k_stride,
            k_norm_w_ptr,
            k_norm_b_ptr,
            eps,
            index_slot_ptr,
            num_index_slots,
            index_cache_ptr,
            index_scale_ptr,
            index_block_size,
            index_block_stride,
            INDEX_DIM,
            MX_SCALE,
            FP8_MAX,
            USE_FNUZ,
        )
    elif pid == 1:
        # The normed row is written for every token (the prefill path reads it).
        offs = tl.arange(0, KV_DIM)
        y = _rms_norm_row(
            kv_c_ptr + tok * kv_c_stride, kv_norm_w_ptr, eps, KV_DIM, KV_DIM
        )
        y = y.to(kv_out_ptr.dtype.element_ty)
        tl.store(kv_out_ptr + tok * KV_DIM + offs, y)
        slot = tl.load(mla_slot_ptr + tok, mask=tok < num_mla_slots, other=-1)
        if slot >= 0:
            # fp8_ds_mla, same math as concat_and_cache_ds_mla: KV_DIM fp8 values
            # with power-of-two per-128 tile scales (fp32), then k_pe in bf16.
            base = (slot // mla_block_size) * mla_block_stride + (
                slot % mla_block_size
            ) * mla_entry_stride
            NUM_TILES: tl.constexpr = KV_DIM // 128
            tiles = tl.reshape(y.to(tl.float32), (NUM_TILES, 128))
            amax = tl.max(tl.abs(tiles), axis=1, keep_dims=True)
            scale = tl.math.exp2(
                tl.math.ceil(tl.math.log2(tl.maximum(amax / FP8_MAX, 1e-4)))
            )
            fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
            tl.store(
                mla_cache_ptr + base + offs,
                tl.reshape((tiles / scale).to(fp8_dtype), (KV_DIM,)),
            )
            tl.store(
                mla_scale_ptr + base // 4 + KV_DIM // 4 + tl.arange(0, NUM_TILES),
                tl.reshape(scale, (NUM_TILES,)),
            )
            rope = tl.arange(0, ROPE_DIM)
            k_pe = tl.load(k_pe_ptr + tok * k_pe_stride + rope)
            tl.store(
                mla_rope_ptr + base // 2 + KV_DIM // 2 + 2 * NUM_TILES + rope, k_pe
            )
    elif pid == 2:
        offs = tl.arange(0, Q_BLOCK)
        y = _rms_norm_row(q_c_ptr + tok * q_c_stride, q_norm_w_ptr, eps, Q_DIM, Q_BLOCK)
        tl.store(
            q_out_ptr + tok * Q_DIM + offs,
            y.to(q_out_ptr.dtype.element_ty),
            mask=offs < Q_DIM,
        )
    else:
        # Padding rows included.
        _fill_topk(topk_ptr + tok * topk_stride, TOPK, TOPK_BLOCK)


# 本地适配：不依赖 vllm.platforms / deep_gemm。
def mqa_logits_use_mx_scales() -> bool:
    return False


def is_arch_support_pdl() -> bool:
    return False


def dsa_fused_prologue(
    q_c: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    index_k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float,
    topk_indices_buffer: torch.Tensor,
    mla_cache: torch.Tensor | None,
    mla_slot_mapping: torch.Tensor | None,
    index_cache: torch.Tensor | None,
    index_slot_mapping: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`fused_norm_rope` for the NoPE Kimi K3.1 DSA layer: the q_a / kv_a
    RMSNorms, the fp8_ds_mla insert of `[kv_c_normed | k_pe]`, the indexer key
    LayerNorm + FP8 insert and the -1 fill of the top-k rows, in one launch.

    `mla_cache` (`[num_blocks, block_size, 656]`) and `index_cache`
    (`[num_blocks, block_size, head_dim + 4]`) are uint8, possibly strided
    page views of a packed cache; `None` (profile runs) skips the insert. Rows
    past a slot mapping or with a negative slot are not inserted.

    Returns `(q_c_normed, kv_c_normed)`.
    """
    num_tokens, q_dim = q_c.shape
    kv_dim, rope_dim, index_dim = kv_c.shape[1], k_pe.shape[1], index_k.shape[1]
    assert all(t.stride(-1) == 1 for t in (q_c, kv_c, k_pe, index_k))
    q_out = torch.empty((num_tokens, q_dim), dtype=q_c.dtype, device=q_c.device)
    kv_out = torch.empty((num_tokens, kv_dim), dtype=kv_c.dtype, device=kv_c.device)
    if num_tokens == 0:
        return q_out, kv_out

    # No cache (profile runs): an empty slot mapping disables the insert.
    def placeholder() -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(1, 1, 4, dtype=torch.uint8, device=q_c.device),
            torch.empty(0, dtype=torch.int64, device=q_c.device),
        )

    if mla_cache is None or mla_slot_mapping is None:
        mla_cache, mla_slot_mapping = placeholder()
    if index_cache is None or index_slot_mapping is None:
        index_cache, index_slot_mapping = placeholder()
    mla = mla_cache.view(torch.uint8)
    index = index_cache.view(torch.uint8)
    mx_scale = mqa_logits_use_mx_scales()
    topk = topk_indices_buffer.shape[-1]
    use_pdl = is_arch_support_pdl()
    _dsa_fused_prologue_kernel[(num_tokens, 4)](
        q_c,
        q_c.stride(0),
        q_norm_weight,
        q_out,
        kv_c,
        kv_c.stride(0),
        kv_norm_weight,
        kv_out,
        k_pe,
        k_pe.stride(0),
        index_k,
        index_k.stride(0),
        k_norm_weight,
        k_norm_bias,
        eps,
        mla_slot_mapping,
        mla_slot_mapping.shape[0],
        mla.view(_FP8_DTYPE),
        mla.view(torch.float32),
        mla.view(torch.bfloat16),
        mla.shape[1],
        mla.stride(0),
        mla.stride(1),
        index_slot_mapping,
        index_slot_mapping.shape[0],
        index.view(_FP8_DTYPE),
        index.view(torch.int32 if mx_scale else torch.float32),
        index.shape[1],
        index.stride(0),
        topk_indices_buffer,
        topk_indices_buffer.stride(0),
        Q_DIM=q_dim,
        Q_BLOCK=triton.next_power_of_2(q_dim),
        KV_DIM=kv_dim,
        ROPE_DIM=rope_dim,
        INDEX_DIM=index_dim,
        TOPK=topk,
        TOPK_BLOCK=min(1024, triton.next_power_of_2(topk)),
        MX_SCALE=mx_scale,
        USE_PDL=use_pdl,
        FP8_MAX=_FP8_MAX,
        USE_FNUZ=_USE_FNUZ,
        launch_pdl=use_pdl,
    )
    return q_out, kv_out


# ===== PyTorch golden reference（CPU）=====
def _golden_ue8m0_scale(amax: torch.Tensor, amax_floor: float) -> torch.Tensor:
    scale = torch.clamp(amax, min=amax_floor) / _FP8_MAX
    return torch.exp2(torch.ceil(torch.log2(scale)))


def _golden_dsa_fused_prologue(
    q_c: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    index_k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float,
    topk_indices_buffer: torch.Tensor,
    mla_init_u8: torch.Tensor,
    mla_block_size: int,
    mla_block_stride: int,
    mla_entry_stride: int,
    mla_slot_mapping: torch.Tensor,
    index_init_u8: torch.Tensor,
    index_block_size: int,
    index_block_stride: int,
    index_slot_mapping: torch.Tensor,
):
    """CPU golden；mla/index_init_u8 为 backing uint8 buffer 的初始快照。"""
    q_c = q_c.cpu()
    kv_c = kv_c.cpu()
    k_pe = k_pe.cpu()
    index_k = index_k.cpu()
    q_w = q_norm_weight.cpu().float()
    kv_w = kv_norm_weight.cpu().float()
    k_w = k_norm_weight.cpu().float()
    k_b = k_norm_bias.cpu().float()
    mla_slots = mla_slot_mapping.cpu()
    index_slots = index_slot_mapping.cpu()

    num_tokens, q_dim = q_c.shape
    kv_dim, rope_dim, index_dim = kv_c.shape[1], k_pe.shape[1], index_k.shape[1]
    num_tiles = kv_dim // 128
    q_out = torch.empty((num_tokens, q_dim), dtype=q_c.dtype)
    kv_out = torch.empty((num_tokens, kv_dim), dtype=kv_c.dtype)
    topk_out = topk_indices_buffer.cpu().clone()
    mla_flat = mla_init_u8.cpu().reshape(-1).clone()
    index_flat = index_init_u8.cpu().reshape(-1).clone()
    mla_records = []
    index_records = []
    num_mla_slots = mla_slots.shape[0]
    num_index_slots = index_slots.shape[0]

    for tok in range(num_tokens):
        # ---- pid 0: indexer key LayerNorm + FP8 insert ----
        idx_slot = int(index_slots[tok]) if tok < num_index_slots else -1
        if idx_slot >= 0:
            x = index_k[tok].float()
            mean = x.mean()
            diff = x - mean
            rstd = torch.rsqrt((diff * diff).mean() + eps)
            y = (diff * rstd * k_w + k_b).to(index_k.dtype).float()
            scale = _golden_ue8m0_scale(y.abs().max(), 1e-4)
            i_fp8 = (y / scale).to(_FP8_DTYPE)
            block_start = (idx_slot // index_block_size) * index_block_stride
            block_off = idx_slot % index_block_size
            data_off = block_start + block_off * index_dim
            scale_off = block_start + index_block_size * index_dim + block_off * 4
            index_flat[data_off : data_off + index_dim] = i_fp8.view(torch.uint8)
            scale_bytes = (
                scale.reshape(1).view(torch.int32).view(torch.uint8)
            )
            index_flat[scale_off : scale_off + 4] = scale_bytes
            index_records.append((data_off, scale_off, i_fp8, scale))

        # ---- pid 1: kv RMSNorm + fp8_ds_mla insert ----
        x = kv_c[tok].float()
        y32 = x * torch.rsqrt((x * x).mean() + eps) * kv_w
        yb = y32.to(kv_c.dtype)
        kv_out[tok] = yb
        mla_slot = int(mla_slots[tok]) if tok < num_mla_slots else -1
        if mla_slot >= 0:
            base = (
                (mla_slot // mla_block_size) * mla_block_stride
                + (mla_slot % mla_block_size) * mla_entry_stride
            )
            tiles = yb.float().reshape(num_tiles, 128)
            amax = tiles.abs().amax(dim=1, keepdim=True)
            scale = torch.exp2(
                torch.ceil(torch.log2(torch.clamp(amax / _FP8_MAX, min=1e-4)))
            )  # [num_tiles, 1]
            m_fp8 = (tiles / scale).to(_FP8_DTYPE).reshape(kv_dim)
            mla_flat[base : base + kv_dim] = m_fp8.view(torch.uint8)
            scales = scale.reshape(num_tiles).contiguous()
            mla_flat[base + kv_dim : base + kv_dim + 4 * num_tiles] = (
                scales.view(torch.int32).view(torch.uint8)
            )
            rope_off = base + kv_dim + 4 * num_tiles
            kpe_b = k_pe[tok].to(torch.bfloat16).contiguous()
            mla_flat[rope_off : rope_off + 2 * rope_dim] = (
                kpe_b.view(torch.int16).view(torch.uint8)
            )
            mla_records.append((base, m_fp8, scales, rope_off, kpe_b))

        # ---- pid 2: q RMSNorm ----
        x = q_c[tok].float()
        q_out[tok] = (x * torch.rsqrt((x * x).mean() + eps) * q_w).to(q_c.dtype)

        # ---- pid 3: topk -1 fill ----
        topk_out[tok, :] = -1

    return q_out, kv_out, topk_out, mla_flat, index_flat, mla_records, index_records


# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=24)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(
                num_tokens=3,
                q_dim=96,
                kv_dim=128,
                rope_dim=32,
                index_dim=64,
                topk=7,
                act_dtype=torch.bfloat16,
                w_dtype=torch.bfloat16,
                mla_blocks=2,
                mla_block_size=4,
                mla_pad=0,
                mla_slots=[0, 5, -1],
                index_blocks=2,
                index_block_size=4,
                index_slots=[3, -1, 0],
                eps=1e-5,
                seed=0,
            ),
            id="bf16_tail_qdim",
        ),
        pytest.param(
            dict(
                num_tokens=4,
                q_dim=128,
                kv_dim=256,
                rope_dim=64,
                index_dim=128,
                topk=16,
                act_dtype=torch.float32,
                w_dtype=torch.float32,
                mla_blocks=3,
                mla_block_size=4,
                mla_pad=0,
                mla_slots=[7, 0],
                index_blocks=3,
                index_block_size=4,
                index_slots=[11, -1, 4],
                eps=1e-5,
                seed=1,
            ),
            id="fp32_short_slot_tables",
        ),
        pytest.param(
            dict(
                num_tokens=5,
                q_dim=64,
                kv_dim=128,
                rope_dim=32,
                index_dim=128,
                topk=3,
                act_dtype=torch.bfloat16,
                w_dtype=torch.bfloat16,
                mla_blocks=2,
                mla_block_size=8,
                mla_pad=2,
                mla_slots=[15, -1, 8, 0, 3],
                index_blocks=2,
                index_block_size=8,
                index_slots=[7, 0, 15, -1, 2],
                eps=1e-6,
                seed=2,
            ),
            id="bf16_strided_mla_tail_topk",
        ),
    ],
)
def test_dsa_fused_prologue_kernel(case):
    torch.manual_seed(case["seed"])
    dev = torch.device(DEVICE)
    num_tokens = case["num_tokens"]
    q_dim = case["q_dim"]
    kv_dim = case["kv_dim"]
    rope_dim = case["rope_dim"]
    index_dim = case["index_dim"]
    act_dtype = case["act_dtype"]
    w_dtype = case["w_dtype"]
    eps = case["eps"]

    num_tiles = kv_dim // 128
    mla_entry = kv_dim + 4 * num_tiles + 2 * rope_dim
    index_entry = index_dim + 4

    q_c = torch.randn(num_tokens, q_dim, device=dev, dtype=act_dtype)
    kv_c = torch.randn(num_tokens, kv_dim, device=dev, dtype=act_dtype)
    k_pe = torch.randn(num_tokens, rope_dim, device=dev, dtype=torch.bfloat16)
    index_k = torch.randn(num_tokens, index_dim, device=dev, dtype=torch.bfloat16)
    q_norm_weight = (
        1.0 + 0.1 * torch.randn(q_dim, device=dev, dtype=torch.float32)
    ).to(w_dtype)
    kv_norm_weight = (
        1.0 + 0.1 * torch.randn(kv_dim, device=dev, dtype=torch.float32)
    ).to(w_dtype)
    k_norm_weight = (
        1.0 + 0.1 * torch.randn(index_dim, device=dev, dtype=torch.float32)
    ).to(w_dtype)
    k_norm_bias = (0.05 * torch.randn(index_dim, device=dev, dtype=torch.float32)).to(
        w_dtype
    )
    topk_buf = torch.randint(
        0, 1000, (num_tokens, case["topk"]), dtype=torch.int32, device=dev
    )
    mla_slots = torch.tensor(case["mla_slots"], dtype=torch.int64, device=dev)
    index_slots = torch.tensor(case["index_slots"], dtype=torch.int64, device=dev)

    mla_bs = case["mla_block_size"]
    mla_pad = case["mla_pad"]
    mla_storage = torch.full(
        (case["mla_blocks"], mla_bs + mla_pad, mla_entry),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )
    mla_cache = mla_storage[:, :mla_bs, :] if mla_pad else mla_storage
    index_bs = case["index_block_size"]
    index_cache = torch.full(
        (case["index_blocks"], index_bs, index_entry),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )
    assert mla_entry % 4 == 0 and index_entry % 4 == 0

    # CPU 快照（launcher 会原地改写 cache）
    mla_init_cpu = mla_storage.cpu().clone()
    index_init_cpu = index_cache.cpu().clone()
    mla_slots_cpu = mla_slots.cpu()
    index_slots_cpu = index_slots.cpu()
    q_cpu, kv_cpu, kpe_cpu, ik_cpu = q_c.cpu(), kv_c.cpu(), k_pe.cpu(), index_k.cpu()
    qw_cpu, kvw_cpu, kw_cpu, kb_cpu = (
        q_norm_weight.cpu(),
        kv_norm_weight.cpu(),
        k_norm_weight.cpu(),
        k_norm_bias.cpu(),
    )
    topk_init_cpu = topk_buf.cpu().clone()
    mla_block_stride = int(mla_cache.stride(0))
    mla_entry_stride = int(mla_cache.stride(1))
    index_block_stride = int(index_cache.stride(0))

    q_out, kv_out = dsa_fused_prologue(
        q_c,
        kv_c,
        k_pe,
        index_k,
        q_norm_weight,
        kv_norm_weight,
        k_norm_weight,
        k_norm_bias,
        eps,
        topk_buf,
        mla_cache,
        mla_slots,
        index_cache,
        index_slots,
    )
    torch.cuda.synchronize()

    (
        g_q,
        g_kv,
        g_topk,
        _g_mla_flat,
        _g_index_flat,
        mla_records,
        index_records,
    ) = _golden_dsa_fused_prologue(
        q_cpu,
        kv_cpu,
        kpe_cpu,
        ik_cpu,
        qw_cpu,
        kvw_cpu,
        kw_cpu,
        kb_cpu,
        eps,
        topk_init_cpu,
        mla_init_cpu,
        mla_bs,
        mla_block_stride,
        mla_entry_stride,
        mla_slots_cpu,
        index_init_cpu,
        index_bs,
        index_block_stride,
        index_slots_cpu,
    )

    # 1) RMSNorm 输出
    if act_dtype == torch.float32:
        rtol, atol = 1e-4, 1e-4
    else:
        rtol, atol = 2e-2, 2e-2
    a_q = q_out.cpu()
    a_kv = kv_out.cpu()
    assert a_q.dtype == q_c.dtype and tuple(a_q.shape) == (num_tokens, q_dim)
    assert a_kv.dtype == kv_c.dtype and tuple(a_kv.shape) == (num_tokens, kv_dim)
    assert torch.isfinite(a_q).all() and torch.isfinite(a_kv).all()
    torch.testing.assert_close(a_q, g_q, rtol=rtol, atol=atol)
    torch.testing.assert_close(a_kv, g_kv, rtol=rtol, atol=atol)

    # 2) topk 填充
    torch.testing.assert_close(topk_buf.cpu(), g_topk, rtol=0, atol=0)

    # 3) mla cache（fp8 值 + fp32 tile scale + bf16 k_pe + 未写字节）
    mla_actual_flat = mla_storage.cpu().reshape(-1)
    mla_init_flat = mla_init_cpu.reshape(-1)
    mla_mask = torch.zeros_like(mla_actual_flat, dtype=torch.bool)
    for base, g_fp8, g_scales, rope_off, g_kpe in mla_records:
        mla_mask[base : base + kv_dim] = True
        mla_mask[base + kv_dim : base + kv_dim + 4 * num_tiles] = True
        mla_mask[rope_off : rope_off + 2 * rope_dim] = True

        a_fp8 = (
            mla_actual_flat[base : base + kv_dim]
            .contiguous()
            .view(_FP8_DTYPE)
            .float()
            .reshape(num_tiles, 128)
        )
        assert torch.isfinite(a_fp8).all(), f"mla slot base {base}: non-finite fp8"
        sc = g_scales.reshape(num_tiles, 1)
        torch.testing.assert_close(
            a_fp8 * sc,
            g_fp8.float().reshape(num_tiles, 128) * sc,
            rtol=0.14,
            atol=sc * (2.0**-9),
        )

        a_scales = (
            mla_actual_flat[base + kv_dim : base + kv_dim + 4 * num_tiles]
            .contiguous()
            .view(torch.float32)
        )
        torch.testing.assert_close(a_scales, g_scales, rtol=1e-6, atol=0.0)

        a_kpe = (
            mla_actual_flat[rope_off : rope_off + 2 * rope_dim]
            .contiguous()
            .view(torch.bfloat16)
        )
        torch.testing.assert_close(a_kpe, g_kpe, rtol=0, atol=0)
    assert torch.equal(mla_actual_flat[~mla_mask], mla_init_flat[~mla_mask]), (
        "mla cache bytes outside written slots were modified"
    )

    # 4) index cache（fp8 值 + fp32 scale + 未写字节）
    index_actual_flat = index_cache.cpu().reshape(-1)
    index_init_flat = index_init_cpu.reshape(-1)
    index_mask = torch.zeros_like(index_actual_flat, dtype=torch.bool)
    for data_off, scale_off, g_fp8, g_scale in index_records:
        index_mask[data_off : data_off + index_dim] = True
        index_mask[scale_off : scale_off + 4] = True

        a_fp8 = (
            index_actual_flat[data_off : data_off + index_dim]
            .contiguous()
            .view(_FP8_DTYPE)
            .float()
        )
        assert torch.isfinite(a_fp8).all(), f"index data_off {data_off}: non-finite fp8"
        torch.testing.assert_close(
            a_fp8,
            g_fp8.float(),
            rtol=0.14,
            atol=g_scale.item() * (2.0**-9),
        )
        a_scale = (
            index_actual_flat[scale_off : scale_off + 4]
            .contiguous()
            .view(torch.float32)[0]
        )
        torch.testing.assert_close(a_scale, g_scale, rtol=1e-6, atol=0.0)
    assert torch.equal(index_actual_flat[~index_mask], index_init_flat[~index_mask]), (
        "index cache bytes outside written slots were modified"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
