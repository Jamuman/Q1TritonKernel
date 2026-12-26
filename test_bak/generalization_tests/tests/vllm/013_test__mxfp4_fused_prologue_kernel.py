# SPDX-License-Identifier: Apache-2.0
"""_mxfp4_fused_prologue_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L317
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L317 (commit 59e27f2)
Semantics: grid=(num_tokens, 4)。program 0 对 indexer key 做 LayerNorm（fp32 统计，结果回落到输入 dtype 再转 fp32），按 32 宽 block 做 MXFP4 量化：ue8m0 scale = 2^clip(ceil(log2(max(amax, 6*2^-126) / 6)), -127, 127)，E2M1 值 RTNE 饱和量化、两个值打包成 1 字节（偶数位在低 nibble），写入 index_cache block 布局 [block_size x D/2 packed | block_size x D/32 ue8m0]。program 1-3 直接调用上游 _dsa_fused_prologue_kernel：kv_a/q_a 的 RMSNorm、fp8_ds_mla 插入（KV_DIM 个 fp8 值 + 每 128 宽 tile 的 2 的幂 fp32 scale + bf16 k_pe）以及 topk_indices_buffer[:num_tokens] 填 -1；其内置的 FP8 index 插入因 num_index_slots=0 不执行。负 slot 或超出 slot_mapping 长度的 token 不做 cache 插入。
Generalization: 3 个变体：非 2 的幂 Q_DIM（Q_BLOCK 尾部 mask）、INDEX_DIM 64/128（2/4 个 MXFP4 block）、KV_DIM 128/256（NUM_TILES 1/2）、ROPE_DIM 32/64、topk 7/16/3（TOPK_BLOCK 尾部）与 topk buffer 多余行不被改写、bf16/fp32 激活与权重、index_k bf16/fp32/fp16、负 slot、slot_mapping 短于 num_tokens、strided page-view 的 mla_cache 与 index_cache。
Device: cuda（无设备时 skip；禁止 CPU 假通过）
Notes: 上游平台项固定为 USE_PDL=False（PDL 只影响 launch 依赖）、_USE_FNUZ=False、FP8_MAX=448（e4m3fn）；MXFP4_BLOCK_SIZE=32 取自 sparse_attn_indexer；indexer_cache_entry_bytes(head_dim, True) 本地内联为 head_dim//2 + head_dim//32。RMSNorm 输出用 dtype 容差（bf16 2e-2，fp32 1e-4）；mla cache 的 fp8 值反量化比较并允许 1 个 fp8 ULP（rtol=0.14，atol=scale*2^-9），tile scale 与 bf16 k_pe 精确比较；MXFP4 打包 nibble 允许相邻 1 个 E2M1 code（LayerNorm 的 rsqrt/归约与 torch 存在 ~1e-6 相对差，边界元素可能舍入到相邻 code），ue8m0 与 topk 精确比较；未写入字节须保持哨兵值。kernel 含 PTX cvt.rn.satfinite.e2m1x2.f32 inline asm，仅 CUDA。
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
DEVICE = "cuda" if torch.cuda.is_available() else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L23-L80 -----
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



# ----- upstream_repos/vllm/vllm/v1/attention/ops/common.py#L157-L161 -----
@triton.jit
def pack_ue8m0_x4(scale):
    """Encode a power-of-two fp32 scale as four equal packed UE8M0 bytes, the
    MX scales of a 128-wide row (see `mqa_logits_use_mx_scales`)."""
    return ((scale.to(tl.int32, bitcast=True) >> 23) & 0xFF) * 0x01010101


# ----- upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L256-L378 -----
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


# ----- upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L34-L114 -----
MXFP4_BLOCK_SIZE = 32  # upstream: vllm.model_executor.layers.sparse_attn_indexer.MXFP4_BLOCK_SIZE
_MXFP4_BLOCK = tl.constexpr(MXFP4_BLOCK_SIZE)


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


# ----- upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L316-L426 -----
@triton.jit
def _mxfp4_fused_prologue_kernel(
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
    USE_PDL: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    """The stock FP8 prologue (dsa_indexer._dsa_fused_prologue_kernel) with its
    program 0, the indexer key insert, writing MXFP4: programs 1-3 (fp8_ds_mla
    insert, q_a RMSNorm, top-k fill) run the stock kernel's own code."""
    if tl.program_id(1) == 0:
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        tok = tl.program_id(0).to(tl.int64)
        _mxfp4_k_insert(
            tok,
            index_k_ptr + tok * index_k_stride,
            k_norm_w_ptr,
            k_norm_b_ptr,
            eps,
            index_slot_ptr,
            num_index_slots,
            index_cache_ptr,
            index_block_size,
            index_block_stride,
            INDEX_DIM,
        )
    else:
        # The stock kernel's FP8 key insert (its program 0) is dead code here:
        # no index slots, and its cache pointers are never dereferenced.
        _dsa_fused_prologue_kernel(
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
            0,
            mla_cache_ptr,
            mla_scale_ptr,
            index_block_size,
            index_block_stride,
            topk_ptr,
            topk_stride,
            Q_DIM,
            Q_BLOCK,
            KV_DIM,
            ROPE_DIM,
            INDEX_DIM,
            TOPK,
            TOPK_BLOCK,
            False,
            USE_PDL,
            FP8_MAX,
            USE_FNUZ,
        )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 mxfp4_fused_prologue 的启动逻辑）=====
# 上游 dsa_indexer.py：_FP8_DTYPE = current_platform.fp8_dtype()（CUDA 为 e4m3fn），
# _USE_FNUZ = torch.float8_e4m3fnuz == _FP8_DTYPE，_FP8_MAX = 224.0 if _USE_FNUZ else 448.0
_FP8_DTYPE = torch.float8_e4m3fn
_USE_FNUZ = False
_FP8_MAX = 448.0


def indexer_cache_entry_bytes(head_dim: int) -> int:
    # 上游 dsa_cache.indexer_cache_entry_bytes(head_dim, True)：
    # 每行 [head_dim // 2 个打包 e2m1 | head_dim // 32 个 ue8m0]
    return head_dim // 2 + head_dim // 32


def mxfp4_fused_prologue(
    q_c, kv_c, k_pe, index_k, q_norm_weight, kv_norm_weight, k_norm_weight,
    k_norm_bias, eps, topk_indices_buffer, mla_cache, mla_slot_mapping,
    index_cache, index_slot_mapping,
):
    """上游 mxfp4_fused_prologue 的启动逻辑（grid=(num_tokens, 4)，默认 num_warps）；
    仅把平台相关项固定为 USE_PDL=False（PDL 只影响 launch 依赖，不改变数学语义）。"""
    num_tokens, q_dim = q_c.shape
    kv_dim, rope_dim, index_dim = kv_c.shape[1], k_pe.shape[1], index_k.shape[1]
    assert all(t.stride(-1) == 1 for t in (q_c, kv_c, k_pe, index_k))
    assert index_dim % MXFP4_BLOCK_SIZE == 0
    assert triton.next_power_of_2(index_dim) == index_dim
    q_out = torch.empty((num_tokens, q_dim), dtype=q_c.dtype, device=q_c.device)
    kv_out = torch.empty((num_tokens, kv_dim), dtype=kv_c.dtype, device=kv_c.device)
    if num_tokens == 0:
        return q_out, kv_out

    def placeholder(entry_bytes):
        # 上游：无 cache（profile 运行）时用空 slot mapping 关闭插入。
        return (
            torch.empty(1, 1, entry_bytes, dtype=torch.uint8, device=q_c.device),
            torch.empty(0, dtype=torch.int64, device=q_c.device),
        )

    if mla_cache is None or mla_slot_mapping is None:
        mla_cache, mla_slot_mapping = placeholder(4)
    if index_cache is None or index_slot_mapping is None:
        index_cache, index_slot_mapping = placeholder(indexer_cache_entry_bytes(index_dim))
    mla = mla_cache.view(torch.uint8)
    index = index_cache.view(torch.uint8)  # 上游 _cache_bytes()
    assert index.dim() == 3 and index.shape[-1] == indexer_cache_entry_bytes(index_dim)
    topk = topk_indices_buffer.shape[-1]
    use_pdl = False  # 上游 current_platform.is_arch_support_pdl()
    _mxfp4_fused_prologue_kernel[(num_tokens, 4)](
        q_c, q_c.stride(0), q_norm_weight, q_out,
        kv_c, kv_c.stride(0), kv_norm_weight, kv_out,
        k_pe, k_pe.stride(0),
        index_k, index_k.stride(0),
        k_norm_weight, k_norm_bias, eps,
        mla_slot_mapping, mla_slot_mapping.shape[0],
        mla.view(_FP8_DTYPE), mla.view(torch.float32), mla.view(torch.bfloat16),
        mla.shape[1], mla.stride(0), mla.stride(1),
        index_slot_mapping, index_slot_mapping.shape[0],
        index, index.shape[1], index.stride(0),
        topk_indices_buffer, topk_indices_buffer.stride(0),
        Q_DIM=q_dim, Q_BLOCK=triton.next_power_of_2(q_dim),
        KV_DIM=kv_dim, ROPE_DIM=rope_dim, INDEX_DIM=index_dim,
        TOPK=topk, TOPK_BLOCK=min(1024, triton.next_power_of_2(topk)),
        USE_PDL=use_pdl, FP8_MAX=_FP8_MAX, USE_FNUZ=_USE_FNUZ,
        launch_pdl=use_pdl,
    )
    return q_out, kv_out


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== PyTorch golden reference（CPU）=====
_E2M1_MIDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]


def _golden_e2m1_nibbles(x):
    """fp32 -> E2M1 4-bit code（RTNE，饱和到 ±6；sign-magnitude，符号在 bit3）。
    相邻可表示值的中点为 _E2M1_MIDS，恰好落在中点时取偶数 code。"""
    mids = torch.tensor(_E2M1_MIDS, dtype=torch.float32)
    a = x.abs()
    idx = torch.bucketize(a, mids, right=False)  # 0..7（中点处取下界 code）
    tie = (idx < 7) & (a == mids[idx.clamp(max=6)])
    even = torch.where(idx % 2 == 1, idx + 1, idx)
    idx = torch.where(tie, even, idx)
    sign = torch.signbit(x).to(torch.uint8)
    return idx.to(torch.uint8) | (sign << 3)


def _golden_mxfp4_quant(x, head_dim):
    """与 _mxfp4_quant 相同的数学：x 为 fp32 `[rows, head_dim]`，按 32 宽 block 取
    ue8m0 scale = 2^clip(ceil(log2(max(amax, 6*2^-126) / 6)), -127, 127)，值按 RTNE
    饱和量化为 E2M1；返回 (packed uint8 `[rows, head_dim // 2]`（偶数位在低 nibble）,
    ue8m0 uint8 `[rows, head_dim // 32]`)。"""
    rows = x.shape[0]
    num_blocks = head_dim // 32
    blocks = x.reshape(rows, num_blocks, 32)
    amax = blocks.abs().amax(dim=-1)  # [rows, num_blocks]
    log2_scale = torch.ceil(
        torch.log2(torch.clamp(amax, min=6.0 * (2.0**-126)) / 6.0)
    )
    log2_scale = torch.clamp(log2_scale, min=-127.0, max=127.0)
    inv = (1.0 / torch.exp2(log2_scale))[:, :, None]
    nib = _golden_e2m1_nibbles(blocks * inv).reshape(rows, num_blocks, 16, 2)
    packed = ((nib[..., 1] << 4) | nib[..., 0]).reshape(rows, head_dim // 2)
    ue8m0 = (log2_scale + 127.0).to(torch.uint8)
    return packed, ue8m0


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden_mxfp4_fused_prologue(
    q_c, kv_c, k_pe, index_k, q_w, kv_w, k_w, k_b, eps, topk_init,
    mla_bs, mla_block_stride, mla_entry_stride, mla_slots,
    index_bs, index_block_stride, index_slots,
):
    """CPU golden：program 0 为 indexer key 的 LayerNorm + MXFP4 cache 插入；
    program 1-3 为 stock prologue（kv/q RMSNorm、fp8_ds_mla 插入、topk 行填 -1）。
    q_c/kv_c/k_pe/index_k 为 CPU 张量，权重为 fp32 CPU 张量。"""
    num_tokens, q_dim = q_c.shape
    kv_dim, index_dim = kv_c.shape[1], index_k.shape[1]
    num_tiles = kv_dim // 128
    q_out = torch.empty((num_tokens, q_dim), dtype=q_c.dtype)
    kv_out = torch.empty((num_tokens, kv_dim), dtype=kv_c.dtype)
    topk_out = topk_init.clone()
    mla_records, index_records = [], []
    for tok in range(num_tokens):
        # ---- program 0：LayerNorm（回落到输入 dtype）+ MXFP4 插入（slot >= 0 时）----
        idx_slot = int(index_slots[tok]) if tok < index_slots.shape[0] else -1
        if idx_slot >= 0:
            x = index_k[tok].float()
            diff = x - x.mean()
            rstd = torch.rsqrt((diff * diff).mean() + eps)
            y = (diff * rstd * k_w + k_b).to(index_k.dtype).float()
            packed, ue8m0 = _golden_mxfp4_quant(y.reshape(1, index_dim), index_dim)
            block_start = (idx_slot // index_bs) * index_block_stride
            block_off = idx_slot % index_bs
            data_off = block_start + block_off * (index_dim // 2)
            scale_off = block_start + index_bs * (index_dim // 2) + block_off * (index_dim // 32)
            index_records.append((data_off, scale_off, packed[0], ue8m0[0]))
        # ---- stock program 1/2：kv_a / q_a RMSNorm（每个 token 都写输出）----
        x = kv_c[tok].float()
        yb = (x * torch.rsqrt((x * x).mean() + eps) * kv_w).to(kv_c.dtype)
        kv_out[tok] = yb
        x = q_c[tok].float()
        q_out[tok] = (x * torch.rsqrt((x * x).mean() + eps) * q_w).to(q_c.dtype)
        # ---- stock program 1：fp8_ds_mla 插入（slot >= 0 时）----
        mla_slot = int(mla_slots[tok]) if tok < mla_slots.shape[0] else -1
        if mla_slot >= 0:
            base = (mla_slot // mla_bs) * mla_block_stride + (mla_slot % mla_bs) * mla_entry_stride
            tiles = yb.float().reshape(num_tiles, 128)
            amax = tiles.abs().amax(dim=1, keepdim=True)
            scale = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax / _FP8_MAX, min=1e-4))))
            m_fp8 = (tiles / scale).to(_FP8_DTYPE).reshape(kv_dim)
            mla_records.append((base, m_fp8, scale.reshape(num_tiles), k_pe[tok].to(torch.bfloat16)))
    topk_out[:num_tokens] = -1  # stock program 3
    return q_out, kv_out, topk_out, mla_records, index_records


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== 测试输入构造与比较辅助 =====
def _build_case(case):
    """按 case 在 DEVICE 上构造输入与 cache；返回的 mla_storage / index_storage 是
    cache 视图背后的完整 uint8 buffer（launcher 会原地改写 cache 与 topk）。"""
    dev = torch.device(DEVICE)
    n, q_dim, kv_dim, rope_dim, index_dim = (
        case["num_tokens"], case["q_dim"], case["kv_dim"], case["rope_dim"], case["index_dim"],
    )
    num_tiles = kv_dim // 128
    mla_entry = kv_dim + 4 * num_tiles + 2 * rope_dim
    index_entry = indexer_cache_entry_bytes(index_dim)
    assert mla_entry % 4 == 0

    def rand(*shape, dtype=case["act_dtype"]):
        return torch.randn(*shape, device=dev, dtype=dtype)

    q_c, kv_c = rand(n, q_dim), rand(n, kv_dim)
    k_pe = rand(n, rope_dim, dtype=torch.bfloat16)
    index_k = rand(n, index_dim, dtype=case["index_k_dtype"])
    w = case["w_dtype"]
    qw = (1.0 + 0.1 * rand(q_dim, dtype=torch.float32)).to(w)
    kvw = (1.0 + 0.1 * rand(kv_dim, dtype=torch.float32)).to(w)
    kw = (1.0 + 0.1 * rand(index_dim, dtype=torch.float32)).to(w)
    kb = (0.05 * rand(index_dim, dtype=torch.float32)).to(w)
    topk_buf = torch.randint(
        0, 1000, (case["topk_rows"], case["topk"]), dtype=torch.int32, device=dev
    )
    mla_slots = torch.tensor(case["mla_slots"], dtype=torch.int64, device=dev)
    index_slots = torch.tensor(case["index_slots"], dtype=torch.int64, device=dev)
    mla_bs, index_bs = case["mla_bs"], case["index_bs"]
    mla_storage = torch.full(
        (case["mla_blocks"], mla_bs + case["mla_pad"], mla_entry),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )
    mla_cache = mla_storage[:, :mla_bs, :] if case["mla_pad"] else mla_storage
    index_storage = torch.full(
        (case["index_blocks"], index_bs + case["index_pad"], index_entry),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )
    index_cache = index_storage[:, :index_bs, :] if case["index_pad"] else index_storage
    return dict(
        q_c=q_c, kv_c=kv_c, k_pe=k_pe, index_k=index_k,
        qw=qw, kvw=kvw, kw=kw, kb=kb,
        topk_buf=topk_buf, mla_slots=mla_slots, index_slots=index_slots,
        mla_cache=mla_cache, index_cache=index_cache,
        mla_storage=mla_storage, index_storage=index_storage,
    )


def _assert_e2m1_packed_close(actual, golden, what=""):
    """允许相邻 1 个 E2M1 code（舍入边界差异）；mag==0 时允许 ±0 的符号位差异。"""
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


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _check_mla_cache(storage_cpu, init_cpu, records, kv_dim, num_tiles, rope_dim):
    """fp8_ds_mla cache：fp8 值反量化比较（允许 1 个 fp8 ULP），tile scale 与 bf16
    k_pe 精确比较；未写入字节须保持哨兵值。"""
    actual = storage_cpu.reshape(-1)
    init = init_cpu.reshape(-1)
    written = torch.zeros_like(actual, dtype=torch.bool)
    for base, g_fp8, g_scales, g_kpe in records:
        written[base : base + kv_dim] = True
        written[base + kv_dim : base + kv_dim + 4 * num_tiles] = True
        rope_off = base + kv_dim + 4 * num_tiles
        written[rope_off : rope_off + 2 * rope_dim] = True

        a_fp8 = actual[base : base + kv_dim].contiguous().view(_FP8_DTYPE).float()
        assert torch.isfinite(a_fp8).all(), f"mla slot base {base}: non-finite fp8"
        sc = g_scales.reshape(num_tiles, 1)
        torch.testing.assert_close(
            a_fp8.reshape(num_tiles, 128) * sc,
            g_fp8.float().reshape(num_tiles, 128) * sc,
            rtol=0.14,
            atol=sc * (2.0**-9),
        )
        a_scales = (
            actual[base + kv_dim : base + kv_dim + 4 * num_tiles]
            .contiguous()
            .view(torch.float32)
        )
        torch.testing.assert_close(a_scales, g_scales, rtol=1e-6, atol=0.0)
        a_kpe = actual[rope_off : rope_off + 2 * rope_dim].contiguous().view(torch.bfloat16)
        torch.testing.assert_close(a_kpe, g_kpe, rtol=0, atol=0)
    assert torch.equal(actual[~written], init[~written]), (
        "mla cache bytes outside written slots were modified"
    )


def _check_mxfp4_index_cache(storage_cpu, init_cpu, records, index_dim):
    """MXFP4 index cache：打包 E2M1 允许相邻 1 个 code，ue8m0 精确比较；未写入字节须
    保持哨兵值。"""
    actual = storage_cpu.reshape(-1)
    init = init_cpu.reshape(-1)
    written = torch.zeros_like(actual, dtype=torch.bool)
    num_scales = index_dim // 32
    for data_off, scale_off, g_packed, g_ue8m0 in records:
        written[data_off : data_off + index_dim // 2] = True
        written[scale_off : scale_off + num_scales] = True
        a_packed = actual[data_off : data_off + index_dim // 2]
        _assert_e2m1_packed_close(a_packed, g_packed, what=f"index data_off {data_off}")
        a_ue8m0 = actual[scale_off : scale_off + num_scales]
        assert torch.equal(a_ue8m0, g_ue8m0), f"index scale_off {scale_off}: ue8m0 mismatch"
    assert torch.equal(actual[~written], init[~written]), (
        "index cache bytes outside the written slots were modified"
    )


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== 泛化性变体 =====
_CASES = [
    pytest.param(
        dict(
            num_tokens=3, q_dim=96, kv_dim=128, rope_dim=32, index_dim=64,
            topk=7, topk_rows=3, act_dtype=torch.bfloat16, w_dtype=torch.bfloat16,
            index_k_dtype=torch.bfloat16, mla_blocks=2, mla_bs=4, mla_pad=0,
            mla_slots=[0, 5, -1], index_blocks=2, index_bs=4, index_pad=0,
            index_slots=[3, -1, 0], eps=1e-5, seed=0,
        ),
        id="bf16_tail_qdim_d64_index",
    ),
    pytest.param(
        dict(
            num_tokens=4, q_dim=128, kv_dim=256, rope_dim=64, index_dim=128,
            topk=16, topk_rows=4, act_dtype=torch.float32, w_dtype=torch.float32,
            index_k_dtype=torch.float32, mla_blocks=3, mla_bs=4, mla_pad=0,
            mla_slots=[7, 0], index_blocks=3, index_bs=4, index_pad=0,
            index_slots=[11, -1, 4], eps=1e-5, seed=1,
        ),
        id="fp32_short_slot_tables_d128",
    ),
    pytest.param(
        dict(
            num_tokens=5, q_dim=64, kv_dim=128, rope_dim=32, index_dim=128,
            topk=3, topk_rows=6, act_dtype=torch.bfloat16, w_dtype=torch.bfloat16,
            index_k_dtype=torch.float16, mla_blocks=2, mla_bs=8, mla_pad=2,
            mla_slots=[15, -1, 8, 0, 3], index_blocks=2, index_bs=8, index_pad=2,
            index_slots=[7, 0, 15, -1, 2], eps=1e-6, seed=2,
        ),
        id="bf16_strided_views_fp16_index_tail_topk",
    ),
]


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== 泛化性测试 =====
@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=24)
@pytest.mark.parametrize("case", _CASES)
def test_mxfp4_fused_prologue_kernel(case):
    torch.manual_seed(case["seed"])
    t = _build_case(case)
    n = case["num_tokens"]
    cpu = {k: v.cpu() for k, v in t.items()}  # launcher 运行前的 CPU 快照

    q_out, kv_out = mxfp4_fused_prologue(
        t["q_c"], t["kv_c"], t["k_pe"], t["index_k"], t["qw"], t["kvw"], t["kw"],
        t["kb"], case["eps"], t["topk_buf"], t["mla_cache"], t["mla_slots"],
        t["index_cache"], t["index_slots"],
    )
    torch.cuda.synchronize()

    g_q, g_kv, g_topk, mla_records, index_records = _golden_mxfp4_fused_prologue(
        cpu["q_c"], cpu["kv_c"], cpu["k_pe"], cpu["index_k"], cpu["qw"], cpu["kvw"],
        cpu["kw"], cpu["kb"], case["eps"], cpu["topk_buf"],
        case["mla_bs"], int(t["mla_cache"].stride(0)), int(t["mla_cache"].stride(1)),
        cpu["mla_slots"],
        case["index_bs"], int(t["index_cache"].stride(0)), cpu["index_slots"],
    )

    # 1) RMSNorm 输出（stock program 1/2）
    rtol, atol = (1e-4, 1e-4) if case["act_dtype"] == torch.float32 else (2e-2, 2e-2)
    a_q, a_kv = q_out.cpu(), kv_out.cpu()
    assert a_q.dtype == case["act_dtype"] and tuple(a_q.shape) == (n, case["q_dim"])
    assert a_kv.dtype == case["act_dtype"] and tuple(a_kv.shape) == (n, case["kv_dim"])
    assert torch.isfinite(a_q).all() and torch.isfinite(a_kv).all()
    torch.testing.assert_close(a_q, g_q, rtol=rtol, atol=atol)
    torch.testing.assert_close(a_kv, g_kv, rtol=rtol, atol=atol)

    # 2) topk：[:num_tokens] 填 -1，多余行保持不变
    torch.testing.assert_close(t["topk_buf"].cpu(), g_topk, rtol=0, atol=0)

    # 3) fp8_ds_mla cache（stock program 1）；4) MXFP4 index cache（program 0）
    kv_dim, num_tiles = case["kv_dim"], case["kv_dim"] // 128
    _check_mla_cache(
        t["mla_storage"].cpu(),
        cpu["mla_storage"],
        mla_records,
        kv_dim,
        num_tiles,
        case["rope_dim"],
    )
    _check_mxfp4_index_cache(
        t["index_storage"].cpu(), cpu["index_storage"], index_records, case["index_dim"]
    )
    # 每个变体都实际触发了两类 cache 插入
    assert mla_records and index_records


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
