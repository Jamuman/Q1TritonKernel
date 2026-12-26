# SPDX-License-Identifier: Apache-2.0
"""_indexer_k_norm_quant_insert_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L83
Local source: upstream_repos/vllm/vllm/models/kimi_k3/nvidia/ops/dsa_indexer.py#L83 (commit 59e27f2)
Semantics: 对每个 token 的 indexer key 做 LayerNorm（fp32 统计、输出回落到输入 dtype 再
    转 fp32），随后做 UE8M0（2 的幂）per-token FP8(e4m3fn) 量化，并按
    `kv_cache[block, slot_in_block, :head_dim]` 写入 FP8 值、在
    `kv_cache[block, :, head_dim:]` 区域写入 fp32 scale（`block_size` 个 4B）。
    第二个 program 维度 (pid1=1) 把 `topk_indices_buffer[:num_tokens, :]` 填充为 -1。
    负 slot 或超出 slot_mapping 长度的 token 不写入 cache。
Generalization: 覆盖 HEAD_DIM 64/128、非 2 的幂 topk（TOPK_BLOCK 尾部 mask）、
    k dtype bf16/fp16、负 slot、slot_mapping 短于 num_tokens、k padding 行、
    topk buffer 行数多于 num_tokens（多余行不应被改写）、以及 strided 页视图 cache。
Device: cuda（kernel 使用 FP8 e4m3fn 与 vLLM NVIDIA DSA indexer cache 布局；无 CUDA 则 skip）
Notes:
    - 上游通过 `mqa_logits_use_mx_scales()` 在 SM100 切换到 packed UE8M0 scale；本测试的
      本地 launcher 固定返回 False，始终验证可移植的 fp32 scale cache 布局，golden 同契约。
    - FP8 存储字节用反量化结果比较并允许 1 个 fp8 ULP（rtol=0.14，atol=scale*2^-9）：
      Triton 的 `tl.rsqrt` 与归约顺序和 PyTorch 存在 ~1e-6 相对差，经过 bf16 舍入后
      边界元素可能与 golden 差 1 个量化 step。scale 为 2 的幂，精确比较。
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

# ===== 常量（与上游一致，NVIDIA e4m3fn，非 fnuz）=====
_FP8_DTYPE = torch.float8_e4m3fn
_USE_FNUZ = False
_FP8_MAX = 448.0


# ===== 被测算子（从本地源码逐行照搬）=====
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
def _indexer_k_norm_quant_insert_kernel(
    k_ptr,
    k_stride,
    norm_w_ptr,
    norm_b_ptr,
    norm_eps,
    slot_mapping_ptr,
    num_slots,
    cache_ptr,
    cache_scale_ptr,
    cache_block_size,
    cache_block_stride,
    topk_ptr,
    topk_stride,
    HEAD_DIM: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tl.program_id(1) == 1:
        # Padding rows included.
        _fill_topk(topk_ptr + tok * topk_stride, TOPK, TOPK_BLOCK)
    else:
        _index_k_insert(
            tok,
            k_ptr + tok * k_stride,
            norm_w_ptr,
            norm_b_ptr,
            norm_eps,
            slot_mapping_ptr,
            num_slots,
            cache_ptr,
            cache_scale_ptr,
            cache_block_size,
            cache_block_stride,
            HEAD_DIM,
            MX_SCALE,
            FP8_MAX,
            USE_FNUZ,
        )


# 本地适配：不依赖 vllm.platforms / deep_gemm，固定走 fp32-scale cache 路径。
def mqa_logits_use_mx_scales() -> bool:
    return False


def indexer_k_norm_quant_insert(
    k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_eps: float,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    num_tokens: int,
) -> None:
    """LayerNorm + FP8 quant + cache insert of the indexer key, and the -1
    fill of the top-k rows `[:num_tokens]`.

    `kv_cache` is `[num_blocks, block_size, head_dim + 4]` uint8, possibly
    a strided page view of a packed cache. Rows past `slot_mapping` or with
    a negative slot are not inserted.
    """
    if num_tokens == 0:
        return
    head_dim = k.shape[-1]
    assert k.stride(-1) == 1
    assert kv_cache.dim() == 3 and kv_cache.shape[-1] == head_dim + 4
    assert triton.next_power_of_2(head_dim) == head_dim
    mx_scale = mqa_logits_use_mx_scales()
    u8_cache = kv_cache.view(torch.uint8)
    topk = topk_indices_buffer.shape[-1]
    _indexer_k_norm_quant_insert_kernel[(num_tokens, 2)](
        k,
        k.stride(0),
        norm_weight,
        norm_bias,
        norm_eps,
        slot_mapping,
        slot_mapping.shape[0],
        u8_cache.view(_FP8_DTYPE),
        u8_cache.view(torch.int32 if mx_scale else torch.float32),
        u8_cache.shape[1],
        u8_cache.stride(0),
        topk_indices_buffer,
        topk_indices_buffer.stride(0),
        HEAD_DIM=head_dim,
        TOPK=topk,
        TOPK_BLOCK=min(1024, triton.next_power_of_2(topk)),
        MX_SCALE=mx_scale,
        FP8_MAX=_FP8_MAX,
        USE_FNUZ=_USE_FNUZ,
        num_warps=1,
    )


# ===== PyTorch golden reference（CPU）=====
def _golden_ue8m0_scale(amax: torch.Tensor, amax_floor: float) -> torch.Tensor:
    scale = torch.clamp(amax, min=amax_floor) / _FP8_MAX
    return torch.exp2(torch.ceil(torch.log2(scale)))


def _golden_indexer_k_norm_quant_insert(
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
    """返回 (expected_topk, written_records)。

    written_records 元素为 (slot, data_off, scale_off, golden_fp8, golden_scale)，
    其中 off 均为 backing uint8 buffer 的字节偏移。
    """
    head_dim = k.shape[-1]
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
        scale = _golden_ue8m0_scale(y.abs().max(), 1e-4)
        q_fp8 = (y / scale).to(_FP8_DTYPE)
        block_start = (slot // cache_block_size) * cache_block_stride
        block_off = slot % cache_block_size
        data_off = block_start + block_off * head_dim
        scale_off = block_start + cache_block_size * head_dim + block_off * 4
        records.append((slot, data_off, scale_off, q_fp8, scale))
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
                num_tokens=4,
                k_rows=4,
                head_dim=64,
                topk=7,
                topk_rows=4,
                num_blocks=4,
                block_size=4,
                pad_blocks=0,
                slots=[0, 5, 2, -1],
                eps=1e-5,
                k_dtype=torch.bfloat16,
                seed=0,
            ),
            id="small_non_pow2_topk",
        ),
        pytest.param(
            dict(
                num_tokens=6,
                k_rows=8,
                head_dim=128,
                topk=16,
                topk_rows=8,
                num_blocks=3,
                block_size=4,
                pad_blocks=0,
                slots=[3, -1, 7, 0],
                eps=1e-5,
                k_dtype=torch.bfloat16,
                seed=1,
            ),
            id="short_slot_table_padded_rows",
        ),
        pytest.param(
            dict(
                num_tokens=3,
                k_rows=5,
                head_dim=128,
                topk=3,
                topk_rows=5,
                num_blocks=3,
                block_size=8,
                pad_blocks=2,
                slots=[0, 15, 7],
                eps=1e-5,
                k_dtype=torch.float16,
                seed=2,
            ),
            id="fp16_strided_page_view_tail_topk",
        ),
    ],
)
def test_indexer_k_norm_quant_insert_kernel(case):
    torch.manual_seed(case["seed"])
    dev = torch.device(DEVICE)
    num_tokens = case["num_tokens"]
    head_dim = case["head_dim"]
    block_size = case["block_size"]
    pad_blocks = case["pad_blocks"]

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

    # backing uint8 cache; `kv_cache` 可能是 strided page view（只取前 block_size 行）
    storage = torch.full(
        (case["num_blocks"], block_size + pad_blocks, head_dim + 4),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )
    kv_cache = storage[:, :block_size, :] if pad_blocks else storage
    block_stride = int(kv_cache.stride(0))
    assert int(kv_cache.stride(1)) == head_dim + 4

    # 先保存 CPU 快照供 golden 使用（launcher 会原地改写 cache/topk）
    storage_init_cpu = storage.cpu().clone()
    k_cpu = k.cpu()
    nw_cpu = norm_weight.cpu()
    nb_cpu = norm_bias.cpu()
    slots_cpu = slot_mapping.cpu()
    topk_init_cpu = topk_buf.cpu().clone()

    indexer_k_norm_quant_insert(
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

    golden_topk, records = _golden_indexer_k_norm_quant_insert(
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

    # 1) top-k 区域精确检查：前 num_tokens 行必须是 -1，其余行保持不变
    torch.testing.assert_close(topk_buf.cpu(), golden_topk, rtol=0, atol=0)

    # 2) cache 写入检查
    actual_flat = storage.cpu().reshape(-1)
    init_flat = storage_init_cpu.reshape(-1)
    written_mask = torch.zeros_like(actual_flat, dtype=torch.bool)
    for slot, data_off, scale_off, g_fp8, g_scale in records:
        written_mask[data_off : data_off + head_dim] = True
        written_mask[scale_off : scale_off + 4] = True

        a_fp8 = (
            actual_flat[data_off : data_off + head_dim]
            .contiguous()
            .view(_FP8_DTYPE)
            .float()
        )
        assert torch.isfinite(a_fp8).all(), f"slot {slot}: non-finite fp8 cache"
        s = g_scale.item()
        torch.testing.assert_close(
            a_fp8,
            g_fp8.float(),
            rtol=0.14,
            atol=s * (2.0**-9),
            msg=f"slot {slot}: fp8 cache mismatch",
        )

        a_scale = actual_flat[scale_off : scale_off + 4].contiguous().view(torch.float32)[0]
        torch.testing.assert_close(
            a_scale,
            g_scale,
            rtol=1e-6,
            atol=0.0,
            msg=f"slot {slot}: fp8 scale mismatch",
        )

    # 3) 未写入字节必须保持初始哨兵值
    assert torch.equal(actual_flat[~written_mask], init_flat[~written_mask]), (
        "kernel modified cache bytes outside the written slots"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
