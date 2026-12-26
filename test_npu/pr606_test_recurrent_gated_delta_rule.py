# SPDX-License-Identifier: Apache-2.0
"""recurrent_gated_delta_rule 的泛化性精度测试。

Source: https://github.com/XPU-Forces/mojo_opset/pull/606
Local source: upstream_repos/mojo_opset_prs/pr606_mojo_opset_kernels_npu_a2_triton_recurrent_gated_delta_rule_decode.py#L18 (commit pr606 head)
Semantics: 单 token 解码步的 recurrent gated delta rule。对每个 (batch, value head)：q/k 做 L2Norm（eps=1e-6）后 q 再除以 sqrt(head_k_dim)；beta=sigmoid(b) 在 b 的 dtype 下物化；g=-exp(A_log)*softplus(a+dt_bias) 在 FP32 计算（输入大于 20 时 softplus 取线性）；S'=exp(g)*S + k (x) ((v - S^T exp(g) k) * beta)，o=S'^T q。key head 按 value_head // (num_v_heads // num_k_heads) 广播。输入 query/key [B,1,HK,DK]、value [B,1,HV,DV]（fp16/bf16），b/a [B,1,HV]，A_log/dt_bias [HV] FP32，initial_state [B,HV,DK,DV] FP32 且只读；输出 output 与 value 同形状同 dtype，final_state 为 FP32 且与 initial_state 同形状（padded tile 切片后返回）。约束 seq_len=1、HV 为 HK 的正整数倍、BLOCK_K*BLOCK_V 不超过 8192。
Generalization: 4 个变体：bf16/fp16；MHA 与 GQA（ratio 4/3）；batch 1-3；head 维 64x64、K 尾块（DK=95）、K/V 同时尾块（95x31）；零初始状态；非连续输入；softplus 阈值两侧的 gate。覆盖 kernel 的 MERGE_HEADS=1/2/3/4 四条可达分支。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: 只切片 A2 快照的 _recurrent_gated_delta_rule_decode_kernel（L18-L605）；A5 快照含同名 kernel，按要求不纳入同一文件。host launcher 按上游 A2 recurrent_gated_delta_rule_decode_fwd 的启动逻辑改写（去掉 torch.library.custom_op 包装），constexpr、grid、padded final_state buffer、merge_heads 分派与上游一致。kernel 未使用 Ascend 专有 Triton 特性。容差：output 是 16 位舍入结果，fp16 用 rtol=atol=2e-2、bf16 用 3e-2；final_state 为 FP32，用默认 1e-4。beta 在 b 的 dtype 下物化，golden 做同样的舍入；若 NPU 与 CPU 的 FP32 sigmoid 在 16 位舍入边界附近相差 1 ULP，final_state 可能偶发超差。MERGE_HEADS=5 要求 batch*num_v_heads>=4096，小张量约束下未覆盖；64x128 的 MERGE_HEADS=3 双 V chunk 路径也未覆盖。4 个变体各触发一次 JIT，冷缓存下耗时可能接近 20 秒。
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
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else None

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/mojo_opset_prs/pr606_mojo_opset_kernels_npu_a2_triton_recurrent_gated_delta_rule_decode.py#L18-L605 -----
@triton.jit
def _recurrent_gated_delta_rule_decode_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    b_ptr,
    a_ptr,
    A_log_ptr,
    dt_bias_ptr,
    initial_state_ptr,
    beta_ptr,
    output_ptr,
    final_state_ptr,
    num_k_heads: tl.constexpr,
    num_v_heads: tl.constexpr,
    head_k_dim: tl.constexpr,
    head_v_dim: tl.constexpr,
    gqa_ratio: tl.constexpr,
    Q_NORM_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MERGE_HEADS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    if MERGE_HEADS == 5:
        # 64x64 GQA4：同组 4 个 value_head 共享 q/k，K 维分两段各 32 行。
        # tile 固定 [4, 32, 64]（32768B，与 r03 的 [2,64,64] 同面积），V 宽保持 64。
        CHUNK_K: tl.constexpr = 32
        num_quads = num_v_heads // 4
        batch = pid // num_quads
        quad = pid - batch * num_quads
        base_value_head = quad * 4

        offs_h = tl.arange(0, 4).to(tl.int32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
        offs_v = tl.arange(0, BLOCK_V).to(tl.int32)
        value_head = base_value_head + offs_h
        key_head = base_value_head // gqa_ratio
        mask_k = offs_k < head_k_dim
        mask_v = offs_v < head_v_dim

        qk_offsets = (batch * num_k_heads + key_head) * head_k_dim + offs_k
        q = tl.load(query_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
        k = tl.load(key_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
        q = tl.where(mask_k, q, 0.0)
        k = tl.where(mask_k, k, 0.0)
        q_scale = tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) / Q_NORM_SCALE
        k_scale = tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)
        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        value_offsets = (
            (batch * num_v_heads + value_head)[:, None] * head_v_dim
            + offs_v[None, :]
        )
        value = tl.load(
            value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
        ).to(tl.float32)
        value = tl.where(mask_v[None, :], value, 0.0)

        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        final_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )

        kv_mem = tl.zeros((4, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head) * head_k_dim + offs_kc
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc, other=0.0
            ).to(tl.float32)
            k_chunk = tl.where(mask_kc, k_chunk, 0.0) * k_scale
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            kv_mem += tl.sum(decayed_state * k_chunk[None, :, None], axis=1)

        delta = (value - kv_mem) * beta[:, None]

        output = tl.zeros((4, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head) * head_k_dim + offs_kc
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc, other=0.0
            ).to(tl.float32)
            k_chunk = tl.where(mask_kc, k_chunk, 0.0) * k_scale
            q_chunk = tl.load(
                query_ptr + k_offsets, mask=mask_kc, other=0.0
            ).to(tl.float32)
            q_chunk = tl.where(mask_kc, q_chunk, 0.0) * q_scale
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            new_state = (
                decayed_state + k_chunk[None, :, None] * delta[:, None, :]
            )
            output += tl.sum(new_state * q_chunk[None, :, None], axis=1)
            final_offsets = (
                offs_h[:, None, None] * BLOCK_K * BLOCK_V
                + offs_kc[None, :, None] * BLOCK_V
                + offs_v[None, None, :]
            )
            tl.store(
                final_state_ptr + final_base + final_offsets, new_state
            )

        tl.store(
            output_ptr + value_offsets,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v[None, :],
        )
        return

    if MERGE_HEADS == 3:
        # 非 64x64 形态：每个 program 处理相邻 2 个 value_head，V 维按
        # 8192/(2*BLOCK_K) 宽 chunk 串行，gate/QK 归一化只付一次固定开销。
        # 每个输出列仍沿完整 K 轴一次归约，不引入跨 chunk 求和。
        CHUNK_V: tl.constexpr = BLOCK_V if head_v_dim == BLOCK_V else 64
        num_pairs = num_v_heads // 2
        batch = pid // num_pairs
        pair = pid - batch * num_pairs
        base_value_head = pair * 2

        offs_h = tl.arange(0, 2).to(tl.int32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
        value_head = base_value_head + offs_h
        key_head = value_head // gqa_ratio
        mask_k = offs_k < head_k_dim

        qk_offsets = (
            (batch * num_k_heads + key_head)[:, None] * head_k_dim
            + offs_k[None, :]
        )
        q = tl.load(
            query_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        k = tl.load(
            key_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        q = tl.where(mask_k[None, :], q, 0.0)
        k = tl.where(mask_k[None, :], k, 0.0)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None]
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]
        q = q / Q_NORM_SCALE

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)

        # r30：exact-V 形态只有一个 V chunk，把 state/value 的 GM 搬运提前到
        # gate 计算之前发出，与 softplus/exp 重叠；96 维仍走原 2-chunk 路径。
        single_v: tl.constexpr = head_v_dim == BLOCK_V
        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        if single_v:
            offs_v0 = tl.arange(0, CHUNK_V).to(tl.int32)
            mask_v0 = offs_v0 < head_v_dim
            value_offsets0 = (
                (batch * num_v_heads + value_head)[:, None] * head_v_dim
                + offs_v0[None, :]
            )
            value_raw0 = tl.load(
                value_ptr + value_offsets0, mask=mask_v0[None, :], other=0.0
            )
            state_offsets0 = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_k[None, :, None] * head_v_dim
                + offs_v0[None, None, :]
            )
            state_mask0 = mask_k[None, :, None] & mask_v0[None, None, :]
            state_raw0 = tl.load(
                initial_state_ptr + state_base + state_offsets0,
                mask=state_mask0,
                other=0.0,
            )

        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        final_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )
        for chunk in tl.static_range(0, BLOCK_V // CHUNK_V):
            offs_v = chunk * CHUNK_V + tl.arange(0, CHUNK_V).to(tl.int32)
            mask_v = offs_v < head_v_dim
            value_offsets = (
                (batch * num_v_heads + value_head)[:, None] * head_v_dim
                + offs_v[None, :]
            )
            if single_v:
                value = value_raw0.to(tl.float32)
                value = tl.where(mask_v[None, :], value, 0.0)
            else:
                value = tl.load(
                    value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
                ).to(tl.float32)
                value = tl.where(mask_v[None, :], value, 0.0)

            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_k[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_k[None, :, None] & mask_v[None, None, :]
            if single_v:
                state = state_raw0
            else:
                state = tl.load(
                    initial_state_ptr + state_base + state_offsets,
                    mask=state_mask,
                    other=0.0,
                ).to(tl.float32)

            decayed_state = state * decay[:, None, None]
            kv_mem = tl.sum(decayed_state * k[:, :, None], axis=1)
            delta = (value - kv_mem) * beta[:, None]
            new_state = decayed_state + k[:, :, None] * delta[:, None, :]
            output = tl.sum(new_state * q[:, :, None], axis=1)

            tl.store(
                output_ptr + value_offsets,
                output.to(value_ptr.dtype.element_ty),
                mask=mask_v[None, :],
            )
            final_offsets = (
                offs_h[:, None, None] * BLOCK_K * BLOCK_V
                + offs_k[None, :, None] * BLOCK_V
                + offs_v[None, None, :]
            )
            tl.store(
                final_state_ptr + final_base + final_offsets, new_state
            )
        return

    if MERGE_HEADS == 4:
        # r24 候选：K 维不分段，单 tile [2,128,64] 一次驻留，消除第二遍 state 读。
        CHUNK_K: tl.constexpr = 128
        num_pairs = num_v_heads // 2
        batch = pid // num_pairs
        pair = pid - batch * num_pairs
        base_value_head = pair * 2

        offs_h = tl.arange(0, 2).to(tl.int32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
        offs_v = tl.arange(0, BLOCK_V).to(tl.int32)
        value_head = base_value_head + offs_h
        key_head = value_head // gqa_ratio
        mask_k = offs_k < head_k_dim
        mask_v = offs_v < head_v_dim

        qk_offsets = (
            (batch * num_k_heads + key_head)[:, None] * head_k_dim
            + offs_k[None, :]
        )
        q_full = tl.load(
            query_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        k_full = tl.load(
            key_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        q_full = tl.where(mask_k[None, :], q_full, 0.0)
        k_full = tl.where(mask_k[None, :], k_full, 0.0)
        q_scale = (
            tl.rsqrt(tl.sum(q_full * q_full, axis=1) + 1e-6) / Q_NORM_SCALE
        )
        k_scale = tl.rsqrt(tl.sum(k_full * k_full, axis=1) + 1e-6)

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)
        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        value_offsets = (
            (batch * num_v_heads + value_head)[:, None] * head_v_dim
            + offs_v[None, :]
        )
        value = tl.load(
            value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
        ).to(tl.float32)
        value = tl.where(mask_v[None, :], value, 0.0)

        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        final_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )

        kv_mem = tl.zeros((2, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head)[:, None] * head_k_dim
                + offs_kc[None, :]
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc[None, :], other=0.0
            ).to(tl.float32)
            k_chunk = k_chunk * k_scale[:, None]
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            kv_mem += tl.sum(decayed_state * k_chunk[:, :, None], axis=1)

        delta = (value - kv_mem) * beta[:, None]

        output = tl.zeros((2, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head)[:, None] * head_k_dim
                + offs_kc[None, :]
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc[None, :], other=0.0
            ).to(tl.float32)
            k_chunk = k_chunk * k_scale[:, None]
            q_chunk = tl.load(
                query_ptr + k_offsets, mask=mask_kc[None, :], other=0.0
            ).to(tl.float32)
            q_chunk = q_chunk * q_scale[:, None]
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            new_state = (
                decayed_state + k_chunk[:, :, None] * delta[:, None, :]
            )
            output += tl.sum(new_state * q_chunk[:, :, None], axis=1)
            final_offsets = (
                offs_h[:, None, None] * BLOCK_K * BLOCK_V
                + offs_kc[None, :, None] * BLOCK_V
                + offs_v[None, None, :]
            )
            tl.store(
                final_state_ptr + final_base + final_offsets, new_state
            )

        tl.store(
            output_ptr + value_offsets,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v[None, :],
        )
        return

    if MERGE_HEADS == 2:
        num_units = num_v_heads // 2
        batch = pid // num_units
        unit = pid - batch * num_units
        base_value_head = unit * 2
    else:
        batch = pid // num_v_heads
        base_value_head = pid - batch * num_v_heads
    key_head = base_value_head // gqa_ratio

    offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
    offs_v = tl.arange(0, BLOCK_V).to(tl.int32)
    mask_k = offs_k < head_k_dim
    mask_v = offs_v < head_v_dim

    qk_offsets = (batch * num_k_heads + key_head) * head_k_dim + offs_k
    q = tl.load(query_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
    k = tl.load(key_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
    q = tl.where(mask_k, q, 0.0)
    k = tl.where(mask_k, k, 0.0)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    q = q / Q_NORM_SCALE

    if MERGE_HEADS == 2:
        # GQA 组内两个 value_head 共享 q/k；head 独立成轴，归约仍只沿 K 轴。
        offs_h = tl.arange(0, 2).to(tl.int32)
        value_head = base_value_head + offs_h
        value_offsets = (
            (batch * num_v_heads + value_head)[:, None] * head_v_dim
            + offs_v[None, :]
        )
        # r29：只发起 value 的 GM 搬运，FP32 转换与 mask 修正推迟到 delta 前。
        value_raw = tl.load(
            value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
        )

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        # 与单 head 路径一致，先在输入 dtype 下物化 beta，再提升到 FP32。
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)

        # r29：state 的 32KB GM 搬运提前到 gate 计算之前发出，与 softplus/exp 重叠；
        # FP32 转换延迟到首次使用处。
        state_offsets = (
            offs_h[:, None, None] * head_k_dim * head_v_dim
            + offs_k[None, :, None] * head_v_dim
            + offs_v[None, None, :]
        )
        state_mask = mask_k[None, :, None] & mask_v[None, None, :]
        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        state_raw = tl.load(
            initial_state_ptr + state_base + state_offsets,
            mask=state_mask,
            other=0.0,
        )

        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        state = state_raw.to(tl.float32)
        decayed_state = state * decay[:, None, None]
        kv_mem = tl.sum(decayed_state * k[None, :, None], axis=1)
        value = value_raw.to(tl.float32)
        value = tl.where(mask_v[None, :], value, 0.0)
        delta = (value - kv_mem) * beta[:, None]
        new_state = decayed_state + k[None, :, None] * delta[:, None, :]
        output = tl.sum(new_state * q[None, :, None], axis=1)

        tl.store(
            output_ptr + value_offsets,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v[None, :],
        )
        final_offsets = (
            offs_h[:, None, None] * BLOCK_K * BLOCK_V
            + offs_k[None, :, None] * BLOCK_V
            + offs_v[None, None, :]
        )
        final_base = (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        tl.store(final_state_ptr + final_base + final_offsets, new_state)
    else:
        value_offsets = (batch * num_v_heads + base_value_head) * head_v_dim + offs_v
        value = tl.load(value_ptr + value_offsets, mask=mask_v, other=0.0).to(tl.float32)
        value = tl.where(mask_v, value, 0.0)

        gate_offset = batch * num_v_heads + base_value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        # 参考实现先在 b 的 dtype 下生成 beta，再于递推入口提升到 FP32。
        # 经 GM 物化阻止编译器消除低精度 round-trip cast。
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 单 head 为标量 gate 路径：编译器会折叠 fp32->低精度->fp32 的连续 vcast，
        # 该 GM 往返在此分支同时承担反折叠屏障作用，必须保留。
        beta = tl.load(beta_ptr + gate_offset).to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + base_value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + base_value_head).to(tl.float32)
        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        state_offsets = offs_k[:, None] * head_v_dim + offs_v[None, :]
        state_mask = mask_k[:, None] & mask_v[None, :]
        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        state = tl.load(
            initial_state_ptr + state_base + state_offsets,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)

        decayed_state = state * decay
        kv_mem = tl.sum(decayed_state * k[:, None], axis=0)
        delta = (value - kv_mem) * beta
        new_state = decayed_state + k[:, None] * delta[None, :]
        output = tl.sum(new_state * q[:, None], axis=0)

        output_base = (batch * num_v_heads + base_value_head) * head_v_dim
        tl.store(
            output_ptr + output_base + offs_v,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v,
        )

        # A2 不使用 masked 2D state store；padded state 以完整一维连续块写回。
        flat_offsets = tl.arange(0, BLOCK_K * BLOCK_V).to(tl.int32)
        final_state_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )
        tl.store(
            final_state_ptr + final_state_base + flat_offsets,
            tl.reshape(new_state, [BLOCK_K * BLOCK_V]),
        )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 A2 recurrent_gated_delta_rule_decode_fwd 的启动逻辑，
# 去掉 torch.library.custom_op 包装；constexpr / grid / padded state buffer 不变）=====
def _pick_merge_heads(block_k, block_v, num_k_heads, num_v_heads, batch):
    gqa_ratio = num_v_heads // num_k_heads
    if (block_k == 64 and block_v == 64 and num_v_heads == 4 * num_k_heads
            and batch * num_v_heads >= 4096):
        return 5
    if (block_k == 64 and block_v == 64 and num_v_heads >= 2 * num_k_heads
            and gqa_ratio % 2 == 0):
        return 2
    if num_v_heads % 2 == 0:
        if block_k == 64 and block_v == 64:
            return 3
        if block_k == 64 and block_v == 128:
            return 3
        if block_k == 128 and block_v == 64:
            return 4
    return 1


def _run_decode(query, key, value, b, a, A_log, dt_bias, initial_state):
    batch, _, num_k_heads, head_k_dim = query.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    block_k = triton.next_power_of_2(head_k_dim)
    block_v = triton.next_power_of_2(head_v_dim)
    assert block_k * block_v <= 8192, "padded state tile exceeds the 8192 element budget"
    merge_heads = _pick_merge_heads(block_k, block_v, num_k_heads, num_v_heads, batch)
    query, key, value, b, a, A_log, dt_bias, initial_state = [
        t.contiguous() for t in (query, key, value, b, a, A_log, dt_bias, initial_state)
    ]
    output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    final_state_storage = torch.empty(
        (batch, num_v_heads, block_k, block_v), dtype=torch.float32, device=initial_state.device
    )
    beta_storage = torch.empty((batch, num_v_heads), dtype=b.dtype, device=b.device)
    if merge_heads == 5:
        grid = (batch * num_v_heads // 4,)
    elif merge_heads > 1:
        grid = (batch * num_v_heads // 2,)
    else:
        grid = (batch * num_v_heads,)
    _recurrent_gated_delta_rule_decode_kernel[grid](
        query, key, value, b, a, A_log, dt_bias, initial_state,
        beta_storage, output, final_state_storage,
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, num_v_heads // num_k_heads,
        Q_NORM_SCALE=float(head_k_dim ** 0.5),
        BLOCK_K=block_k, BLOCK_V=block_v, MERGE_HEADS=merge_heads,
    )
    final_state = final_state_storage[:, :, :head_k_dim, :head_v_dim]
    if head_k_dim < block_k or head_v_dim < block_v:
        final_state = final_state.contiguous()
    return output, final_state


# ===== PyTorch golden reference（按源码契约复算，全部在 FP32 中进行）=====
def _golden(query, key, value, b, a, A_log, dt_bias, initial_state):
    ratio = value.shape[2] // key.shape[2]
    # key head 广播到 num_v_heads // num_k_heads 个相邻 value head
    q = query.squeeze(1).float().repeat_interleave(ratio, dim=1)
    k = key.squeeze(1).float().repeat_interleave(ratio, dim=1)
    v = value.squeeze(1).float()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q / float(q.shape[-1] ** 0.5)
    # beta 先在 b 的 dtype 下物化再提升到 FP32，与 kernel 一致
    beta = torch.sigmoid(b.float()).to(b.dtype).float().squeeze(1)
    x = a.float().squeeze(1) + dt_bias.float()
    softplus = torch.where(x > 20.0, x, torch.log(1.0 + torch.exp(x)))
    decay = torch.exp(-A_log.float().exp() * softplus)
    decayed = initial_state.float() * decay[:, :, None, None]
    kv_mem = torch.einsum("bhkd,bhk->bhd", decayed, k)
    delta = (v - kv_mem) * beta[:, :, None]
    new_state = decayed + k[..., None] * delta[..., None, :]
    out = torch.einsum("bhkd,bhk->bhd", new_state, q)
    return out.unsqueeze(1).to(value.dtype), new_state


# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== 泛化性测试：输入构造 =====
_OUTPUT_TOL = {torch.bfloat16: (3e-2, 3e-2), torch.float16: (2e-2, 2e-2)}
_STATE_TOL = (1e-4, 1e-4)
_SOFTPLUS_THRESHOLD = (19.99, 20.0, 20.01, -20.0, 0.0)


def _case(dtype, batch, num_k_heads, num_v_heads, head_k_dim, head_v_dim, seed, merge_heads, **flags):
    return dict(dtype=dtype, batch=batch, num_k_heads=num_k_heads, num_v_heads=num_v_heads,
                head_k_dim=head_k_dim, head_v_dim=head_v_dim, seed=seed,
                merge_heads=merge_heads, **flags)


def _strided_view(tensor):
    base = torch.zeros((*tensor.shape[:-1], tensor.shape[-1] * 2), dtype=tensor.dtype)
    view = base[..., ::2]
    view.copy_(tensor)
    return view


def _make_inputs(case):
    gen = torch.Generator().manual_seed(case["seed"])
    dtype, batch = case["dtype"], case["batch"]
    hk, hv = case["num_k_heads"], case["num_v_heads"]
    dk, dv = case["head_k_dim"], case["head_v_dim"]

    def randn(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.float32)

    inputs = [
        randn(batch, 1, hk, dk).to(dtype),
        randn(batch, 1, hk, dk).to(dtype),
        randn(batch, 1, hv, dv).to(dtype),
        randn(batch, 1, hv).to(dtype),
        randn(batch, 1, hv).to(dtype),
        randn(hv),
        randn(hv),
        randn(batch, hv, dk, dv),
    ]
    if case.get("zero_state"):
        inputs[7].zero_()
    if case.get("gate_mode") == "softplus_threshold":
        thresholds = torch.tensor(_SOFTPLUS_THRESHOLD)
        inputs[4].zero_()
        inputs[6].copy_(thresholds.repeat((hv + 4) // 5)[:hv])
    if case.get("noncontiguous"):
        inputs = [_strided_view(t) for t in inputs]
    return tuple(t.to(DEVICE) for t in inputs)


# ===== launcher / PyTorch golden / 泛化性测试 =====


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=20)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_case(torch.bfloat16, 3, 4, 4, 64, 64, 1, 3, zero_state=True),
                     id="bf16_mha_64x64_batch3_zero_state"),
        pytest.param(_case(torch.float16, 2, 2, 8, 64, 64, 2, 2, noncontiguous=True),
                     id="fp16_gqa4_64x64_strided"),
        pytest.param(_case(torch.bfloat16, 2, 2, 6, 95, 64, 3, 4, gate_mode="softplus_threshold"),
                     id="bf16_gqa3_dk95_tail_softplus_threshold"),
        pytest.param(_case(torch.float16, 1, 1, 3, 95, 31, 4, 1),
                     id="fp16_odd_heads_dk95_dv31_tail"),
    ],
)
def test_recurrent_gated_delta_rule(case):
    query, key, value, b, a, A_log, dt_bias, initial_state = _make_inputs(case)
    state_before = initial_state.clone()
    block_k = triton.next_power_of_2(case["head_k_dim"])
    block_v = triton.next_power_of_2(case["head_v_dim"])
    assert _pick_merge_heads(block_k, block_v, case["num_k_heads"], case["num_v_heads"],
                            case["batch"]) == case["merge_heads"]

    output, final_state = _run_decode(query, key, value, b, a, A_log, dt_bias, initial_state)
    torch.npu.synchronize()

    expected_output, expected_state = _golden(
        *[t.cpu() for t in (query, key, value, b, a, A_log, dt_bias, initial_state)])
    assert output.shape == value.shape and output.dtype == case["dtype"]
    assert final_state.shape == initial_state.shape and final_state.dtype == torch.float32
    assert torch.isfinite(output.float()).all() and torch.isfinite(final_state).all()
    assert torch.equal(initial_state, state_before), "initial_state must be read only"
    rtol, atol = _OUTPUT_TOL[case["dtype"]]
    torch.testing.assert_close(output.cpu(), expected_output, rtol=rtol, atol=atol)
    torch.testing.assert_close(final_state.cpu(), expected_state,
                               rtol=_STATE_TOL[0], atol=_STATE_TOL[1])
