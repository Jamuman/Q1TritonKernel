# SPDX-License-Identifier: Apache-2.0
"""gmm_swiglu_quant 的泛化性精度测试。

Source: https://github.com/XPU-Forces/mojo_opset/pull/562
Local source: upstream_repos/mojo_opset_prs/pr562_mojo_opset_kernels_npu_a5_triton_gmm_swiglu_quant.py#L77 (commit PR 562 head (mojo_opset_prs snapshot))
Semantics: y, y_scale = MXFP8 量化(silu(clamp(x@W_g[:, :I], max=L)) * clamp(x@W_g[:, I:], ±L))，I = N//2；x [M,K] float8_e4m3fn + e8m0 x_scale [M,K/32]，weight [E,K,N] float8_e4m3fn + N-major weight_scale [E,N,K/32]，group_list int64 [E] 为各专家行累加，行 [cum[g-1], cum[g]) 使用 weight[g]（E=1 为 dense）；L=0 关闭 clamp；输出 y [M,I] e4m3 与 y_scale [M,ceil(I/32)] e8m0，S 先舍入到 BF16 再按 32 元素组做 OCP 量化 e=floor(log2(amax))-8；K 必须是 32 的倍数。
Generalization: 4 个变体：尾行 7 行(BLOCK_M=16 行掩码)+K=96 使 BLOCK_K=32 的 K 循环 3 次+I=48 的 scale 组不满 32；非 2 的幂 BLOCK_M=37 + swiglu_limit=0.5 触发 clamp 分支；E=3 多专家含空专家 + int8 scale 载体；I=160(BLOCK_N=128 含列尾块)+CHUNK_M=8 分带。
Device: npu（无设备时 skip；禁止 CPU 假通过）
Notes: 该 PR 无 a2 版本，只取 a5 的 _gmm_swiglu_quant_kernel（float8_e4m3fn 为 A5 MX 路径）；去掉 @libentry() 装饰器（mojo_opset 的缓存封装，不改变数学语义）；kernel 使用 Ascend 专有特性 tl.extra.cann.extension.compile_hint 与 tl.dot_scaled(e4m3 数据 + e8m0 scale)，需要 triton-ascend；无 autotune；上游 launcher 的 get_num_cores('cube') 属于 mojo_opset，改用假定核数 24，band 变体强制 CHUNK_M=_BAND_M(8)；golden 在 CPU 用 FP32 反量化 GEMM 复算并做同样的 BF16 舍入与 MX 量化；容差：y_scale 逐组精确相等（仅 amax 落在 2 的幂的 2^-7 邻域内允许 ±1 指数步），y 在 scale 相同的组内码字序号差 <=1 LSB（源码语义允许的确定性量化误差），反量化值 rtol=0.25、atol=最大 scale 的最小次正规步长。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
import torch.nn.functional as F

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
# ----- upstream_repos/mojo_opset_prs/pr562_mojo_opset_kernels_npu_a5_triton_gmm_swiglu_quant.py#L37-L74 -----
# Tile selection, gmm-style; BM keeps real (non-pow2) values, but BN/BK are
# powers of two (non-pow2 scale-tile extents fault the AIC cube instruction).
_TILE_BUDGET_BYTES = 512 * 1024 // 2  # L1 / 2
_BK_MAX = 512
_BK_MIN = 32  # one MX scale block: tl.dot_scaled K granularity
_TileBKMaxWide = 256
_BK512_MIN_K = 6144
_WIDE_N_BK_MAX = 512
_DECODE_ROWS = 16
_BM_CAP = 128
_NUM_B = 2  # dual accumulators (act / lin halves)
_BAND_M = 8


def _align32(value: int) -> int:
    return (value + 31) // 32 * 32


def _pow2_floor(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def _stage_tiles(rows: int, n: int, k: int, cores: int = 28):
    """Deterministic (BM, BN, BK) for the dual-dot MX kernel, gmm-style."""
    if rows <= _DECODE_ROWS:
        block_m, bn_cap = 16, 128
    else:
        block_m = min(rows, _BM_CAP)
        bn_cap = 128
    block_n = max(min(triton.next_power_of_2(n), bn_cap), 32)

    per_k = _align32(block_m) + _NUM_B * _align32(block_n)  # fp8: 1 byte/elem
    block_k = min(_TILE_BUDGET_BYTES // per_k, _BK_MAX, k & ~(_BK_MIN - 1) or _BK_MIN)
    if block_n >= 128:
        block_k = min(block_k, _WIDE_N_BK_MAX if k >= _BK512_MIN_K else _TileBKMaxWide)
    # Keep BLOCK_K a power-of-two divisor of K: the K loop then tiles K
    # exactly, so the kb sweep ends on the k_blocks'th scale column.
    return block_m, block_n, min(max(_pow2_floor(block_k), _BK_MIN), k & -k)


# ----- upstream_repos/mojo_opset_prs/pr562_mojo_opset_kernels_npu_a5_triton_gmm_swiglu_quant.py#L77-L187 -----
# (dropped L77-L77)
@triton.jit(do_not_specialize=["M", "N", "K", "HALF_N", "NUM_GROUPS"])
def _gmm_swiglu_quant_kernel(
    x, weight, x_scale, weight_scale, y, y_scale, group_list,
    M, N, K, HALF_N, NUM_GROUPS,
    limit,
    HAS_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK_M: tl.constexpr,
):
    """y, y_scale = mxfp8_quant(silu(clamp(x @ W_g[:, :I])) * clamp(x @ W_g[:, I:])).

    Expert g owns rows [cumsum[g-1], cumsum[g]); m-blocks are group-relative
    and tail rows are masked at the group end.
    """
    K_GROUPS: tl.constexpr = BLOCK_K // 32
    N_GROUPS: tl.constexpr = BLOCK_N // 32

    pid_n = tl.program_id(axis=0)  # n-block over I (output cols)
    pid_c = tl.program_id(axis=1)  # m-chunk over flat (group, m-block) blocks
    half_n = HALF_N
    i_blocks = tl.cdiv(half_n, 32)
    k_blocks = tl.cdiv(K, 32)
    k_iters = tl.cdiv(K, BLOCK_K)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, K_GROUPS)
    n_mask = offs_n < half_n

    # Flat m-block space, group-major: this chunk covers [b_lo, b_hi); the
    # cumsum walk needs no host-side group sizes and stops once covered.
    b_lo = pid_c * CHUNK_M
    b_hi = b_lo + CHUNK_M
    g = 0
    start = 0
    flat = 0
    while (flat < b_hi) & (g < NUM_GROUPS):
        end = tl.load(group_list + g).to(tl.int32)
        blocks_g = tl.cdiv(end - start, BLOCK_M)
        flat_next = flat + blocks_g
        if flat_next > b_lo:
            # Expert bases in int64: E * K * N can exceed int32.
            w_g = weight + g.to(tl.int64) * K * N
            ws_g = weight_scale + g.to(tl.int64) * N * k_blocks
            for pid_m in range(tl.maximum(b_lo - flat, 0), tl.minimum(b_hi - flat, blocks_g)):
                offs_m = start + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = offs_m < end

                acc_act = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                acc_lin = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                # No K-axis masks: K % 32 == 0 is input-validated and BLOCK_K
                # divides K, so the kb sweep stays inside the scale k-axis.
                for k in range(0, k_iters):
                    k_ofs = k * BLOCK_K
                    kb = k * K_GROUPS + offs_kb
                    x_tile = tl.load(
                        x + offs_m[:, None] * K + (k_ofs + offs_k)[None, :],
                        mask=m_mask[:, None], other=0.0)
                    w1_tile = tl.load(
                        w_g + (k_ofs + offs_k)[:, None] * N + offs_n[None, :],
                        mask=n_mask[None, :], other=0.0)
                    # Second half (lin) at column n + I.
                    w2_tile = tl.load(
                        w_g + (k_ofs + offs_k)[:, None] * N + (half_n + offs_n)[None, :],
                        mask=n_mask[None, :], other=0.0)
                    xs_tile = tl.load(
                        x_scale + offs_m[:, None] * k_blocks + kb[None, :],
                        mask=m_mask[:, None], other=0)
                    ws1_tile = tl.load(
                        ws_g + offs_n[:, None] * k_blocks + kb[None, :],
                        mask=n_mask[:, None], other=0)
                    ws2_tile = tl.load(
                        ws_g + (half_n + offs_n)[:, None] * k_blocks + kb[None, :],
                        mask=n_mask[:, None], other=0)
                    tl.extra.cann.extension.compile_hint(x_tile, "dot_pad_only_k")
                    acc_act = tl.dot_scaled(x_tile, xs_tile, "e4m3", w1_tile,
                                            ws1_tile, "e4m3", acc=acc_act)
                    acc_lin = tl.dot_scaled(x_tile, xs_tile, "e4m3", w2_tile,
                                            ws2_tile, "e4m3", acc=acc_lin)

                act = acc_act
                lin = acc_lin
                if HAS_LIMIT:
                    act = tl.minimum(act, limit)
                    lin = tl.minimum(tl.maximum(lin, -limit), limit)
                s = act * tl.sigmoid(act) * lin
                s = tl.where(n_mask[None, :], s, 0.0)  # tail cols must not inflate amax
                # V3 numerics: quantize the BF16-rounded view of S.
                s = s.to(tl.bfloat16).to(tl.float32)

                # ---- MX dynamic quant, 32-element groups, OCP scale algorithm ----
                groups = s.reshape(BLOCK_M, N_GROUPS, 32)
                amax = tl.max(tl.abs(groups), axis=2)
                e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
                e = tl.maximum(e, -127.0)  # e8m0 encoding floor
                q = groups * tl.exp2(-e)[:, :, None]
                q = tl.minimum(tl.maximum(q, -448.0), 448.0)  # E4M3FN max, satfinite
                y_ptrs = y + offs_m[:, None] * half_n + offs_n[None, :]
                tl.store(y_ptrs, q.reshape(BLOCK_M, BLOCK_N).to(y.dtype.element_ty),
                         mask=m_mask[:, None] & n_mask[None, :])
                offs_gp = tl.arange(0, N_GROUPS)
                g_col = pid_n * N_GROUPS + offs_gp  # first column of group j is g_col * 32
                ys_ptrs = y_scale + offs_m[:, None] * i_blocks + g_col[None, :]
                tl.store(ys_ptrs, (e + 127.0).to(tl.int32).to(tl.uint8),
                         mask=m_mask[:, None] & (g_col[None, :] * 32 < half_n))
        flat = flat_next
        start = end
        g += 1


# ----- upstream_repos/mojo_opset_prs/pr562_mojo_opset_kernels_npu_a5_triton_gmm_swiglu_quant.py#L190-L230 -----
def _check_gmm_swiglu_quant_inputs(x, weight, weight_scale, x_scale, group_list, swiglu_limit):
    if x.dtype is not torch.float8_e4m3fn:
        raise ValueError("gmm_swiglu_quant x must be float8_e4m3fn.")
    if x.dim() < 1:
        raise ValueError("gmm_swiglu_quant input must have at least one dimension.")
    k = x.shape[-1]
    rows = x.numel() // k if k else 0
    e = weight.shape[0] if weight.dim() == 3 else 0
    if weight.dim() != 3 or weight.shape[1] != k or e < 1:
        raise ValueError(
            f"gmm_swiglu_quant weight must be [E, K, N]=[E>=1, {k}, N], got {list(weight.shape)}."
        )
    n = weight.shape[2]
    if n % 2:
        raise ValueError("gmm_swiglu_quant weight N must be even (two SwiGLU halves).")
    if k % 32:
        raise ValueError(
            f"gmm_swiglu_quant K must be a multiple of 32 (one MX group), got K={k}."
        )
    k_blocks = (k + 31) // 32
    if weight_scale.dim() != 3 or weight_scale.shape != (e, n, k_blocks) \
            or weight_scale.dtype not in (torch.uint8, torch.int8):
        raise ValueError(
            f"gmm_swiglu_quant weight_scale must be uint8/int8 e8m0 of shape [{e}, {n}, {k_blocks}] (N-major), "
            f"got {tuple(weight_scale.shape)} {weight_scale.dtype}."
        )
    if x_scale.dim() != 2 or x_scale.shape != (rows, k_blocks) \
            or x_scale.dtype not in (torch.uint8, torch.int8):
        raise ValueError(
            f"gmm_swiglu_quant x_scale must be uint8/int8 e8m0 of shape [{rows}, {k_blocks}], "
            f"got {tuple(x_scale.shape)} {x_scale.dtype}."
        )
    if group_list.dtype != torch.int64 or group_list.numel() != e:
        raise ValueError(
            f"gmm_swiglu_quant group_list must be int64 [{e}] (per-group row cumsum, "
            f"last == {rows})."
        )
    if not (x.device == weight.device == weight_scale.device == x_scale.device == group_list.device):
        raise ValueError("gmm_swiglu_quant tensors must share device.")
    if swiglu_limit < 0:
        raise ValueError("gmm_swiglu_quant swiglu_limit must be nonnegative.")



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== host launcher（照搬上游 gmm_swiglu_quant_fwd_impl 的启动逻辑）=====
# 上游用 mojo_opset 的 get_num_cores("cube") 决定是否分带，这里改用假定核数；
# band=True 强制走 CHUNK_M=_BAND_M 的分带路径。不包 torch.library.custom_op。
_CUBE_CORES_ASSUMED = 24


def _run_kernel(x, weight, weight_scale, x_scale, group_list, swiglu_limit=0.0, band=False):
    _check_gmm_swiglu_quant_inputs(x, weight, weight_scale, x_scale, group_list, swiglu_limit)
    k = x.shape[-1]
    e, _, n = weight.shape
    inter = n // 2
    rows = x.numel() // k
    x_2d = x.reshape(rows, k).contiguous()
    weight = weight.contiguous().view(e * k, n)
    x_scale = x_scale.view(torch.uint8).contiguous().view(rows, -1)
    weight_scale = weight_scale.view(torch.uint8).contiguous().view(-1)
    group_list = group_list.contiguous()

    rows_eff = max(rows // e, 1)
    if e > 1:
        rows_eff = min(triton.next_power_of_2(rows_eff), _BM_CAP)
    block_m, block_n, block_k = _stage_tiles(rows_eff, inter, k)

    y = x_2d.new_empty((rows, inter), dtype=torch.float8_e4m3fn)
    y_scale = x_2d.new_zeros((rows, triton.cdiv(inter, 32)), dtype=torch.uint8)
    num_pid_n = triton.cdiv(inter, block_n)
    chunk_m = _BAND_M if (band or num_pid_n >= _CUBE_CORES_ASSUMED) else 1
    m_blocks = min(rows, triton.cdiv(rows, block_m) + e - 1)
    _gmm_swiglu_quant_kernel[(num_pid_n, triton.cdiv(m_blocks, chunk_m))](
        x_2d, weight, x_scale, weight_scale, y, y_scale, group_list,
        rows, n, k, inter, e,
        float(swiglu_limit), swiglu_limit > 0.0,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, CHUNK_M=chunk_m,
    )
    return y, y_scale


# ===== PyTorch golden reference（纯 torch，按源码契约复算）=====
def _e8m0(scale_bytes):
    """e8m0 字节 -> 2^(byte - 127)。"""
    return torch.exp2(scale_bytes.to(torch.float32) - 127.0)


def _mx_quant(values):
    """[R, C] fp32 -> (e4m3 数据, e8m0 scale)：每 32 列一组，e = floor(log2(amax)) - 8。"""
    rows, cols = values.shape
    nblk = triton.cdiv(cols, 32)
    groups = F.pad(values, (0, nblk * 32 - cols)).reshape(rows, nblk, 32)
    amax = groups.abs().amax(dim=-1)
    e = torch.where(amax > 0, torch.floor(torch.log2(amax)) - 8.0, torch.full_like(amax, -127.0))
    e = e.clamp_(min=-127.0)
    q = (groups * torch.exp2(-e)[..., None]).clamp_(-448.0, 448.0)
    q = q.reshape(rows, nblk * 32)[:, :cols].to(torch.float8_e4m3fn)
    return q, (e + 127.0).to(torch.uint8)


def _make_inputs(rows, k, inter, group_rows, wstd, seed):
    """CPU 上构造最小合法输入：x/x_scale、weight [E,K,N] 与 N-major 的 weight_scale、group_list（行累加）。"""
    torch.manual_seed(seed)
    x, x_scale = _mx_quant(torch.randn(rows, k))
    e, n = len(group_rows), 2 * inter
    data, scales = _mx_quant(torch.randn(e * n, k) * wstd)
    weight = data.view(e, n, k).transpose(1, 2).contiguous()
    weight_scale = scales.view(e, n, triton.cdiv(k, 32)).contiguous()
    group_list = torch.cumsum(torch.tensor(group_rows, dtype=torch.int64), 0)
    return x, weight, weight_scale, x_scale, group_list


# ===== launcher / PyTorch golden / 泛化性测试 =====
def _golden(x, weight, weight_scale, x_scale, group_list, limit):
    """反量化 -> 按专家分组 FP32 GEMM -> SwiGLU（带 clamp）-> BF16 舍入 -> MX 量化。"""
    rows, k = x.shape
    inter = weight.shape[-1] // 2
    xd = x.to(torch.float32) * _e8m0(x_scale).repeat_interleave(32, dim=1)[:, :k]
    ys, y_scales, ss = [], [], []
    start = 0
    for g, end in enumerate(group_list.tolist()):
        end = int(end)
        if end > start:  # 空专家不产生行
            wd = weight[g].to(torch.float32) * _e8m0(weight_scale[g]).t().repeat_interleave(32, dim=0)[:k]
            c = xd[start:end] @ wd
            act, lin = c[:, :inter], c[:, inter:]
            if limit > 0:
                act = act.clamp(max=limit)
                lin = lin.clamp(min=-limit, max=limit)
            s = (act * torch.sigmoid(act) * lin).to(torch.bfloat16).to(torch.float32)
            y_g, ys_g = _mx_quant(s)
            ys.append(y_g)
            y_scales.append(ys_g)
            ss.append(s)
        start = end
    return torch.cat(ys), torch.cat(y_scales), torch.cat(ss)


def _code_rank(y):
    """E4M3FN 码字的单调序号：正码 0x00..0x7E -> 0..126，负码 0x80..0xFE -> -127..-1。"""
    codes = y.view(torch.uint8).to(torch.int16)
    return torch.where(codes >= 0x80, 127 - codes, codes)


def _assert_outputs(y, y_scale, gy, gy_scale, s):
    assert y.shape == gy.shape and y.dtype == torch.float8_e4m3fn
    assert y_scale.shape == gy_scale.shape and y_scale.dtype == torch.uint8
    rows, inter = s.shape
    nblk = triton.cdiv(inter, 32)
    # y_scale（元数据）逐组精确相等；仅当该组 amax 落在 2 的幂的 2^-7 邻域内允许 ±1 个指数步
    amax = F.pad(s, (0, nblk * 32 - inter)).reshape(rows, nblk, 32).abs().amax(-1)
    frac = torch.log2(amax.clamp(min=2 ** -126)).frac()
    near = (amax > 0) & ((frac < 2 ** -7) | (frac > 1 - 2 ** -7))
    sdiff = (y_scale.to(torch.int16) - gy_scale.to(torch.int16)).abs()
    assert not bool(((sdiff > 0) & ~near).any()), "y_scale 与 golden 不一致"
    assert not bool((sdiff > 1).any()), "y_scale 偏离超过 1 个指数步"
    # scale 相同的组：码字序号差 <= 1（源码语义允许的 1-LSB 量化误差）
    same = (y_scale == gy_scale).repeat_interleave(32, dim=1)[:, :inter]
    rdiff = (_code_rank(y) - _code_rank(gy)).abs()
    assert not bool((rdiff[same] > 1).any()), "y 码字超过 1 LSB"
    # 反量化值整体比较（覆盖 scale ±1 的组）；atol 取最大 scale 下的最小次正规步长
    deq = y.to(torch.float32) * _e8m0(y_scale).repeat_interleave(32, dim=1)[:, :inter]
    deq_g = gy.to(torch.float32) * _e8m0(gy_scale).repeat_interleave(32, dim=1)[:, :inter]
    assert bool(torch.isfinite(deq).all())
    torch.testing.assert_close(deq, deq_g, rtol=0.25, atol=float(_e8m0(gy_scale).max()) * 2 ** -9)


# rows, K, I=inter, 每专家行数, swiglu_limit, 强制分带, 权重 std, int8 scale 载体, seed
_CASES = [
    dict(rows=7, k=96, inter=48, groups=[7], limit=0.0, band=False, wstd=0.02, int8=False, seed=100),
    dict(rows=37, k=96, inter=48, groups=[37], limit=0.5, band=False, wstd=0.05, int8=False, seed=101),
    dict(rows=8, k=96, inter=48, groups=[3, 0, 5], limit=0.0, band=False, wstd=0.02, int8=True,
         seed=102),
    dict(rows=128, k=64, inter=160, groups=[128], limit=0.5, band=True, wstd=0.05, int8=False, seed=103),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_CASES[0], id="tail_rows_kloop_nolimit"),  # BLOCK_M=16/BLOCK_N=64/BLOCK_K=32
        pytest.param(_CASES[1], id="odd_rows_clamped"),  # 非 2 的幂 BLOCK_M=37，HAS_LIMIT=True
        pytest.param(_CASES[2], id="grouped_empty_expert_int8_scale"),  # E=3 含空专家
        pytest.param(_CASES[3], id="wide_i_band"),  # BLOCK_N=128 含列尾块，CHUNK_M=8
    ],
)
def test_gmm_swiglu_quant(case):
    inputs = _make_inputs(case["rows"], case["k"], case["inter"], case["groups"],
                          case["wstd"], case["seed"])
    gy, gy_scale, s = _golden(*inputs, case["limit"])
    dev = [t.to(DEVICE) for t in inputs]
    if case["int8"]:
        dev[2] = dev[2].view(torch.int8)
    y, y_scale = _run_kernel(*dev, swiglu_limit=case["limit"], band=case["band"])
    (torch.npu if DEVICE == "npu" else torch.cuda).synchronize()
    _assert_outputs(y.cpu(), y_scale.cpu(), gy, gy_scale, s)
