# SPDX-License-Identifier: Apache-2.0
"""_situ_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/diffusion/activation/situ_softcap_mul_bitexact.py#L100
Local source: upstream_repos/sglang/python/sglang/kernels/ops/diffusion/activation/situ_softcap_mul_bitexact.py#L100 (commit 28bf1376)
上游参考: test_bak/upstream_cuda/sglang__test_activation.py
  （归档的 sglang CUDA 专用链接测试，从 sglang 导入 fused_situ_softcap_mul_bitexact /
  can_use_fused_situ_softcap_mul 并覆盖整条 activation 链路，无法拆成单 kernel 用例，
  故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/sglang/057_test__situ_kernel.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: MOSSImage SiTU 激活 bitexact 核：对 bf16 [B,S,D] 的 hidden/gate，逐步以 BF16 RNE 舍入计算 gate_factor=4*tanh(gate/4)*sigmoid(gate) 与 hidden_factor=25*tanh(hidden/25)，输出二者 fp32 乘积（写入 bf16 输出时再舍入）；hidden 或 gate 为 NaN 时输出 NaN；支持带行步长的打包 FFN 投影（hidden/gate 为同一张量的两半）。
Generalization: D=128/64/33；BLOCK=1024/256（含尾部 mask）；dense 与 packed（stride(1)=2D）两种行布局；输入幅度放大到 ±20 以覆盖 tanh/sigmoid 饱和区；含 NaN 输入分支。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: CUDA 专用：mul_rn_f32 使用 PTX inline asm（mul.rn.f32），_tanh_bf16 依赖 triton.language.extra.cuda.libdevice；测试内对无 CUDA 的设备 pytest.skip。启动参数（grid=cdiv(numel,BLOCK)、行步长、enable_fp_fusion=False）与上游直算路径一致。golden 按源码逐步用整数 RNE 复现 BF16 舍入；由于 libdevice.tanh/tl.sigmoid 与 torch 存在 ulp 级差异可能翻转一次 BF16 舍入边界，容差取 rtol=1e-2、atol=1e-6。
Performance case: 恰好一个 @pytest.mark.perftest 用例 test_situ_kernel_performance，
  参数化与精度用例完全一致（同一 _CASES 列表：同 shape、同数量、同顺序）；
  输入按精度用例的构造方式（同 seed=257/dtype/数值范围）直接建在目标设备上，
  fn_triton 只调用 _launch_situ launcher（不含 golden/断言），预热一次后统一交给
  test_common.profiling_test(fn_triton, "cuda", torch.device(DEVICE)) 采集；
  _profiling_test 不可用或 CUDA 不可用时 skip。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
try:
    from triton.language.extra.cuda import libdevice
except Exception:  # CUDA-only libdevice; the test skips on non-CUDA devices
    libdevice = None

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else ("cuda" if torch.cuda.is_available() else None)

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/sglang/python/sglang/kernels/ops/diffusion/activation/situ_softcap_mul_bitexact.py#L90-L132 -----
@triton.jit
def _tanh_bf16(value):
    # tanh(x) rounds back to x in this range. Avoid libdevice's FTZ path so
    # BF16 subnormals retain the same value as aten's tanh kernel.
    return round_bf16_to_fp32(
        tl.where(tl.abs(value) < 1.0e-4, value, libdevice.tanh(value))
    )


@triton.jit
def _situ_kernel(
    out_ptr,
    hidden_ptr,
    gate_ptr,
    numel,
    hidden_row_stride,
    gate_row_stride,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    rows, cols = offsets // DIM, offsets % DIM
    hidden = tl.load(
        hidden_ptr + rows * hidden_row_stride + cols, mask=mask, other=0.0
    ).to(tl.float32)
    gate = tl.load(gate_ptr + rows * gate_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )

    # Explicit non-FTZ multiplies also preserve subnormal intermediate values.
    gate_quarter = round_bf16_to_fp32(mul_rn_f32(gate, 0.25))
    gate_tanh = _tanh_bf16(gate_quarter)
    gate_scaled = round_bf16_to_fp32(mul_rn_f32(gate_tanh, 4.0))
    gate_sigmoid = round_bf16_to_fp32(tl.sigmoid(gate))
    gate_factor = round_bf16_to_fp32(mul_rn_f32(gate_scaled, gate_sigmoid))
    # This reciprocal and BF16 boundary match the eager scalar division.
    hidden_scaled = round_bf16_to_fp32(mul_rn_f32(hidden, 1.0 / 25.0))
    hidden_factor = round_bf16_to_fp32(mul_rn_f32(25.0, _tanh_bf16(hidden_scaled)))
    result = mul_rn_f32(gate_factor, hidden_factor)
    # The integer BF16 rounding helper is for finite values; preserve NaNs.
    result = tl.where((hidden == hidden) & (gate == gate), result, float("nan"))
    tl.store(out_ptr + offsets, result, mask=mask)


# ----- upstream_repos/sglang/python/sglang/kernels/numerics.py#L10-L29 -----
@triton.jit
def round_bf16_to_fp32(value):
    """RNE-round fp32 to bf16 precision while keeping an fp32 register."""
    bits = value.to(tl.int32, bitcast=True)
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded_bits = (bits + rounding_bias) & -65536
    return rounded_bits.to(tl.float32, bitcast=True)


@triton.jit
def mul_rn_f32(x, y):
    """Opaque correctly-rounded fp32 multiply that blocks FMA contraction."""
    return tl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch_situ(hidden, gate, block):
    """上游 fused_situ_softcap_mul_bitexact 的直算路径（numel < 65536 不走查表）。"""
    out = torch.empty(
        hidden.shape, dtype=hidden.dtype, device=hidden.device,
        memory_format=torch.contiguous_format,
    )
    numel = hidden.numel()
    _situ_kernel[(triton.cdiv(numel, block),)](
        out,
        hidden,
        gate,
        numel,
        hidden.stride(1),
        gate.stride(1),
        DIM=hidden.shape[-1],
        BLOCK=block,
        enable_fp_fusion=False,
    )
    return out


def _rb(value):
    """round_bf16_to_fp32 的整数 RNE 实现。"""
    bits = value.contiguous().view(torch.int32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & -65536).view(torch.float32)


def _tanh_bf16(value):
    return _rb(torch.where(value.abs() < 1.0e-4, value, torch.tanh(value)))


def _golden_situ(hidden, gate):
    """按源码的逐步 BF16 舍入复算 4*tanh(gate/4)*sigmoid(gate) * 25*tanh(hidden/25)。"""
    h, g = hidden.to(torch.float32), gate.to(torch.float32)
    gate_scaled = _rb(_tanh_bf16(_rb(g * 0.25)) * 4.0)
    gate_factor = _rb(gate_scaled * _rb(torch.sigmoid(g)))
    hidden_factor = _rb(25.0 * _tanh_bf16(_rb(h * (1.0 / 25.0))))
    result = gate_factor * hidden_factor
    return torch.where(
        torch.isnan(h) | torch.isnan(g), torch.full_like(result, float("nan")), result
    )


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(((1, 33, 128), 1024, False, False), id="dense_d128_block1024_tail"),
        pytest.param(((2, 5, 64), 256, True, False), id="packed_d64_block256"),
        pytest.param(((1, 2, 33), 1024, False, True), id="dense_d33_nan_masked"),
    ],
)
def test_situ_kernel(case):
    if not torch.cuda.is_available():
        pytest.skip("CUDA-only kernel: PTX mul.rn.f32 (tl.inline_asm_elementwise) + libdevice.tanh")
    shape, block, packed, with_nan = case
    gen = torch.Generator().manual_seed(257)
    b, s, d = shape
    if packed:
        proj = (torch.randn(b, s, 2 * d, generator=gen) * 4.0).to(torch.bfloat16).cuda()
        hidden, gate = proj[..., :d], proj[..., d:]
    else:
        hidden = (torch.randn(b, s, d, generator=gen) * 4.0).to(torch.bfloat16).cuda()
        gate = (torch.randn(b, s, d, generator=gen) * 4.0).to(torch.bfloat16).cuda()
    if with_nan:
        hidden.view(-1)[0] = float("nan")
    actual = _launch_situ(hidden, gate, block)
    torch.cuda.synchronize()
    expected = _golden_situ(hidden.cpu(), gate.cpu()).to(torch.bfloat16)
    assert actual.shape == hidden.shape and actual.dtype == torch.bfloat16
    if not with_nan:
        assert torch.isfinite(actual.float()).all()
    # 输出为两个 BF16 因子的乘积再舍入到 BF16；libdevice.tanh/tl.sigmoid 与 torch 有 ulp 级差异，
    # 可能翻转一次 BF16 舍入边界，故用 rtol=1e-2（约 2 个 BF16 ulp）。
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-6, equal_nan=True)


# ---------------------------------------------------------------------------
# 性能用例：复用 Q1TritonKernel/test_common.py 的 profiling_test（Q4 格式）
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# 必须与精度用例的 parametrize 完全一致：同 shape、同数量、同顺序
_CASES = [
    pytest.param(((1, 33, 128), 1024, False, False), id="dense_d128_block1024_tail"),
    pytest.param(((2, 5, 64), 256, True, False), id="packed_d64_block256"),
    pytest.param(((1, 2, 33), 1024, False, True), id="dense_d33_nan_masked"),
]


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（同 seed=257/dtype/数值范围）直接建在目标设备上。"""
    shape, block, packed, with_nan = case
    b, s, d = shape
    torch.manual_seed(257)
    if packed:
        proj = (torch.randn(b, s, 2 * d, device=device) * 4.0).to(torch.bfloat16)
        hidden, gate = proj[..., :d], proj[..., d:]
    else:
        hidden = (torch.randn(b, s, d, device=device) * 4.0).to(torch.bfloat16)
        gate = (torch.randn(b, s, d, device=device) * 4.0).to(torch.bfloat16)
    if with_nan:
        hidden.view(-1)[0] = float("nan")
    return hidden, gate, block


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-only kernel: PTX mul.rn.f32 (tl.inline_asm_elementwise) + libdevice.tanh",
)
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_situ_kernel_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_situ。"""
    if _profiling_test is None or not torch.cuda.is_available():
        pytest.skip("profiling_test unavailable or CUDA device unavailable")
    device = torch.device(DEVICE)
    hidden, gate, block = _make_perf_inputs(case, device)

    def fn_triton():
        _launch_situ(hidden, gate, block)

    fn_triton()  # 预热一次（完成 JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, "cuda", device)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
