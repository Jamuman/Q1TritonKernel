# SPDX-License-Identifier: Apache-2.0
"""_silu_mul_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/beam/nvidia/activation.py#L11
Local source: upstream_repos/vllm/vllm/models/beam/nvidia/activation.py#L11
Semantics: SiLU×mul 逐元素核（beam nvidia 路径）。输入 X 最后一维为 2*width，
    每行前 width 个元素为 gate，后 width 个元素为 up；输出 Y 最后一维 width：
        act = gate / (1 + exp(-gate))   # fp32，div_rn + libdevice.exp
        out = cast_dtype(act * up)      # fp32 中相乘，仅乘积按输入 dtype 舍入
    即 out = silu(gate) * up，与输入同 dtype。上游 launcher beam_silu_mul 以
    BLOCK=1024 摊平输出元素，enable_fp_fusion=False。
Generalization: 3 个变体覆盖：fp32 小规模非 2 的幂 width=15（单 program + tail
    mask）、fp16 多 program（width=513，输出 1026 元素 -> 2 program，含 2 元素
    尾部）、bf16 恰好整块边界（width=1024，输出 1024 元素 -> 1 program 无 tail）；
    同时覆盖不同 dtype（fp32/fp16/bf16）与输入幅度（scale）。
Device: cuda（仅 CUDA；无 CUDA 时 skip）
Notes:
    - kernel 与 launcher 逐行照搬源码（仅把 vllm.triton_utils.tldevice 改为
      triton.language.extra.libdevice，并调整为上表中分配的 CUDA 设备选择）。
    - 容差：kernel 在 fp32 做 silu 与乘法，仅最后存回输入 dtype；fp32 用
      rtol=atol=1e-4（torch.sigmoid 与 libdevice.exp 的差异远小于该值），
      fp16 用 rtol=atol=1e-3，bf16 用 rtol=atol=1e-2（均为输出低精度舍入 1 ulp
      级别，并非全局放宽）。
"""

import sys

import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（分配要求 device=cuda）=====
def _select_device():
    return "cuda" if torch.cuda.is_available() else None


DEVICE = _select_device()

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU"),
]


# ===== 被测算子（逐行照搬本地源码）=====
# 来源: vllm/models/beam/nvidia/activation.py L10-L17
@triton.jit(do_not_specialize=["size"])
def _silu_mul_kernel(X, Y, size, width: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    src = i // width * (2 * width) + i % width
    gate = tl.load(X + src, i < size, other=0).to(tl.float32)
    up = tl.load(X + src + width, i < size, other=0).to(tl.float32)
    act = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    tl.store(Y + i, act * up, i < size)


# 来源: vllm/models/beam/nvidia/activation.py L20-L28（host launcher）
def beam_silu_mul(x: torch.Tensor) -> torch.Tensor:
    """Compute SiLU and multiplication in FP32, rounding only the product."""
    width = x.shape[-1] // 2
    output = torch.empty((*x.shape[:-1], width), dtype=x.dtype, device=x.device)
    if output.numel():
        _silu_mul_kernel[(triton.cdiv(output.numel(), 1024),)](
            x, output, output.numel(), width, 1024, enable_fp_fusion=False
        )
    return output


# ===== PyTorch golden reference =====
def _golden_silu_mul(x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1] // 2
    xf = x.float()
    gate = xf[..., :width]
    up = xf[..., width:]
    out = (gate * torch.sigmoid(gate)) * up
    return out.to(x.dtype)


# ===== 泛化性测试 =====
_CASES = [
    pytest.param(
        dict(shape=(3, 30), dtype=torch.float32, scale=1.0, seed=561),
        id="fp32_small_non_pow2_tail",
    ),
    pytest.param(
        dict(shape=(2, 1026), dtype=torch.float16, scale=1.5, seed=562),
        id="fp16_multi_program_tail",
    ),
    pytest.param(
        dict(shape=(1, 2048), dtype=torch.bfloat16, scale=1.0, seed=563),
        id="bf16_exact_block_boundary",
    ),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=12)
@pytest.mark.parametrize("case", _CASES)
def test_silu_mul_kernel(case):
    dev = DEVICE
    dtype = case["dtype"]
    torch.manual_seed(case["seed"])
    x = (torch.randn(case["shape"], dtype=torch.float32) * case["scale"]).to(dtype).to(dev)

    out = beam_silu_mul(x)
    ref = _golden_silu_mul(x)
    torch.cuda.synchronize()

    assert out.shape == ref.shape
    assert out.dtype == dtype
    assert torch.isfinite(out.float()).all()
    if dtype == torch.float32:
        rtol, atol = 1e-4, 1e-4
    elif dtype == torch.float16:
        rtol, atol = 1e-3, 1e-3
    else:
        rtol, atol = 1e-2, 1e-2
    torch.testing.assert_close(out.float(), ref.float(), rtol=rtol, atol=atol)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
