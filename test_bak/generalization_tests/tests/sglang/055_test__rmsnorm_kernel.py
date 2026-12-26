# SPDX-License-Identifier: Apache-2.0
"""_rmsnorm_kernel 的泛化性精度测试。

Source: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/diffusion/norm/h3_vae_fused_norm.py#L24
Local source: upstream_repos/sglang/python/sglang/kernels/ops/diffusion/norm/h3_vae_fused_norm.py#L24 (commit 28bf1376)
Semantics: H3 VAE 融合 RMSNorm：对 [rows, D] 的每一行，x 转 fp32 后计算 rstd=rsqrt(mean(x^2)+eps)，y=x*rstd*weight，按 OUT_KIND(0/1/2) 以 fp32/fp16/bf16 写出；BLOCK=next_pow2(D) 且 D<BLOCK 时用 mask 处理尾部。
Generalization: D=192/100（非 2 的幂含尾部 mask）、256、7（极小 D，num_warps=1）；输入 fp32/fp16/bf16，输出 fp32/bf16/fp16；2D 与 3D 输入；eps 1e-6/1e-5/1e-2。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 启动逻辑与上游 h3_vae_rmsnorm 一致（grid=(rows,)，num_warps=min(8,max(1,BLOCK//128))）。fp32 输出用 rtol/atol=1e-4（tl.rsqrt 与 torch.rsqrt 存在 ulp 级差异）；fp16/bf16 输出用 1e-2/2e-2（输出本身为低精度存储）。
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
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else ("cuda" if torch.cuda.is_available() else None)

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/sglang/python/sglang/kernels/ops/diffusion/norm/h3_vae_fused_norm.py#L23-L47 -----
@triton.jit
def _rmsnorm_kernel(
    out_ptr,
    x_ptr,
    weight_ptr,
    rows,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    OUT_KIND: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * weight
    if OUT_KIND == 1:
        y = y.to(tl.float16)
    elif OUT_KIND == 2:
        y = y.to(tl.bfloat16)
    tl.store(out_ptr + row * D + cols, y, mask=mask)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
_OUT_KIND = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def _launch_rmsnorm(hidden, weight, eps, out_dtype):
    """上游 h3_vae_rmsnorm 的启动逻辑：grid=(rows,)，BLOCK=next_pow2(D)。"""
    flat = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    rows, dim = flat.shape
    block = triton.next_power_of_2(dim)
    out = torch.empty((rows, dim), dtype=out_dtype, device=flat.device)
    _rmsnorm_kernel[(rows,)](
        out,
        flat,
        weight.contiguous(),
        rows,
        float(eps),
        D=dim,
        BLOCK=block,
        OUT_KIND=_OUT_KIND[out_dtype],
        num_warps=min(8, max(1, block // 128)),
    )
    return out.view(hidden.shape)


def _golden_rmsnorm(hidden, weight, eps, out_dtype):
    x = hidden.to(torch.float32)
    rstd = torch.rsqrt((x * x).sum(-1) / x.shape[-1] + eps)
    return (x * rstd.unsqueeze(-1) * weight.to(torch.float32)).to(out_dtype)


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(((5, 192), torch.float32, torch.float32, 1e-6), id="fp32_d192_tail"),
        pytest.param(((2, 3, 100), torch.float32, torch.bfloat16, 1e-5), id="fp32_to_bf16_3d_d100"),
        pytest.param(((7, 256), torch.float16, torch.float16, 1e-6), id="fp16_d256"),
        pytest.param(((1, 7), torch.bfloat16, torch.float32, 1e-2), id="bf16_to_fp32_tiny_d7"),
    ],
)
def test_rmsnorm_kernel(case):
    shape, in_dtype, out_dtype, eps = case
    gen = torch.Generator().manual_seed(255)
    hidden = torch.randn(*shape, generator=gen).to(in_dtype).to(torch.device(DEVICE))
    weight = (1.0 + 0.5 * torch.randn(shape[-1], generator=gen)).to(hidden.device)
    actual = _launch_rmsnorm(hidden, weight, eps, out_dtype)
    _sync()
    expected = _golden_rmsnorm(hidden.cpu(), weight.cpu(), eps, out_dtype)
    assert actual.shape == hidden.shape and actual.dtype == out_dtype
    assert torch.isfinite(actual.float()).all()
    rtol, atol = {
        torch.float32: (1e-4, 1e-4),
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (2e-2, 2e-2),
    }[out_dtype]
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
