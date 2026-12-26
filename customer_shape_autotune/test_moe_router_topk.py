# SPDX-License-Identifier: Apache-2.0
"""Q4-style single-kernel test for `moe_router_topk` (device=npu/cuda by fixture).

Source: https://github.com/XPU-Forces/mojo_opset/pull/576
  (`q1kernels/mojo_opset/functions/moe_router_topk.py`; provider kernels in
  `q1kernels/mojo_opset/kernels/{npu_a5_triton,npu_a2_triton,torch}/moe_router_topk.py`)
Upstream test (ported in this repo, whole file moved in unchanged - the upstream file
already covers a single kernel, so no splitting was needed):
  test_npu/upstream/test_mojo_pr576_moe_router_topk.py
Kernel / wrapper:
  q1kernels.mojo_opset.functions.moe_router_topk (public entry; dispatches to the
  A5 / A2 Triton providers or the torch reference via `implementation`).
Device:
  npu or cuda, resolved by the `accuracy_backend` fixture (skips on CPU hosts);
  provider-specific dispatch/fake-metadata/compile tests skip themselves off-NPU.
Semantics:
  Row-wise fp32 softmax over `num_experts` logits, top-k selection with the
  descending-value / ascending-index tie contract, fp32 renormalization cast back to
  the logits dtype. Upstream checks: bit-exact indices against the torch reference,
  fp32 dual reference for weights, value-multiset check for `torch.topk` ties,
  invalid-input ValueErrors, repeatability, dispatch grids and compile contract.
Cases:
  - accuracy/functional (all kept verbatim from upstream, each marked functiontest):
      * test_moe_router_topk_shapes (19 SHAPES: production Qwen3.5/Qwen3 shapes
        1..8192 tokens, E 1..4096, K 1..1024, bf16/fp16)
      * test_moe_router_topk_sensitive_distributions (3 distributions x 3 shapes x 2 dtypes)
      * test_moe_router_topk_indices_type (int32/int64)
      * test_moe_router_topk_tie_contract (all_equal/top_trio/k_boundary)
      * test_moe_router_topk_extreme_logits, test_moe_router_topk_strided_rows,
        test_moe_router_topk_empty_batch, test_moe_router_topk_rejects_requires_grad
      * test_moe_router_topk_rejects_invalid_inputs (9 contract cases)
      * test_moe_router_topk_repeatable (t300/t2048)
      * test_moe_router_topk_dispatch_paths (A5), test_moe_router_topk_dispatch_paths_a2,
        test_moe_router_topk_fake_metadata, test_moe_router_topk_compiled (eager/aot_eager)
  - performance: exactly one perftest-marked case
    `test_moe_router_topk_performance`, parametrized over a representative subset of
    the main accuracy case `SHAPES`: t256_e512_k10 (serving mid-batch),
    t2048_e512_k10 (Qwen3.5 prefill), t8192_e512_k10 (max production prefill),
    qwen3_t2048_e128_k8 (Qwen3 E=128) and fp16_e512_k10 (fp16 path). Inputs come from
    the upstream `_logits(..., seed=17)` helper built directly on the fixture-provided
    device (same seed/dtype/value range as the accuracy case); `fn_triton` only calls
    `functions.moe_router_topk(logits, top_k, implementation=implementation)` and is
    driven by `test_common.profiling_test(fn_triton, device, torch.device(device))`.
"""

import os
import sys

import pytest
import torch

from q1kernels.mojo_opset import functions
from q1kernels.mojo_opset import functions as F
from q1kernels.mojo_opset import preload
from q1kernels.mojo_opset.kernels.torch.moe_router_topk import moe_router_topk_fwd
from _checks import assert_close
from _checks import check_dual_reference
from _compile import compile_fullgraph

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# (num_tokens, num_experts, top_k, dtype): production shapes (Qwen3.5, Qwen3) and dispatch-bound shapes.
SHAPES = [
    (1, 512, 10, torch.bfloat16),
    (32, 512, 10, torch.bfloat16),
    (256, 512, 10, torch.bfloat16),
    (2048, 512, 10, torch.bfloat16),
    (8192, 512, 10, torch.bfloat16),
    (2048, 128, 8, torch.bfloat16),
    (256, 16, 8, torch.bfloat16),
    (256, 100, 10, torch.bfloat16),
    (256, 360, 10, torch.bfloat16),
    (256, 512, 1, torch.bfloat16),
    (64, 512, 512, torch.bfloat16),
    (2048, 1024, 10, torch.bfloat16),
    (64, 1024, 1024, torch.bfloat16),
    # (T >= 449, K >= 128) pins the UB row-block budget at its boundary (BLOCK_K = 512 rows
    # must halve R); E = 1 and E = 4096 pin the BLOCK_E extremes of the entry contract.
    (8192, 512, 128, torch.bfloat16),
    (449, 512, 512, torch.bfloat16),
    (4, 1, 1, torch.bfloat16),
    (64, 4096, 10, torch.bfloat16),
    (256, 512, 10, torch.float16),
    (256, 360, 10, torch.float16),
]


def _logits(num_tokens, num_experts, dtype, device, seed=0):
    torch.manual_seed(seed)
    return torch.randn(num_tokens, num_experts, dtype=dtype, device=device)


def _run(implementation, logits, top_k, indices_type=torch.int32):
    actual = F.moe_router_topk(logits, top_k, indices_type, implementation=implementation)
    expected = F.moe_router_topk(logits, top_k, indices_type, implementation="torch")
    assert torch.equal(actual[1].cpu(), expected[1].cpu()), "indices differ"
    assert_close(actual[0].cpu(), expected[0].cpu(), name="weights")
    # The fp32 golden bypasses the entry: its dtype whitelist rejects fp32 logits.
    check_dual_reference(
        F.moe_router_topk, (logits, top_k, indices_type),
        implementation=implementation, backward=False, golden_fn=moe_router_topk_fwd,
    )
    return actual


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens,num_experts,top_k,dtype", SHAPES,
                         ids=["t1_e512_k10", "t32_e512_k10", "t256_e512_k10", "t2048_e512_k10",
                              "t8192_e512_k10", "qwen3_t2048_e128_k8", "small_e16_k8", "e100_k10",
                              "e360_k10", "k1_e512", "k_eq_e_512", "e1024_k10", "e1024_k_eq_e",
                              "t8192_e512_k128", "t449_e512_k512", "e1_k1", "e4096_k10",
                              "fp16_e512_k10", "fp16_e360_k10"])
def test_moe_router_topk_shapes(accuracy_backend, num_tokens, num_experts, top_k, dtype):
    implementation, _, device = accuracy_backend
    logits = _logits(num_tokens, num_experts, dtype, device, seed=17)
    weights, indices = _run(implementation, logits, top_k)
    assert weights.shape == (num_tokens, top_k) and weights.dtype == dtype
    assert indices.shape == (num_tokens, top_k) and indices.dtype == torch.int32


def _sensitive_logits(num_tokens, num_experts, dtype, device, distribution, seed=37):
    torch.manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
    if distribution == "large-mean-small-var":
        # bf16 ulp at 256 / fp16 ulp at 128 collapses rows to a few distinct logits: large exact tie groups.
        mean, std = (256.0, 0.5) if dtype is torch.bfloat16 else (128.0, 2.0)
        logits = logits * std + mean
    elif distribution == "shifted-scales":
        row_scale = torch.empty(num_tokens, 1, dtype=torch.float32, device=device).uniform_(0.1, 10.0)
        row_shift = torch.empty(num_tokens, 1, dtype=torch.float32, device=device).uniform_(-20.0, 20.0)
        logits = logits * row_scale + row_shift
    else:  # few-dominant: 2-4 boosted experts per row saturate the softmax.
        counts = torch.randint(2, 5, (num_tokens,), device=device)
        draw = torch.rand(num_tokens, num_experts, device=device)
        ranks = draw.argsort(dim=-1, descending=True).argsort(dim=-1)
        boost = torch.rand(num_tokens, num_experts, device=device) * 20.0 + 20.0
        logits = logits + boost * (ranks < counts.unsqueeze(1))
    return logits.to(dtype)


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "distribution",
    ["large-mean-small-var", "shifted-scales", "few-dominant"],
    ids=["large_mean_small_var", "shifted_scales", "few_dominant"],
)
@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k",
    [(33, 512, 10), (128, 512, 10), (7, 128, 8)],
    ids=["t33_e512_k10", "t128_e512_k10", "t7_e128_k8"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_moe_router_topk_sensitive_distributions(accuracy_backend, dtype, num_tokens, num_experts, top_k, distribution):
    implementation, _, device = accuracy_backend
    logits = _sensitive_logits(num_tokens, num_experts, dtype, device, distribution)
    _run(implementation, logits, top_k)


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_moe_router_topk_indices_type(accuracy_backend, indices_type):
    implementation, _, device = accuracy_backend
    logits = _logits(64, 512, torch.bfloat16, device, seed=23)
    weights, indices = F.moe_router_topk(logits, 10, indices_type, implementation=implementation)
    assert indices.dtype == indices_type
    expected = F.moe_router_topk(logits, 10, indices_type, implementation="torch")
    assert torch.equal(indices.cpu(), expected[1].cpu())
    assert_close(weights.cpu(), expected[0].cpu(), name="weights")


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize("kind", ["all_equal", "top_trio", "k_boundary"], ids=["all", "trio", "boundary"])
def test_moe_router_topk_tie_contract(accuracy_backend, kind):
    implementation, _, device = accuracy_backend
    num_tokens, num_experts, top_k = 64, 512, 10
    logits = torch.zeros(num_tokens, num_experts, dtype=torch.bfloat16, device=device)
    if kind == "top_trio":
        logits[:, 5] = 1.0
        logits[:, 100] = 1.0
        logits[:, 300] = 1.0
    elif kind == "k_boundary":
        torch.manual_seed(29)
        logits += (torch.rand((num_tokens, num_experts), device=device) - 0.5).to(dtype=logits.dtype)
        probs = torch.nn.functional.softmax(logits.float(), dim=-1)
        kth = probs.topk(top_k, dim=-1).values[:, -1:]
        logits[:, 0] = kth[:, 0].to(logits.dtype)  # index 0 joins the K-th value's tie group
    weights, indices = _run(implementation, logits, top_k)
    probs = torch.nn.functional.softmax(logits.float(), dim=-1)
    for row in range(min(num_tokens, 8)):
        groups = {}
        for pos, expert in enumerate(indices[row].tolist()):
            groups.setdefault(probs[row, expert].item(), []).append(expert)
        for members in groups.values():
            assert members == sorted(members), f"tie group not ascending: {members}"
    ref_vals = probs.topk(top_k, dim=-1).values
    got_vals = probs.gather(1, indices.long())
    assert_close(got_vals, ref_vals, rtol=0, atol=0, name="tie value multiset")


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_extreme_logits(accuracy_backend):
    implementation, _, device = accuracy_backend
    logits = torch.zeros(64, 512, dtype=torch.bfloat16, device=device)
    logits[:, 7] = 3.0e38
    logits[:, 9] = -3.0e38
    logits += torch.randn(64, 512, device=device).to(dtype=logits.dtype)
    weights, indices = _run(implementation, logits, 10)
    assert indices[0, 0].item() == 7
    assert float(weights.float().max()) > 0.99


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_strided_rows(accuracy_backend):
    implementation, _, device = accuracy_backend
    backing = torch.randn(64, 512 + 16, dtype=torch.bfloat16, device=device)
    logits = backing[:, :512]
    assert logits.stride(0) == 528 and logits.stride(1) == 1
    _run(implementation, logits, 10)


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_empty_batch(accuracy_backend):
    implementation, _, device = accuracy_backend
    logits = torch.zeros(0, 512, dtype=torch.bfloat16, device=device)
    weights, indices = F.moe_router_topk(logits, 10, implementation=implementation)
    ref_weights, ref_indices = F.moe_router_topk(logits, 10, implementation="torch")
    assert weights.shape == ref_weights.shape and weights.dtype == ref_weights.dtype
    assert indices.shape == ref_indices.shape and indices.dtype == ref_indices.dtype


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_rejects_requires_grad(accuracy_backend):
    implementation, _, device = accuracy_backend
    logits = torch.randn(64, 512, dtype=torch.bfloat16, device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.moe_router_topk(logits, 10, implementation=implementation)


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "broken,match",
    [
        ("ndim", "router_logits must be a bf16/fp16"),
        ("dtype", "router_logits must be a bf16/fp16"),
        ("col_stride", "router_logits must have unit column stride"),
        ("experts_zero", "num_experts must lie in"),
        ("experts_big", "num_experts must lie in"),
        ("k_zero", "top_k must be an int in"),
        ("k_big", "top_k must be an int in"),
        ("k_float", "top_k must be an int in"),
        ("indices_type", "indices_type must be torch.int32 or torch.int64"),
    ],
)
def test_moe_router_topk_rejects_invalid_inputs(accuracy_backend, broken, match):
    implementation, _, device = accuracy_backend
    logits = torch.randn(64, 512, dtype=torch.bfloat16, device=device)
    args = {"router_logits": logits, "top_k": 10, "indices_type": torch.int32, "implementation": implementation}
    if broken == "ndim":
        args["router_logits"] = logits.flatten()
    elif broken == "dtype":
        args["router_logits"] = logits.float()
    elif broken == "col_stride":
        args["router_logits"] = torch.randn(64, 1024, dtype=torch.bfloat16, device=device)[:, ::2]
    elif broken == "experts_zero":
        args["router_logits"] = logits[:, :0]
    elif broken == "experts_big":
        args["router_logits"] = torch.randn(2, 4097, dtype=torch.bfloat16, device=device)
    elif broken == "k_zero":
        args["top_k"] = 0
    elif broken == "k_big":
        args["top_k"] = 513
    elif broken == "k_float":
        args["top_k"] = 10.0
    elif broken == "indices_type":
        args["indices_type"] = torch.int16
    with pytest.raises(ValueError, match=match):
        F.moe_router_topk(**args)


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.bitwise
@pytest.mark.parametrize("num_tokens", [300, 2048], ids=["t300", "t2048"])
def test_moe_router_topk_repeatable(accuracy_backend, num_tokens):
    implementation, _, device = accuracy_backend
    logits = _logits(num_tokens, 512, torch.bfloat16, device, seed=31)
    w1, i1 = F.moe_router_topk(logits, 10, implementation=implementation)
    w2, i2 = F.moe_router_topk(logits, 10, implementation=implementation)
    assert torch.equal(w1.cpu(), w2.cpu()) and torch.equal(i1.cpu(), i2.cpu())


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_dispatch_paths(accuracy_backend, monkeypatch):
    import triton

    import q1kernels.mojo_opset.kernels.npu_a5_triton.moe_router_topk as provider

    implementation, target, device = accuracy_backend
    if target != "npu.a5" or implementation not in (None, "triton"):
        pytest.skip("launch recorder targets the A5 provider module")
    launches = []

    class Recorder:
        def __getitem__(self, grid):
            def record(*args, **kwargs):
                # positional: (logits, row_stride, weights, w_stride, indices, i_stride, num_rows, num_experts, top_k)
                launches.append((tuple(grid), args[1], args[7], args[8]))

            return record

    monkeypatch.setattr(provider, "_moe_router_topk_kernel", Recorder())
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = int(properties["num_vectorcore"])

    for num_tokens in (1, 15, 16, 17, cores, cores * 2):
        logits = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
        F.moe_router_topk(logits, 10, implementation=implementation)
    # (1, 15, 16, 17, cores) -> one program per token; 2 * cores -> R = 2, full grid.
    expected = [1, 15, 16, 17, cores, cores]
    assert [la[0][0] for la in launches] == expected, launches
    assert all(la[1] == 512 and la[2] == 512 and la[3] == 10 for la in launches)

    # Strided rows launch directly: the recorded row stride is the padded view's stride, and
    # a .contiguous() copy at the entry would collapse it to num_experts.
    backing = torch.randn(16, 512 + 16, dtype=torch.bfloat16, device=device)
    strided = backing[:, :512]
    assert strided.stride(0) == 528 and strided.stride(1) == 1
    F.moe_router_topk(strided, 10, implementation=implementation)
    assert launches[-1] == ((16,), 528, 512, 10), launches[-1]


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_dispatch_paths_a2(accuracy_backend, monkeypatch):
    import triton

    import q1kernels.mojo_opset.kernels.npu_a2_triton.moe_router_topk as provider

    implementation, target, device = accuracy_backend
    if target != "npu.a2" or implementation not in (None, "triton"):
        pytest.skip("launch recorder targets the A2 provider module")
    launches = []

    class Recorder:
        def __getitem__(self, grid):
            def record(*args, **kwargs):
                # positional: (logits, row_stride, weights, w_stride, indices, i_stride, num_rows, num_experts, top_k)
                launches.append((tuple(grid), args[1], args[7], args[8]))

            return record

    monkeypatch.setattr(provider, "_moe_router_topk_kernel", Recorder())
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = int(properties["num_vectorcore"])

    for num_tokens in (1, cores, cores * 2):
        logits = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
        F.moe_router_topk(logits, 10, implementation=implementation)
        assert launches[-1][0][0] <= cores, launches[-1]
        assert launches[-1][1] == 512, launches[-1]

    # Same stride assertion as the A5 recorder: a padded row-strided view reaches the kernel
    # with its real row stride instead of a contiguous re-pack.
    backing = torch.randn(16, 512 + 16, dtype=torch.bfloat16, device=device)
    strided = backing[:, :512]
    assert strided.stride(0) == 528 and strided.stride(1) == 1
    F.moe_router_topk(strided, 10, implementation=implementation)
    assert launches[-1] == ((16,), 528, 512, 10), launches[-1]
    assert all(la[2] == 512 and la[3] == 10 for la in launches)


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a"):
        pytest.skip("NPU Triton fake metadata")
    preload("moe_router_topk", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    logits = torch.randn(32, 512, dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        namespace.moe_router_topk_fwd.default,
        (logits, 10, torch.int32),
    )


@pytest.mark.functiontest
@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_moe_router_topk_compiled(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    # Compilation cannot load a kernel binding: preload it like the other operators' compile tests.
    preload("moe_router_topk", implementation=implementation)
    logits = torch.randn(256, 512, dtype=torch.bfloat16, device=device)

    def run(x):
        return F.moe_router_topk(x, 10, implementation=implementation)

    weights, indices = compile_fullgraph(run, backend=backend)(logits)
    expected = F.moe_router_topk(logits, 10, implementation="torch")
    assert torch.equal(indices.cpu(), expected[1].cpu())
    assert_close(weights.cpu(), expected[0].cpu(), name="weights")


# (num_tokens, num_experts, top_k, dtype): 上游主精度用例 SHAPES 的代表性子集（见文件头 docstring）：
# t256_e512_k10 / t2048_e512_k10 / t8192_e512_k10 / qwen3_t2048_e128_k8 / fp16_e512_k10。
PERF_CASES = [
    (256, 512, 10, torch.bfloat16),
    (2048, 512, 10, torch.bfloat16),
    (8192, 512, 10, torch.bfloat16),
    (2048, 128, 8, torch.bfloat16),
    (256, 512, 10, torch.float16),
]


@pytest.mark.perftest
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k,dtype",
    PERF_CASES,
    ids=["perf_t256_e512_k10", "perf_t2048_e512_k10", "perf_t8192_e512_k10",
         "perf_qwen3_t2048_e128_k8", "perf_fp16_e512_k10"],
)
def test_moe_router_topk_performance(accuracy_backend, num_tokens, num_experts, top_k, dtype):
    implementation, _, device = accuracy_backend
    logits = _logits(num_tokens, num_experts, dtype, device, seed=17)

    def fn_triton():
        functions.moe_router_topk(logits, top_k, implementation=implementation)

    fn_triton()  # 预热（首次调用触发编译/加载 provider）后再进入 profiler
    _profiling_test(fn_triton, device, torch.device(device))
