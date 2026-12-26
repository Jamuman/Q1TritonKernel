# ---------------------------------------------------------------------------
# 性能测试：复用 Q1TritonKernel/test_common.py 的 profiling_test
#   NPU  -> torch_npu.profiler，产出 ./result_dir/.../kernel_details.csv
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
#
# 模板用法：复制到目标脚本的 __main__ 之前，替换 kernel_launcher 与输入构造。
# 用例必须直接复用精度用例的 TEST_CASES，不要自行构造 shape。
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None

# 必须与精度用例的 TEST_CASES 完全一致：不新增、不裁剪、不缩放
PERF_CASES = TEST_CASES


def _make_perf_inputs(a, b, device):
    torch.manual_seed(1234)  # 固定种子，保证不同平台输入一致
    x = torch.randn(a, b, device=device, dtype=torch.bfloat16)
    # ... 其余输入与精度用例保持相同 dtype / 数值范围
    return x


def run_perf_case(a, b):
    device = get_device()
    inputs = _make_perf_inputs(a, b, device)

    def fn_triton():
        kernel_launcher(*(inputs,))

    # kernel 带 @triton.autotune 时保留此行，避免调优开销混入采集
    fn_triton()
    _profiling_test(fn_triton, device.type, device)


if pytest is not None:
    @pytest.mark.skipif(get_device().type == "cpu", reason="需要 NPU/GPU 加速器")
    @pytest.mark.skipif(
        _profiling_test is None,
        reason="无法从 test_common 导入 profiling_test",
    )
    @pytest.mark.parametrize(
        "a, b",
        [pytest.param(*case, id="perf_a{}_b{}".format(*case)) for case in PERF_CASES],
    )
    def test_kernel_name_performance(a, b):
        run_perf_case(a, b)
