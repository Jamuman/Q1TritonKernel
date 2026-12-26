# Q1TritonKernel → Q4TritonKernel 格式改造规范（subagent 共用）

## 目标
把 Q1 测试文件改成 Q4 测试仓（`customer_shape_autotune/`）的格式：**每个 kernel 一个测试文件**，
放在 `Q1TritonKernel/customer_shape_autotune/test_<kernel>.py`，包含精度用例（`@pytest.mark.functiontest`）
和性能用例（`@pytest.mark.perftest`，统一调用 `test_common.profiling_test`）。

- 仓库根：`C:\Users\li183\Documents\Trae-CN\temp_20261224_01\Q1TritonKernel`
- Q4 参考样例（只读）：
  `C:\Users\li183\AppData\Local\Temp\q4_ref\extracted\Q4TritonKernel-main\customer_shape_autotune\test_fused_beta_sigmoid_fwd_kernel.py`
- 性能用例规范：`Q1TritonKernel/.trae/skills/triton-perf-case/SKILL.md` 与 `assets/perf_case_template.py`
- 公共工具：`Q1TritonKernel/test_common.py` 的 `profiling_test(fn_triton, device_type, device)`
- 现有 `customer_shape_autotune/conftest.py` 已提供 `accuracy_backend` 夹具（返回 `("triton", target, "npu")`），
  `_checks.py` / `_compile.py` / `_dual_cache.py` / `gdn_recoverssm_test_utils.py` / `hy4_dfly_test_utils.py` /
  `suffix_test_utils.py` 已拷到 `customer_shape_autotune/`，可直接 `from _checks import ...`。

## 统一的文件要求
1. **文件名**：`customer_shape_autotune/test_<kernel>.py`，`<kernel>` 用分配给我的 kernel 名（保留前导下划线，如 `test__score_paged_pool.py`）。
2. **只测一个 kernel**：文件只有一个被测算子；可以保留上游封装函数（wrapper）和辅助函数，但不要加入其他 kernel 的测试。
3. **精度用例**：
   - 优先使用表格链接上游仓已有测试用例（`test_npu/upstream/<上游测试>.py`，已移植且依赖 `q1kernels/`）；
     上游测试里针对该 kernel 的用例全部保留（断言、容差、参数化不得放宽或删除）；如上游测试文件覆盖多个 kernel，
     只保留/整理属于本 kernel 的用例及它们需要的辅助函数。
   - 如果上游测试无法拆成单 kernel（例如只通过整条 kernel 链的 wrapper 测），退回使用已有的单 kernel 泛化测试
     （`test_npu/<编号>_test_<kernel>.py` 或 `test_bak/generalization_tests/tests/<repo>/<编号>_test_<kernel>.py`），
     在文件头 docstring 写明上游测试路径与退回原因。
   - 精度用例统一加 `@pytest.mark.functiontest`（上游原用例已有 `@pytest.mark.accuracy`/`api` 等可保留）。
   - 保留原有的设备选择逻辑（`DEVICE`/skipif，禁止 CPU 假通过）；上游测试用 `accuracy_backend` 夹具的直接沿用。
4. **性能用例**（必须恰好一个 `def test_*performance*` 函数）：
   - `@pytest.mark.perftest`，参数化用例与精度用例完全一致（同 shape、同数量、同顺序）。
   - 顶部（`__main__` 之前）按 SKILL.md 追加：
     ```python
     _PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
     if _PARENT_DIR not in sys.path:
         sys.path.insert(0, _PARENT_DIR)
     try:
         from test_common import profiling_test as _profiling_test
     except Exception:
         _profiling_test = None
     ```
     文件里若已有 `import os/sys` 则复用；没有则补。
   - 输入构造复用精度用例的构造方式（相同 seed/dtype/范围，张量直接建在目标设备上）。
   - `fn_triton` 只调用被测 kernel/wrapper（不含 golden、断言、比较）；kernel 若带 `@triton.autotune`，先调一次热身。
   - 调用 `_profiling_test(fn_triton, device_type, torch.device(device_type))`；`device_type` 为 `"npu"` 或 `"cuda"`。
   - 性能用例加 `skipif`：`_profiling_test is None` 或设备不可用（与精度用例相同的 skip 条件）时跳过。
   - 不要在性能用例里断言耗时、不要自己写计时或 `torch.profiler`。
5. **禁止**：
   - 修改 `q1kernels/`、`test_npu/`、`test_bak/`、`test_common.py`、`pytest.ini`、`tools/`、`conftest.py`；
   - `import vllm` / `vllm_ascend` / `fla` / `verl` / `mojo_opset` 原包（白名单：torch、torch_npu、numpy、triton、pytest、yaml、标准库、`q1kernels.*`、同目录辅助文件）；
   - 新增其他 `test_*.py` 文件；只创建/修改分配给你的那一个文件。
6. 文件头 docstring 写清：Source（表格链接）、上游测试来源（本仓路径）、被测 kernel 名、设备要求、性能用例说明。

## 自检（完成后必须执行）
```bash
wsl python3 -c "import ast,sys; ast.parse(open(sys.argv[1], encoding='utf-8').read()); print('SYNTAX_OK')" /mnt/c/Users/li183/Documents/Trae-CN/temp_20261224_01/Q1TritonKernel/customer_shape_autotune/<文件名>
```
再确认文件里有且仅有一个 `@pytest.mark.perftest`、一个 `def test_...performance`、精度用例有 `@pytest.mark.functiontest`；
没有禁止的上游包 import。本机无 torch/triton/NPU，不能实跑，不要尝试运行 pytest。

## 反馈格式（≤15 行，不要粘贴代码、不要贴大段文件内容）
1) 创建的文件路径；2) 精度用例来源（上游路径/泛化测试路径，以及是否发生拆分或退回）；3) 精度用例数量与关键参数化；
4) 性能用例调用的 launcher 及 device_type；5) 语法自检结果；6) 已知风险/未能确认项。
