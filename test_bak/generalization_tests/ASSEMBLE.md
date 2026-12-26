# 拼装式用例生成流程（subagent 必读，与 SKILL.md 配合使用）

目的：避免逐字抄写 kernel 导致单次输出过长（平台错误 987）。kernel 代码由脚本按行号从本地源码切片，
你只写"测试体"（launcher / golden / test 函数）和一个 spec JSON。

## 每个 case 的步骤

1. 读 `assignments/<组>.json` 中该 case：`local_source_abs`（本地源码 + `#L` 起始行）、`file`、`test_function`、`kernels`、`device`。
2. 用 Read 只读目标 kernel 及其直接依赖（同文件 helper/常量、上游 launcher/wrapper）所在行段，确定每个切片的 `[start, end]`（含装饰器行）。
3. 写测试体到 `C:\Users\li183\AppData\Local\Temp\q1_gen\<case_id>\body.py`（写不进去时用 `generalization_tests\tools\_work\<case_id>\`）。
   - 建议 ≤120 行；更长时拆成 `body1.py`、`body2.py` 分次 Write，单次 Write 不超过 80 行。
   - 内容：host launcher（照搬上游启动逻辑：参数、constexpr、grid、stride、dtype、对齐）；`_golden(...)` 纯 torch；
     `def test_<name>` 带 functiontest / generalization / budget / parametrize 四个 mark，2–4 个变体，`assert_close`。
   - 可直接使用文件头部的 `torch` / `tl` / `triton` / `pytest` / `DEVICE` / `os` / `sys`；其他 import 写入 spec 的 `extra_imports`。
   - 上游 autotune 配置很多时：用切片的 `drop` 删掉原装饰器行、`prefix` 放 1–3 个合法配置（`key` 不变，数学语义不变）。
   - 上游 kernel 引用了切片外的常量/helper：追加 `extract` 条目，或在 body 中逐行照搬。禁止出现上游包 import。
4. 写 spec JSON（字段见 `tools/assemble_case.py` 的 docstring）：`output` 必须等于分配中的 `file`；
   `local_source`/`commit` 取分配中的 `local_sources` 与 SKILL.md 第 3 节的 commit；一个输出文件含多个测试函数时用同一个 spec、body 内写多个 `def test_`。
5. 运行：`wsl python3 /mnt/c/Users/li183/Documents/Trae-CN/temp_20261224_01/Q1TritonKernel/generalization_tests/tools/assemble_case.py <spec 路径>`（路径一律用 `/mnt/c/...` 形式）。
   - `OK` 表示语法、禁用 import、四个 mark 检查通过；`FAIL` 按提示修 body / 切片行号后重跑。Windows 路径换算：`C:\X\Y` → `/mnt/c/X/Y`。
6. 本组全部 case 完成后写 `assignments/fragments/<组>.json`（格式见 SKILL.md 第 5 节；每个测试函数一条；
   `variants`、`estimated_seconds` 如实填写，组内 `estimated_seconds` 总和 ≤ `budget_seconds`）。
7. 回复主 agent 不超过 6 行：文件数 / 测试函数数 / manifest 条数 / 预计总秒数 / 风险点。不要粘贴代码或文件内容。

已存在且 py_compile 通过的分配文件不要重写。本机无加速器，无法实跑，如实说明"未实跑"。
