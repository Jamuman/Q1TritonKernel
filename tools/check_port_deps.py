#!/usr/bin/env python3
"""静态依赖门禁：检查移植后的 kernel 源码与测试不再依赖上游包，且仓内 import 全部可解析。

检查范围：q1kernels/**/*.py、test_npu/**/*.py、conftest.py。

规则：
1. 从测试文件出发，只沿“模块级、非 try/except 内”的 import 追踪（这些 import 在收集/导入阶段一定会执行）：
   - 只允许标准库与白名单 ALLOWED 内的三方包，出现其他包即违规；
   - q1kernels.* 及测试目录内的 import 必须能解析到仓内文件，且 `from X import a, b` 的名字在 X 的模块级有定义；
2. 只在 try/except 内被引用的模块视为可选实现，其自身依赖不检查；
3. 位于函数体内的 import 记为“延迟依赖”，仅汇总提示；
4. import_module() / __import__() 的字符串参数同样按规则 1 检查。

用法：wsl python3 tools/check_port_deps.py
退出码：0 通过；1 存在违规。
"""
import ast
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = (ROOT / "q1kernels", ROOT / "test_npu")
SCAN_FILES = (ROOT / "conftest.py",)
LOCAL_PKG = "q1kernels"
# 允许的三方包（NPU 测试环境需预装）
ALLOWED = {"torch", "torch_npu", "numpy", "triton", "pytest", "yaml"}
STDLIB = set(sys.stdlib_module_names)


def module_file(dotted):
    """q1kernels 包内的模块名 -> 文件。"""
    p = ROOT / Path(*dotted.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    if (p / "__init__.py").exists():
        return p / "__init__.py"
    return None


def helper_file(path, mod):
    """测试目录内的平级辅助模块 -> 文件（pytest prepend 模式把测试目录加入 sys.path）。"""
    for d in (path.parent, ROOT / "test_npu" / "upstream", ROOT / "test_npu"):
        if (d / f"{mod}.py").exists():
            return d / f"{mod}.py"
        if (d / mod / "__init__.py").exists():
            return d / mod / "__init__.py"
    return None


def is_type_checking(node):
    t = node.test
    return (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
        isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING")


def local_names(path, _cache={}):
    """模块级定义的名字；含 `import *` 时返回 None（无法判定）。"""
    if path in _cache:
        return _cache[path]
    names = set()

    def visit(body):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            names.add(n.id)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(node.target, ast.Name):
                    names.add(node.target.id)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    names.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if any(a.name == "*" for a in node.names):
                    _cache[path] = None
                    return
                names.update(a.asname or a.name for a in node.names)
            elif isinstance(node, (ast.If, ast.Try, ast.With)) and not (
                    isinstance(node, ast.If) and is_type_checking(node)):
                visit(node.body)
                for h in getattr(node, "handlers", []):
                    visit(h.body)
                visit(getattr(node, "orelse", []))
                visit(getattr(node, "finalbody", []))
    visit(ast.parse(path.read_text(encoding="utf-8")).body)
    _cache[path] = names
    return names


def package_of(path):
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return parts, path.name == "__init__.py"


def scan_file(path):
    """返回 (imports, 语法错误)。imports: (lineno, 模块名, names, level, ctx, node)"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return None, f"L{exc.lineno}: 语法错误: {exc.msg}"
    parents = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parents[ch] = node

    def ctx_of(node):
        deferred = guarded = typing_only = False
        p = parents.get(node)
        while p is not None:
            if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef)):
                deferred = True
            elif isinstance(p, ast.Try) or (isinstance(p, ast.If) and not is_type_checking(p)
                                           and isinstance(p.test, (ast.Compare, ast.Attribute, ast.Call))
                                           and not (isinstance(p.test, ast.Compare)
                                                    and isinstance(p.test.left, ast.Name)
                                                    and p.test.left.id in ("os", "sys"))):
                guarded = True
            elif isinstance(p, ast.If) and is_type_checking(p):
                typing_only = True
            p = parents.get(p)
        if typing_only:
            return "typing"
        if deferred:
            return "deferred"
        return "guarded" if guarded else "top"

    imps = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imps.append((node.lineno, a.name, [], 0, ctx_of(node), node))
        elif isinstance(node, ast.ImportFrom):
            names = [] if any(a.name == "*" for a in node.names) else [a.name for a in node.names]
            imps.append((node.lineno, node.module or "", names, node.level, ctx_of(node), node))
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                imps.append((node.lineno, node.args[0].value, [], 0, ctx_of(node), node))
    return imps, None


def dotted_of(path):
    pkg, _ = package_of(path)
    return ".".join(pkg)


def main():
    why = sys.argv[sys.argv.index("--why") + 1] if "--why" in sys.argv else None
    files = [p for d in SCAN_DIRS for p in sorted(d.rglob("*.py"))] + [p for p in SCAN_FILES if p.exists()]
    info = {}
    report = defaultdict(list)
    optional, deferred = defaultdict(int), defaultdict(int)
    for p in files:
        info[p] = scan_file(p)
        if info[p][1]:
            report[p.relative_to(ROOT).as_posix()].append(info[p][1])

    # mode: top=经无条件 import 可达；guarded=仅经 try/except、is_available() 分支可达；deferred=仅经函数体内 import 可达
    roots = [p for p in files if p.parent != ROOT and LOCAL_PKG not in p.parts]
    mode = {p: "top" for p in roots}
    via = {}
    rank = {"top": 0, "deferred": 1, "guarded": 2}
    queue = deque(roots)

    def push(f, m, edge):
        if f in mode and rank[mode[f]] <= rank[m]:
            return
        mode[f] = m
        via[f] = edge
        queue.append(f)

    while queue:
        p = queue.popleft()
        imps = info[p][0]
        if imps is None:
            continue
        pkg, is_init = package_of(p)
        in_pkg = pkg[0] == LOCAL_PKG
        rel = p.relative_to(ROOT).as_posix()
        for ln, mod, names, level, ctx, node in imps:
            if level:
                base = pkg[: len(pkg) - level + (1 if is_init else 0)]
                mod = ".".join(base + ([mod] if mod else []))
            top = mod.split(".")[0] if mod else ""
            target = module_file(mod) if top == LOCAL_PKG else (None if in_pkg else helper_file(p, mod))
            if top == LOCAL_PKG and target is None:
                report[rel].append(f"L{ln}: 仓内模块不存在: {mod}")
                continue
            if target is not None:
                if names:
                    defined = local_names(target)
                    if defined is not None:
                        missing = [n for n in names if n not in defined and module_file(f"{mod}.{n}") is None
                                   and helper_file(p, f"{mod}.{n}") is None]
                        if missing:
                            report[rel].append(f"L{ln}: {mod} 中未定义: {', '.join(missing)}")
                if ctx == "typing":
                    continue
                # 仓内模块无论处于何种上下文都会被追踪，并记下它是无条件可达还是仅在特定分支/函数内可达
                child = mode[p] if mode[p] != "top" else ctx
                for n in names:
                    sub = module_file(f"{mod}.{n}") if top == LOCAL_PKG else helper_file(p, f"{mod}.{n}")
                    if sub is not None:
                        push(sub, child, (p, ln, mod, n))
                push(target, child, (p, ln, mod, ""))
                continue
            if top in STDLIB or top in ALLOWED:
                continue
            if ctx == "typing":
                continue
            eff = ctx if mode[p] == "top" else mode[p]
            desc = f"L{ln}: {mod}" + (f" [{', '.join(names)}]" if names else "")
            if eff == "guarded":
                optional[top + " <- " + p.name] += 1
            elif eff == "deferred":
                deferred[top + " <- " + p.name] += 1
            else:
                report[rel].append(desc)

    if why:
        for p in sorted(mode):
            if why not in dotted_of(p) or p not in via:
                continue
            chain, cur = [], p
            while cur in via:
                src, ln, mod, n = via[cur]
                chain.append(f"{src.name}:{ln}")
                cur = src
            print(f"{p.name} [{mode[p]}]  <-  " + " <- ".join(chain))
        return 0
    total = sum(len(v) for v in report.values())
    n_top = sum(1 for p in files if mode.get(p) == "top" and LOCAL_PKG in p.parts)
    print(f"扫描 {len(files)} 个文件（导入阶段无条件可达的 q1kernels 模块 {n_top} 个）；有违规的文件 {len(report)} 个；违规 {total} 处")
    for name, issues in sorted(report.items()):
        print(f"  {name}")
        for s in issues[:12]:
            print(f"      {s}")
        if len(issues) > 12:
            print(f"      ... 共 {len(issues)} 处")
    if optional:
        print(f"可选依赖（仅 try/except 或 is_available() 分支内引用，未计入违规）{sum(optional.values())} 处：")
        for k, v in sorted(optional.items()):
            print(f"      {k} x{v}")
    if deferred:
        print(f"延迟依赖（仅函数体内 import，未计入违规）{sum(deferred.values())} 处：")
        for k, v in sorted(deferred.items()):
            print(f"      {k} x{v}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
