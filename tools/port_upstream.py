#!/usr/bin/env python3
"""把上游测试所需的 kernel 源码移植进本仓，并改写测试的 import（可重复运行）。

做法：
1. 以 test_npu/upstream/ 下要移植的测试所 import 的上游模块为种子，沿 import 传递闭包，
   从 upstream_repos/ 逐文件拷贝 kernel 源码到 q1kernels/<上游包路径>（目录结构与上游一致）；
2. 上游公共工具（SHIMS）不向上游搬运，import 改写为 q1kernels._support 下的本地精简实现；
3. 不在 AUTO_PREFIX 白名单内的上游模块（依赖 vllm 运行时的重模块等）不自动拷贝，
   由人工裁剪后放到 q1kernels/ 下同路径，并在 PORT_MANIFEST.json 的 manual_files 中登记；
4. 测试文件从 upstream_repos/<repo>/tests/... 重新拷贝到 test_npu/upstream/ 并改写 import；
   vllm / sglang 侧的 CUDA 专用测试不移植，移到 test_bak/upstream_cuda/ 留档。

自动拷贝的文件请勿手工修改：需要调整时改本脚本的 PATCHES 规则后重跑。

用法：
    wsl python3 tools/port_upstream.py                   # 执行
    wsl python3 tools/port_upstream.py --dry-run         # 只打印计划，不动文件
    wsl python3 tools/port_upstream.py --refresh-tests   # 强制重新生成测试文件
"""
import argparse
import ast
import hashlib
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import organize_tests as ot  # noqa: E402  复用测试映射与 import 改写规则

UP = ROOT.parent / "upstream_repos"
LOCAL = ROOT / "q1kernels"
TESTS = ROOT / "test_npu" / "upstream"
BAK_CUDA = ROOT / "test_bak" / "upstream_cuda"
MANIFEST = LOCAL / "PORT_MANIFEST.json"
LOCAL_PKG = "q1kernels"
STDLIB = set(sys.stdlib_module_names)

# 上游顶层包名 -> upstream_repos 下的仓目录
PKGS = {
    "vllm_ascend": "vllm-ascend",
    "fla": "flash-linear-attention",
    "verl": "verl",
    "mojo_opset": "mojo_opset",
}
# 只移植这些来源的上游测试（NPU 可跑）；vllm / sglang 侧为 CUDA 专用测试，仅留档
PORT_REPOS = ("vllm-ascend", "flash-linear-attention", "verl", "mojo_opset_prs")

# 上游公共工具 -> 本地 shim（不再向上游搬运）
SHIMS = {
    "vllm.triton_utils": f"{LOCAL_PKG}._support.triton_utils",
    "vllm.logger": f"{LOCAL_PKG}._support.logger",
    "vllm.utils.torch_utils": f"{LOCAL_PKG}._support.torch_utils",
    "vllm_ascend._build_info": f"{LOCAL_PKG}._support.build_info",
}
# 裸包写法的 shim：from X import ... -> from <本地模块> import ...
BARE_SHIMS = {"packaging": f"{LOCAL_PKG}._support.packaging"}
# 对自动搬运文件做的定点改写，规则放在 tools/patches/*.json，每条：
#   {"module": 上游模块名, "drop_lines_starting_with": [行前缀...], "replace": [[原文, 替换], ...]}
PATCH_DIR = ROOT / "tools" / "patches"
# 随包拷贝的非 .py 资源（相对 upstream_repos/ 的 glob，去掉首段仓目录后落到 q1kernels/ 下）
RESOURCES = ("mojo_opset/mojo_opset/config/*.yaml",)

# 允许自动搬运的上游模块前缀；其余模块一律列为人工处理
AUTO_PREFIX = (
    "vllm_ascend.ops.triton",
    "vllm_ascend.device",
    "vllm_ascend.hisparse",
    "fla",
    "verl.workers.kernel.linear_cross_entropy",
    "verl.utils.tensor.torch_functional",
    "verl.utils.distributed.device",
    "mojo_opset",
)
# 随包拷贝的非 .py 资源（相对 upstream_repos/ 的 glob，去掉首段仓目录后落到 q1kernels/ 下）
RESOURCES = ("mojo_opset/mojo_opset/config/*.yaml",)


def load_patches():
    """读取 tools/patches/*.json 中的定点改写规则。"""
    rules = []
    for f in sorted(PATCH_DIR.glob("*.json")):
        rules.extend(json.loads(f.read_text(encoding="utf-8")))
    return rules


PATCH_RULES = load_patches()

PR_RX = re.compile(
    r"pr\d+_mojo_opset_(functions|kernels_npu_a2_triton|kernels_npu_a5_triton|kernels_torch)_(.+)\.py$")


def pr_overlay():
    """mojo_opset_prs/pr<id>_mojo_opset_<目录>_<名字>.py -> {模块名: 文件}。

    只取算子实现文件；各 PR 的 __init__.py 另行合并（见 merge_init）。
    """
    out = {}
    for f in sorted((UP / "mojo_opset_prs").glob("pr*_mojo_opset_*.py")):
        m = PR_RX.match(f.name)
        if not m or m.group(2) == "__init__":
            continue
        out[f"mojo_opset.{m.group(1).replace('kernels_', 'kernels.', 1)}.{m.group(2)}"] = f
    return out


def merge_init(dotted, base_text):
    """把各 PR 版 __init__.py 中新增的 `from .x import ...` 行合并进主分支版本。"""
    rx = re.compile(r"pr\d+_mojo_opset_" + "_".join(dotted.split(".")[1:]) + r"___init__\.py$")
    extra = []
    for f in sorted((UP / "mojo_opset_prs").glob("pr*_mojo_opset_*___init__.py")):
        if not rx.match(f.name):
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("from .") and line not in base_text and line not in extra:
                extra.append(line)
    if extra:
        base_text = base_text.rstrip("\n") + "\n\n# q1kernels: merged from mojo_opset_prs\n" + "\n".join(extra) + "\n"
    return base_text


OVERLAY = pr_overlay()

# mojo 的 functions -> load_impl -> provider(OPS) -> kernels.<target>.<op> 属运行期动态分派，静态 import 闭包扫不到，
# 因此把 PR 覆盖实现与 provider 包 __init__ 强制纳入搬运/合并（与 tools/port_mojo_pr.py 等价）。
MOJO_PROVIDER_MODULES = {
    "mojo_opset.functions": "functions",
    "mojo_opset.kernels.npu_a2_triton": "kernels_npu_a2_triton",
    "mojo_opset.kernels.npu_a5_triton": "kernels_npu_a5_triton",
    "mojo_opset.kernels.torch": "kernels_torch",
}


def _ops_of(text):
    import ast
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "OPS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


def provider_init_text(dotted):
    """主分支 provider/functions 包 __init__.py（改写 import）+ 各 PR 版新增内容。"""
    main = resolve(dotted)
    if main is None or not main.exists():
        return None
    base = main.read_text(encoding="utf-8")
    sub = MOJO_PROVIDER_MODULES[dotted]
    if dotted == "mojo_opset.functions":
        return merge_init(dotted, rewrite(base))
    base_ops = _ops_of(base)
    extra = {}
    for f in sorted((UP / "mojo_opset_prs").glob(f"pr*_mojo_opset_{sub}___init__.py")):
        for k, v in _ops_of(f.read_text(encoding="utf-8")).items():
            if k not in base_ops:
                extra[k] = v
    text = rewrite(base)
    if extra:
        line = "_extend_bindings(__name__, OPS)"
        add = "OPS.update({\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(extra.items())) + "})\n"
        if line in text:
            text = text.replace(line, add + line, 1)
    return text


def mojo_forced_modules():
    out = {}
    for dotted in list(OVERLAY) + list(MOJO_PROVIDER_MODULES):
        src = resolve(dotted)
        if src is not None:
            out[dotted] = src
    return out


def resolve(dotted):
    """上游模块名 -> upstream_repos 内的源文件（.py / __init__.py / 无 __init__ 的目录）。"""
    if dotted in OVERLAY:
        return OVERLAY[dotted]
    top = dotted.split(".")[0]
    if top not in PKGS:
        return None
    p = UP / PKGS[top] / Path(*dotted.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    if (p / "__init__.py").exists():
        return p / "__init__.py"
    return p if p.is_dir() else None


def dest_of(dotted, src):
    p = LOCAL / Path(*dotted.split("."))
    return p / "__init__.py" if (src.name == "__init__.py" or src.is_dir()) else p.with_suffix(".py")


PKG_RE = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, PKGS)) + r")(?=\.\w+)")
SHIM_RE = {k: re.compile(r"(?<![\w.])" + re.escape(k) + r"(?![\w])") for k in SHIMS}
# 裸包名写法：from mojo_opset import x / import mojo_opset
BARE_FROM_RE = re.compile(r"^(\s*)from (" + "|".join(map(re.escape, PKGS)) + r") import ", re.M)
BARE_IMPORT_RE = re.compile(r"^(\s*)import (" + "|".join(map(re.escape, PKGS)) + r")\s*$", re.M)


def rewrite(text):
    for up, rx in SHIM_RE.items():
        text = rx.sub(SHIMS[up], text)
    for bare, local in BARE_SHIMS.items():
        text = re.sub(rf"^(\s*)from {re.escape(bare)} import ", rf"\1from {local} import ", text, flags=re.M)
    text = BARE_FROM_RE.sub(r"\1from " + LOCAL_PKG + r".\2 import ", text)
    text = BARE_IMPORT_RE.sub(r"\1import " + LOCAL_PKG + r".\2 as \2", text)
    return PKG_RE.sub(LOCAL_PKG + r".\1", text)


def port_text(dotted, src):
    """上游源文件 -> 写入本仓的文本：import 改写 + mojo PR 合并 + 定点改写（tools/patches）。"""
    text = rewrite(src.read_text(encoding="utf-8", errors="replace"))
    if src.name == "__init__.py" and dotted.startswith("mojo_opset."):
        text = merge_init(dotted, text)
    for rule in PATCH_RULES:
        if rule.get("module") != dotted:
            continue
        prefixes = rule.get("drop_lines_starting_with", [])
        if prefixes:
            lines = text.split("\n")
            keep = [line for line in lines
                    if not any(line.strip().startswith(p) for p in prefixes)]
            if len(lines) - len(keep) != len(prefixes):
                raise SystemExit(f"patch 规则 drop 行数不符: {dotted} {prefixes}")
            text = "\n".join(keep)
        for old_s, new_s in rule.get("replace", []):
            if text.count(old_s) != 1:
                raise SystemExit(f"patch 规则 replace 匹配失败: {dotted}: {old_s[:60]!r}")
            text = text.replace(old_s, new_s)
    return text


def imports(text):
    """yield (lineno, 模块名, [名字], level)"""
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield node.lineno, a.name, [], 0
        elif isinstance(node, ast.ImportFrom):
            yield node.lineno, node.module or "", [a.name for a in node.names], node.level


def walk(seeds):
    """沿 import 闭包收集需要自动拷贝的模块。"""
    copy, manual, ext, shim, unresolved = {}, defaultdict(set), defaultdict(set), defaultdict(set), set()
    queue = list(seeds)
    while queue:
        dotted, names, level, base = queue.pop()
        if dotted.startswith(f"{LOCAL_PKG}._support"):
            parts = dotted.split(".")
            shim[".".join(parts[2:])].update(names)
            continue
        if dotted.startswith(LOCAL_PKG + "."):
            dotted = dotted[len(LOCAL_PKG) + 1:]
        if level:
            pkg = base.split(".")
            pkg = pkg[: len(pkg) - (level - 1)] if level > 1 else pkg
            dotted = ".".join(pkg + ([dotted] if dotted else []))
        top = dotted.split(".")[0] if dotted else ""
        if top not in PKGS:
            if dotted and top not in STDLIB:
                ext[top].add(dotted)
            continue
        if not dotted.startswith(AUTO_PREFIX):
            manual[dotted].update(names)
            continue
        src = resolve(dotted)
        if src is None:
            unresolved.add(dotted)
            continue
        if dotted not in copy:
            copy[dotted] = src
            text = port_text(dotted, src)
            base = dotted if src.name == "__init__.py" or src.is_dir() else dotted.rsplit(".", 1)[0]
            for _, m, ns, lv in imports(text):
                queue.append((m, ns, lv, base))
        for n in names:
            sub = f"{dotted}.{n}"
            if sub not in copy and resolve(sub) is not None:
                queue.append((sub, [], 0, ""))
    return copy, manual, ext, shim, unresolved


def all_test_rels():
    return sorted({r for rs in ot.UPSTREAM_TESTS.values() for r in rs} | set(ot.UPSTREAM_HELPERS))


MOJO_TEST_RE = re.compile(r"mojo_opset_prs/pr(\d+)_tests_functions_test_(.+)\.py$")


def copy_name(rel):
    """上游测试/辅助文件 -> test_npu/upstream/ 下的文件名。"""
    m = MOJO_TEST_RE.search(rel)
    if m:
        return f"test_mojo_pr{m.group(1)}_{m.group(2)}.py"
    return Path(rel).name if rel in ot.UPSTREAM_HELPERS else ot.upstream_copy_name(rel)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh-tests", action="store_true", help="连同人工修改过的测试一起重新生成")
    args = ap.parse_args(argv)

    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"modules": {}}
    manual_files = set(old.get("manual_files", []))

    # ---- 1. 测试文件：从上游重新拷贝并改写 import（人工修改过的不覆盖） ----
    # 登记在 manual_files 的文件保持原样；未登记但内容既不同于上游生成结果、也不同于上次生成结果的文件，
    # 视为“人工修改过但未登记”，不覆盖并报错提示登记（--refresh-tests 可强制重新生成）
    old_sha = old.get("test_sha256", {})
    test_plan, texts, stray = [], {}, []
    for rel in all_test_rels():
        dest = TESTS / copy_name(rel)
        if rel.split("/")[0] not in PORT_REPOS:
            continue
        text = rewrite(ot.patch_text((UP / rel).read_text(encoding="utf-8")))
        if dest.exists() and not args.refresh_tests:
            cur = hashlib.sha256(dest.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            if dest.name in manual_files or cur in (old_sha.get(dest.name),
                                                    hashlib.sha256(text.encode("utf-8")).hexdigest()):
                text = dest.read_text(encoding="utf-8")
            else:
                stray.append(dest.name)
                text = dest.read_text(encoding="utf-8")
        else:
            test_plan.append(dest)
        texts[dest.name] = text
    for p in TESTS.glob("*.py"):  # 目录里已有、但不在上游映射内的文件（人工新增的辅助文件）
        texts.setdefault(p.name, p.read_text(encoding="utf-8"))
    if stray:
        print("以下测试文件被人工修改但未登记在 PORT_MANIFEST.json 的 manual_files 中，本次不覆盖；"
              f"请登记后再运行（或用 --refresh-tests 重新生成）：{sorted(stray)}")
        if not args.dry_run:
            return 2

    # ---- 2. kernel 源码闭包 ----
    seeds = []
    for name, text in sorted(texts.items()):
        for _, m, ns, lv in imports(text):
            if not lv:
                seeds.append((m, ns, 0, ""))
    copy, manual, ext, shim, unresolved = walk(seeds)
    forced = mojo_forced_modules()
    forced_seeds = []
    for dotted, src in forced.items():
        if dotted in MOJO_PROVIDER_MODULES:
            continue
        try:
            for _, m, ns, lv in imports(rewrite(src.read_text(encoding="utf-8"))):
                if not lv:
                    forced_seeds.append((m, ns, 0, dotted))
        except Exception:
            pass
    if forced_seeds:
        c2, m2, e2, s2, u2 = walk(forced_seeds)
        copy.update(c2)
        manual.update(m2)
        ext.update(e2)
        shim.update(s2)
        unresolved.update(u2)
    copy.update(forced)

    if args.dry_run:
        print(f"将拷贝 kernel 模块 {len(copy)} 个")
        by_dir = defaultdict(list)
        for d in copy:
            by_dir[".".join(d.split(".")[:-1])].append(d.split(".")[-1])
        for k in sorted(by_dir):
            print(f"  {k}: {len(by_dir[k])} -> {', '.join(sorted(by_dir[k]))[:300]}")
        print(f"需人工处理的上游模块 {len(manual)} 个:")
        for d in sorted(manual):
            print(f"  {d}: {sorted(manual[d])}")
        print(f"三方包: { {k: sorted(v)[:6] for k, v in sorted(ext.items())} }")
        print(f"shim 用到的名字: { {k: sorted(v) for k, v in sorted(shim.items())} }")
        print(f"未解析: {sorted(unresolved)}")
        return 0

    # ---- 执行 ----
    new_modules = {}
    for dotted, src in sorted(copy.items()):
        if dotted in MOJO_PROVIDER_MODULES:
            text = provider_init_text(dotted)
            if text is None:
                continue
        else:
            text = port_text(dotted, src)
        dest = dest_of(dotted, src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")
        new_modules[dotted] = {
            "source": src.relative_to(UP).as_posix(),
            "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        }
    # 清理上一次自动生成、本次不再需要的文件
    for dotted in old.get("modules", {}):
        if dotted in new_modules:
            continue
        p = LOCAL / Path(*dotted.split("."))
        for f in (p.with_suffix(".py"), p / "__init__.py"):
            if f.exists():
                f.unlink()
    # 各级包的 __init__.py（上游包级 __init__ 不拷贝，避免引入无关依赖）
    inits = set()
    for dotted in list(new_modules) + list(manual):
        parts = dotted.split(".")
        inits.update(".".join(parts[:i]) for i in range(1, len(parts)))
    for pkg in sorted(inits):
        init = LOCAL / Path(*pkg.split(".")) / "__init__.py"
        if not init.exists():
            init.parent.mkdir(parents=True, exist_ok=True)
            init.write_text(f'"""q1kernels 移植包（{pkg}）。"""\n', encoding="utf-8", newline="\n")
    for pattern in RESOURCES:
        for f in UP.glob(pattern):
            dest = LOCAL / Path(*f.relative_to(UP).parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)

    for dest in test_plan:
        dest.write_text(texts[dest.name], encoding="utf-8", newline="\n")
    BAK_CUDA.mkdir(parents=True, exist_ok=True)
    moved = 0
    for rel in all_test_rels():
        if rel.split("/")[0] in PORT_REPOS:
            continue
        p = TESTS / ot.upstream_copy_name(rel)
        if p.exists():
            shutil.move(str(p), str(BAK_CUDA / p.name))
            moved += 1

    MANIFEST.write_text(json.dumps({
        "description": "q1kernels 自动搬运清单：模块 -> 上游源文件与 sha256；人工裁剪的模块/文件见 manual_*",
        "local_package": LOCAL_PKG,
        "shims": SHIMS,
        "modules": new_modules,
        "manual_modules": {k: sorted(v) for k, v in sorted(manual.items())},
        "manual_files": sorted(manual_files),
        "test_sha256": {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in sorted(texts.items())
                        if (TESTS / n).exists() and not args.dry_run},
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"kernel 模块 {len(new_modules)} 个 -> {LOCAL.name}/；测试文件 {len(test_plan)} 个；"
          f"CUDA 测试留档 {moved} 个；待人工处理上游模块 {len(manual)} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
