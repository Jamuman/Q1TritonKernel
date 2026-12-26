#!/usr/bin/env python3
"""把 mojo_opset PR 快照里的新增算子实现与 provider 绑定合并进 q1kernels/mojo_opset。

port_upstream.py 沿静态 import 闭包搬运，而 mojo 的 ``functions -> load_impl -> provider.OPS -> kernels.<target>.<op>``
是运行期动态分派，闭包扫不到；这里按 PR 快照补齐：
1. 拷贝 mojo_opset_prs 下所有算子实现文件（functions / kernels.npu_a2_triton / npu_a5_triton / torch）；
2. 用主分支 __init__.py + 各 PR __init__.py 的新增 import 行重建 ``mojo_opset.functions``；
3. 用主分支 OPS 表 + 各 PR __init__.py 新增的 key 重建 provider 包（npu_a2_triton / npu_a5_triton / torch）。
"""
import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import port_upstream as pu  # noqa: E402

UP = pu.UP
PR = UP / "mojo_opset_prs"
MAIN = UP / "mojo_opset" / "mojo_opset"


def _ops_of(text):
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "OPS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


def _pr_inits(sub):
    return sorted(PR.glob(f"pr*_mojo_opset_{sub}___init__.py"))


def port_impl_files():
    done = []
    for f in sorted(PR.glob("pr*_mojo_opset_*.py")):
        if f.name.endswith("___init__.py"):
            continue
        m = pu.PR_RX.match(f.name)
        if not m or m.group(2) == "__init__":
            continue
        dotted = f"mojo_opset.{m.group(1).replace('kernels_', 'kernels.', 1)}.{m.group(2)}"
        src = pu.resolve(dotted)
        if src is None:
            print(f"未找到上游模块: {dotted}")
            continue
        dest = pu.dest_of(dotted, src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(pu.port_text(dotted, src), encoding="utf-8", newline="\n")
        done.append(dotted)
    return done


def rebuild_functions_init():
    base = (MAIN / "functions" / "__init__.py").read_text(encoding="utf-8")
    text = pu.merge_init("mojo_opset.functions", pu.rewrite(base))
    dest = pu.LOCAL / "mojo_opset" / "functions" / "__init__.py"
    dest.write_text(text, encoding="utf-8", newline="\n")


def rebuild_provider_init(sub):
    dotted = "mojo_opset." + sub.replace("kernels_", "kernels.", 1)
    base_file = MAIN / Path(*dotted.split(".")[1:]) / "__init__.py"
    base = base_file.read_text(encoding="utf-8")
    base_ops = _ops_of(base)
    extra = {}
    for f in _pr_inits(sub):
        for k, v in _ops_of(f.read_text(encoding="utf-8")).items():
            if k not in base_ops:
                extra[k] = v
    text = pu.rewrite(base)
    if extra:
        line = "_extend_bindings(__name__, OPS)"
        if line not in text:
            raise SystemExit(f"{dotted}: 未找到 _extend_bindings 调用，无法追加 PR 绑定")
        add = "OPS.update({\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(extra.items())) + "})\n"
        text = text.replace(line, add + line, 1)
    dest = pu.LOCAL / Path(*dotted.split(".")) / "__init__.py"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8", newline="\n")
    return sorted(extra)


def main():
    done = port_impl_files()
    print(f"port mojo PR impl files: {len(done)}")
    for d in done:
        print("   ", d)
    rebuild_functions_init()
    print("rebuilt mojo_opset.functions.__init__")
    for sub in ("kernels_npu_a2_triton", "kernels_npu_a5_triton", "kernels_torch"):
        extra = rebuild_provider_init(sub)
        print(f"rebuilt {sub}.__init__ +{len(extra)} ops: {extra}")


if __name__ == "__main__":
    main()
