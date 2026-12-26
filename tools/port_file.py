#!/usr/bin/env python3
"""把指定的单个上游模块按 port_upstream.py 的规则拷贝进 q1kernels/（供人工裁剪前先落盘）。

用法：wsl python3 tools/port_file.py <上游模块名> [<上游模块名> ...]
拷贝后可在 q1kernels/ 下直接裁剪；位于 AUTO_PREFIX 之外的模块不会被 port_upstream.py 覆盖。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import port_upstream as pu  # noqa: E402


def main():
    for dotted in sys.argv[1:]:
        src = pu.resolve(dotted)
        if src is None:
            print(f"未找到上游模块: {dotted}")
            continue
        dest = pu.dest_of(dotted, src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(pu.port_text(dotted, src), encoding="utf-8", newline="\n")
        parts = dotted.split(".")
        for i in range(1, len(parts)):
            init = pu.LOCAL / Path(*parts[:i]) / "__init__.py"
            if not init.exists():
                init.write_text(f'"""q1kernels 移植包（{".".join(parts[:i])}）。"""\n', encoding="utf-8")
        print(f"{dotted} -> {dest.relative_to(pu.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
