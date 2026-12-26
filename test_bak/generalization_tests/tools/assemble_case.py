#!/usr/bin/env python3
"""Assemble a self-contained generalization test from a spec JSON.

usage: python3 tools/assemble_case.py spec1.json [spec2.json ...]
spec = {
  "output": "generalization_tests/tests/<repo>/<NNN>_test_x.py",   # relative to Q1TritonKernel/
  "kernel_name": "...", "source_url": "...", "local_source": "upstream_repos/...#L20",
  "commit": "...", "device": "cuda|npu|any",
  "semantics": "...", "generalization": "...", "notes": "...",
  "extra_imports": ["import math"],
  "extract": [{"source": "upstream_repos/<repo>/x.py", "start": 17, "end": 60, "dedent": false,
               "drop": [[17, 19]], "prefix": ["@triton.autotune(configs=[triton.Config({'BLOCK': 64}, "
                                            "num_warps=4)], key=['N'])"]}],
  "body": "body.py"            # or ["body1.py", "body2.py"]; relative to the spec file
}
extract entry: slice lines [start, end] inclusive; "drop" removes absolute line ranges (e.g. a
large upstream autotune decorator) and "prefix" inserts replacement lines before the slice.
Kernel code is sliced verbatim (1-based, inclusive) from local sources; the script writes the
file, then checks syntax, banned upstream imports and the four required pytest marks.
"""
import ast
import json
import os
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # Q1TritonKernel/
WORK = ROOT.parent                          # temp workspace holding upstream_repos/
BANNED = {"vllm", "vllm_ascend", "fla", "sglang", "liger_kernel", "verl", "mojo_opset"}
REQUIRED_MARKS = {"functiontest", "generalization", "budget", "parametrize"}
DEVICE_RULE = {
    "cuda": ('DEVICE = "cuda" if torch.cuda.is_available() else None', "requires CUDA GPU"),
    "npu": ('DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else None',
            "requires Ascend NPU"),
    "any": ('DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) '
            'else ("cuda" if torch.cuda.is_available() else None)',
            "requires CUDA GPU or Ascend NPU"),
}
HEADER = '''# SPDX-License-Identifier: Apache-2.0
"""{kernel} 的泛化性精度测试。

Source: {source_url}
Local source: {local_source} (commit {commit})
Semantics: {semantics}
Generalization: {generalization}
Device: {device}（无设备时 skip；禁止 CPU 假通过）
Notes: {notes}
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl
{extra_imports}
try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
{device_rule}

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="{reason}"),
]
'''


def resolve(path, base):
    """Absolute path from a spec path (Windows-style paths also work under WSL)."""
    path = str(path)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", path):
        path = "/mnt/" + path[0].lower() + path[2:].replace("\\", "/")
    path = Path(path)
    return path if path.is_absolute() else base / path


def slice_source(item):
    lines = resolve(item["source"], WORK).read_text(encoding="utf-8").splitlines()
    start = item["start"]
    drop = [(a, b) for a, b in item.get("drop", [])]  # absolute 1-based ranges removed from the slice
    seg = [line for i, line in enumerate(lines[start - 1:item["end"]], start)
           if not any(a <= i <= b for a, b in drop)]
    if not seg:
        raise ValueError(f"empty slice {item}")
    if item.get("dedent"):
        seg = textwrap.dedent("\n".join(seg)).splitlines()
    tag = f"----- {item['source']}#L{item['start']}-L{item['end']} -----"
    cut = [f"# (dropped L{a}-L{b})" for a, b in drop]
    return "\n".join([f"# {tag}"] + cut + list(item.get("prefix", [])) + seg) + "\n"


def build(spec, spec_dir):
    device = spec["device"]
    rule, reason = DEVICE_RULE[device]
    extra = "".join(line + "\n" for line in spec.get("extra_imports", []))
    text = HEADER.format(
        kernel=spec["kernel_name"], source_url=spec["source_url"],
        local_source=spec.get("local_source", ""), commit=spec.get("commit", ""),
        semantics=spec.get("semantics", ""), generalization=spec.get("generalization", ""),
        device=device, notes=spec.get("notes", "无"), extra_imports=extra,
        device_rule=rule, reason=reason)
    if spec.get("extract"):
        text += "\n\n# ===== 被测算子（从本地源码逐行照搬）=====\n"
        text += "\n\n".join(slice_source(item) for item in spec["extract"]) + "\n"
    bodies = spec["body"] if isinstance(spec["body"], list) else [spec["body"]]
    for body in bodies:
        text += "\n\n# ===== launcher / PyTorch golden / 泛化性测试 =====\n"
        text += resolve(body, spec_dir).read_text(encoding="utf-8").rstrip() + "\n"
    return text


def check(text):
    tree = ast.parse(text)
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [(node.module or "").split(".")[0]]
        else:
            continue
        banned = BANNED & set(names)
        if banned:
            problems.append(f"banned import {sorted(banned)} at line {node.lineno}")
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    for fn in tests:
        marks = set()
        for deco in fn.decorator_list:
            target = deco.func if isinstance(deco, ast.Call) else deco
            marks.add(target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", ""))
        missing = REQUIRED_MARKS - marks
        if missing:
            problems.append(f"{fn.name}: missing marks {sorted(missing)}")
    if not tests:
        problems.append("no top-level def test_")
    return problems, ",".join(fn.name for fn in tests) or "0"


def main(argv):
    if not argv:
        sys.exit(__doc__)
    failed = False
    for spec_path in argv:
        spec_path = resolve(spec_path, Path.cwd())
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        try:
            text = build(spec, spec_path.parent)
            out = resolve(spec["output"], ROOT)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8", newline="\n")
            problems, count = check(text)
        except (SyntaxError, ValueError, KeyError, OSError) as exc:
            problems, count = [f"{type(exc).__name__}: {exc}"], 0
        failed |= bool(problems)
        print(("FAIL " + "; ".join(problems) if problems else "OK"), spec["output"],
              f"tests={count}", f"lines={text.count(chr(10))}", f"bytes={len(text.encode())}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
