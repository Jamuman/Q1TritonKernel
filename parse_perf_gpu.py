#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
解析 pytest + torch.profiler 的性能日志,
按 kernel 名单精确匹配,提取每个用例的 CUDA time avg。
支持两种输入:
  - 单个日志文件
  - 一个 logs 目录(自动遍历其中所有 *.log,可用 --recursive 递归子目录)
输出 CSV:
  - 单文件: test_name, kernel_name, cuda_time_avg
  - 目录/多文件: 前三列 + source_log(来源日志文件名)
CUDA time avg 列统一以微秒(us)为单位输出(原 ms/s 值会自动换算)。
用法:
  python parse_perf.py run.log -o perf.csv --kernels kernels.txt
  python parse_perf.py logs/ -o perf.csv --kernels kernels.txt
  python parse_perf.py logs/ -o perf.csv --kernels kernels.txt --recursive
"""
import re
import csv
import argparse
from pathlib import Path


def load_kernels(path):
    """加载 kernel 名单,返回 set"""
    return {line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines()
            if line.strip()}


def to_us(value):
    """把 profiler 输出的时间值统一换算为微秒,返回 'xxx.xxxus' 字符串。

    支持 us / ms / s 后缀及无后缀(视为 us);无法识别时原样返回。
    例: '1.234ms' -> '1234.000us'; '567.890us' -> '567.890us'
    """
    m = re.match(r'^([\d.]+)\s*(us|ms|s)?$', value.strip(), re.IGNORECASE)
    if not m:
        return value
    num = float(m.group(1))
    unit = (m.group(2) or 'us').lower()
    if unit == 'us':
        us = num
    elif unit == 'ms':
        us = num * 1000
    else:  # 's'
        us = num * 1_000_000
    return f'{us:.3f}us'


def parse_log(text, kernels):
    results = []
    # 用例行,例如: tests/fla_perf/...::test_swiglu_fwd_perf[shape1024-2048-float32]
    test_re = re.compile(r'([^\s:]+\.py::[^\s\[\]]+(?:\[[^\]]*\])?)')
    # profiler 表格行: 名称 + 10 个数值列,共 11 列
    row_re = re.compile(
        r'^\s*(\S+)\s+'                       # Name
        r'([0-9.]+)%\s+'                        # Self CPU %
        r'(\S+)\s+'
        r'([0-9.]+)%\s+'
        r'(\S+)\s+'
        r'(\S+)\s+'                            # CPU time avg
        r'(\S+)\s+'                            # Self CUDA
        r'([0-9.]+)%\s+'
        r'(\S+)\s+'
        r'(\S+)\s+'                            # CUDA time avg <-- 第10列
        r'(\d+)\s*$'                           # # of Calls
    )
    current_test = None
    for line in text.splitlines():
        tm = test_re.search(line)
        if tm and not row_re.match(line):   # 排除 profiler 表格行
            current_test = tm.group(1)
            continue
        if current_test is None:
            continue
        rm = row_re.match(line)
        if not rm:
            continue
        name = rm.group(1)
        cuda_avg = to_us(rm.group(10))
        if name in kernels:
            results.append((current_test, name, cuda_avg))
            #current_test = None  # 每个用例取第一个匹配到的 kernel 行
    return results


def collect_logs(path, recursive=False):
    """logfile 传文件返回该文件;传目录返回其中所有 *.log(可递归)"""
    p = Path(path)
    if p.is_file():
        return [p]
    if p.is_dir():
        globber = p.rglob if recursive else p.glob
        return sorted({f for pat in ('*.log', '*.txt') for f in globber(pat)})
    raise FileNotFoundError(f'路径不存在: {path}')


def main():
    ap = argparse.ArgumentParser(description='抓取 triton kernel 性能值')
    ap.add_argument('logfile', help='日志文件路径,或包含 *.log 的目录')
    ap.add_argument('-o', '--output', default='perf.csv', help='输出 CSV 路径')
    ap.add_argument('--kernels', default='kernels.txt',
                    help='kernel 名单文件,每行一个 kernel 名(默认 kernels.txt)')
    ap.add_argument('--recursive', action='store_true',
                    help='logfile 为目录时,递归遍历子目录中的 *.log')
    args = ap.parse_args()

    kernels = load_kernels(args.kernels)
    files = collect_logs(args.logfile, args.recursive)
    if not files:
        print(f'未找到任何 .log 文件: {args.logfile}')
        return

    # 多文件(目录)时加 source_log 列区分来源;单文件保持原三列格式
    multi = len(files) > 1 or Path(args.logfile).is_dir()
    rows = []
    for f in files:
        text = f.read_text(encoding='utf-8')
        for t, k, c in parse_log(text, kernels):
            rows.append((t, k, c, str(f)) if multi else (t, k, c))

    with open(args.output, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        header = ['test_name', 'kernel_name', 'cuda_time_avg']
        if multi:
            header.append('source_log')
        w.writerow(header)
        w.writerows(rows)
    print(f'解析 {len(files)} 个日志,共抓取 {len(rows)} 条记录 -> {args.output}')


if __name__ == '__main__':
    main()

