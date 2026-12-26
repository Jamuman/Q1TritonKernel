#!/usr/bin/env python3
"""整理 Q1TritonKernel 的测试目录（先关注 NPU，暂不管 GPU 测试）。

步骤：
1. 读 2027Q1高优算子.xlsx 的「高优先级算子清单 (NPU)」页，取带链接的 P0 kernel（41 个）；
2. 其中 device 为 npu/any 的算子（可在 NPU 上跑）：把泛化测试（每个算子 1 个 def test_）
   从 generalization_tests/tests/<repo>/ 移到单个扁平测试目录 test_npu/；
   device 为 cuda 的算子（源码仅 CUDA，先不管）泛化测试留在归档目录；
3. 按文档链接，把上游仓库/PR 中已提供的对应测试文件拷入 test_npu/upstream/（性能调优优先用这些），
   需要的 tests/ 内 helper 一并拷入，仅做最小 import 改写以便同目录运行；
4. 其余文件（GPU 测试、assignments、fragments、旧 tools/manifest 等）整体归档到
   test_bak/generalization_tests/；
5. 写 test_npu/MANIFEST.json（kernel -> 泛化测试 / 上游已提供测试 / 原始链接）。

用法：
    wsl python3 tools/organize_tests.py --dry-run   # 只打印计划，不动文件
    wsl python3 tools/organize_tests.py             # 执行（可重复运行）
"""
import argparse
import ast
import json
import re
import shutil
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # Q1TritonKernel/
WORK = ROOT.parent                          # 含 upstream_repos/ 的工作区
XLSX = ROOT / "2027Q1高优算子.xlsx"
GT_NAME = "generalization_tests"
TEST_DIR = ROOT / "test_npu"
BAK_DIR = ROOT / "test_bak"
UPSTREAM_DIR_NAME = "upstream"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

ASC_E2E = "vllm-ascend/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/"
VERL_LCE = "verl/tests/utils/kernel/linear_cross_entropy/test_linear_cross_entropy_on_gpu.py"
FLA_GDN2 = "flash-linear-attention/tests/ops/test_gdn2.py"
MOJO_PRS = "mojo_opset_prs/"

# kernel -> 上游已提供的对应测试文件（相对 upstream_repos/）
UPSTREAM_TESTS = {
    "_kda_recoverssm_verify_kernel": ["vllm/tests/models/kimi_k3/test_recoverssm_kernels.py"],
    "_expand_groups_kernel": ["vllm/tests/kernels/test_hy_v4_flash_kernels.py"],
    "_update_decode": [ASC_E2E + "test_step5_summary_update.py"],
    "_update_verify": [ASC_E2E + "test_step5_summary_update.py"],
    "_update_prefill": [ASC_E2E + "test_step5_summary_update.py"],
    "_silu_mul_kernel": ["vllm/tests/models/test_beam_numerics.py"],
    "_situ_kernel": ["sglang/test/registered/kernels/ops/diffusion/test_activation.py"],
    "_suffix_local_scan_kernel": [ASC_E2E + "test_suffix_local_scan.py"],
    "_suffix_finalize_kernel": [ASC_E2E + "test_suffix_finalize.py"],
    "_suffix_observe_kernel": [ASC_E2E + "test_suffix_observe.py"],
    "_suffix_ingest_kernel": ["vllm/tests/v1/spec_decode/test_suffix_speculator.py"],
    "efficient_entropy_kernel_general_mainloop": [VERL_LCE],
    "efficient_entropy_triton_kernel_epilogue": [VERL_LCE],
    "efficient_entropy_backward_kernel_general_mainloop_MN": [VERL_LCE],
    "efficient_entropy_backward_kernel_general_d_logits_split_N": [VERL_LCE],
    "efficient_entropy_local_reduce_kernel": [VERL_LCE],
    "efficient_entropy_tp_prepare_reduce_kernel": [VERL_LCE],
    "efficient_entropy_tp_finalize_kernel": [VERL_LCE],
    "_pack_qsa_group_indices_and_store_kv_kernel": [ASC_E2E + "test_qsa_packed_cache_store.py"],
    "_compress_qsa_groups_norm_mrope_store_kernel": [ASC_E2E + "test_qsa_compress_groups_with_ratio.py"],
    "_gdn_recoverssm_verify_kernel": [ASC_E2E + "test_gdn_recoverssm_verify_npu.py"],
    "_score_paged_pool": [ASC_E2E + "test_hy4_indexpool_scores.py"],
    "_expand_paged_indexer_groups": [ASC_E2E + "test_hy4_select_indexpool.py"],
    "_read_c8_rows": [ASC_E2E + "test_hy4_c8_sparse_attention.py"],
    "_flash_engram_batched_bf16_kernel": [ASC_E2E + "test_hy4_engram_lookup.py"],
    "_split_qkv_norm_rope_192_kernel": [ASC_E2E + "test_step5_fused_qknorm_rope.py"],
    "_indexer_qkz_norm_rope_kernel": [ASC_E2E + "test_step5_indexer_qkz_norm_rope.py"],
    "chunk_gdn2_fwd_kernel_wy": [FLA_GDN2],
    "chunk_gdn2_fwd_kernel_inter_solve": [FLA_GDN2],
    "chunk_gdn2_fwd_kernel_intra_sub_chunk": [FLA_GDN2],
    "chunk_gdn2_fwd_kernel_intra_token_parallel": [FLA_GDN2],
    "chunk_gdn2_bwd_kernel_wy_dqkg": [FLA_GDN2],
    "chunk_gdn2_bwd_kernel_intra": [FLA_GDN2],
    "fused_recurrent_gdn2_fwd_kernel": [FLA_GDN2],
    "rope_quant_insert": [MOJO_PRS + "pr550_tests_functions_test_rope_quant_insert.py"],
    "select_candidate_blocks": [MOJO_PRS + "pr538_tests_functions_test_candidate_blocks.py"],
    "recurrent_gated_delta_rule": [MOJO_PRS + "pr606_tests_functions_test_recurrent_gated_delta_rule_decode.py"],
    "moe_router_topk": [MOJO_PRS + "pr576_tests_functions_test_moe_router_topk.py"],
    "kpool_decode_update_and_maybe_write_cache_batched": [
        MOJO_PRS + "pr591_tests_functions_test_kpool_decode_update_and_maybe_write_cache_batched.py"],
    "expand_pools_and_append_tail": [MOJO_PRS + "pr571_tests_functions_test_expand_pools_and_append_tail.py"],
    "gmm_swiglu_quant": [MOJO_PRS + "pr562_tests_functions_test_gmm_swiglu_quant.py"],
}

# 上游测试依赖的 helper（相对 upstream_repos/），一并拷入 test_npu/upstream/
UPSTREAM_HELPERS = [
    ASC_E2E + "gdn_recoverssm_test_utils.py",
    ASC_E2E + "hy4_dfly_test_utils.py",
    ASC_E2E + "suffix_test_utils.py",
    "mojo_opset/tests/_checks.py",
    "mojo_opset/tests/_dual_cache.py",
    "mojo_opset/tests/_compile.py",
]

# 上游测试在扁平目录运行所需的最小 import 改写
IMPORT_PATCHES = [
    (re.compile(r"from tests\.e2e\.nightly\.single_node\.ops\.singlecard_ops\.triton\.gdn_recoverssm_test_utils import"),
     "from gdn_recoverssm_test_utils import"),
    (re.compile(r"from tests\.e2e\.nightly\.single_node\.ops\.singlecard_ops\.triton\.hy4_dfly_test_utils import"),
     "from hy4_dfly_test_utils import"),
    (re.compile(r"from \.suffix_test_utils import"), "from suffix_test_utils import"),
    (re.compile(r"^from tests\.", re.M), "from "),
]

UPSTREAM_NOTES = {
    "_kda_recoverssm_verify_kernel": "上游为 vllm 侧测试（kda_recoverssm_verify）；NPU 对应实现测试见 vllm-ascend gdn_recoverssm_verify。",
    "_update_decode": "test_step5_summary_update.py 同时覆盖 _update_decode/_update_verify/_update_prefill（NPU 实现）。",
    "_update_verify": "test_step5_summary_update.py 同时覆盖 _update_decode/_update_verify/_update_prefill（NPU 实现）。",
    "_update_prefill": "test_step5_summary_update.py 同时覆盖 _update_decode/_update_verify/_update_prefill（NPU 实现）。",
    "_suffix_ingest_kernel": "上游无 kernel 级单测，此处为 vllm SuffixSpeculator 高层测试。",
    "efficient_entropy_kernel_general_mainloop": "上游 test_linear_cross_entropy_on_gpu.py 经 linear_cross_entropy(triton backend) 覆盖前反向全链路。",
    "efficient_entropy_triton_kernel_epilogue": "上游 test_linear_cross_entropy_on_gpu.py 经 linear_cross_entropy(triton backend) 覆盖前反向全链路。",
    "efficient_entropy_backward_kernel_general_mainloop_MN": "上游 test_linear_cross_entropy_on_gpu.py 经 linear_cross_entropy(triton backend) 覆盖前反向全链路。",
    "efficient_entropy_backward_kernel_general_d_logits_split_N": "上游 test_linear_cross_entropy_on_gpu.py 经 linear_cross_entropy(triton backend) 覆盖前反向全链路。",
    "efficient_entropy_local_reduce_kernel": "上游 test_linear_cross_entropy_on_gpu.py 含 NPU triton local_reduce 用例。",
    "efficient_entropy_tp_prepare_reduce_kernel": "上游 test_linear_cross_entropy_on_gpu.py 经 linear_cross_entropy(triton backend, NPU) 覆盖。",
    "efficient_entropy_tp_finalize_kernel": "上游 test_linear_cross_entropy_on_gpu.py 经 linear_cross_entropy(triton backend, NPU) 覆盖。",
}

NPU_DEVICES = ("npu", "any")


def parse_npu_sheet(xlsx_path):
    """解析 xlsx 的「高优先级算子清单 (NPU)」页，返回带超链接的 kernel 列表。"""
    z = zipfile.ZipFile(xlsx_path)
    ss = [''.join(t.text or '' for t in si.iter(NS + 't'))
          for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(NS + 'si')]
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    rels = {r.attrib['Id']: r.attrib['Target']
            for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
    target = None
    for s in wb.find(NS + 'sheets'):
        name = s.attrib['name']
        if "高优先级" in name and "NPU" in name:
            target = 'xl/' + rels[s.attrib[RID]]
            break
    if target is None:
        raise RuntimeError("xlsx 中找不到 NPU 清单页")
    sx = ET.fromstring(z.read(target))
    link_targets = {}
    rel_path = target.replace('worksheets/', 'worksheets/_rels/') + '.rels'
    if rel_path in z.namelist():
        for r in ET.fromstring(z.read(rel_path)):
            link_targets[r.attrib['Id']] = r.attrib.get('Target', '')
    links = {}
    for hl in sx.iter(NS + 'hyperlink'):
        links[hl.attrib['ref']] = link_targets.get(hl.attrib.get(RID), hl.attrib.get('location', ''))
    entries = []
    for row in sx.iter(NS + 'row'):
        rn = row.attrib['r']
        cells = {}
        for c in row.findall(NS + 'c'):
            col = ''.join(ch for ch in c.attrib['r'] if ch.isalpha())
            t = c.attrib.get('t')
            v = c.find(NS + 'v')
            if t == 's' and v is not None:
                cells[col] = ss[int(v.text)]
            elif t == 'inlineStr':
                cells[col] = ''.join(x.text or '' for x in c.iter(NS + 't'))
            elif v is not None:
                cells[col] = v.text
        kernel = (cells.get('A') or '').strip()
        url = links.get(f'H{rn}') or ''
        if not kernel or not url.startswith('http'):
            continue
        entries.append({
            "npu_order": len(entries) + 1,
            "kernel": kernel,
            "category": (cells.get('B') or '').strip(),
            "priority": (cells.get('C') or '').strip(),
            "source_repo": (cells.get('F') or '').strip(),
            "native": (cells.get('G') or '').strip(),
            "source_url": url,
            "desc": (cells.get('J') or '').strip(),
        })
    return entries


def upstream_copy_name(rel):
    """upstream_repos/<repo_key>/<sub>/<name>.py -> <repo_key>__<name>.py"""
    p = Path(rel)
    repo_key = p.parts[0].replace('-', '_')
    return f"{repo_key}__{p.name}"


def patch_text(text):
    for rx, repl in IMPORT_PATCHES:
        text = rx.sub(repl, text)
    return text


def find_gt_dir():
    for cand in (ROOT / GT_NAME, BAK_DIR / GT_NAME):
        if (cand / "assignments" / "kernel_records.json").exists():
            return cand
    return None


def merge_move(src_dir, dst_dir):
    """把 src_dir 移入 dst_dir（dst 已存在则合并子项）。"""
    if not dst_dir.exists():
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_dir), str(dst_dir))
        return
    for child in list(src_dir.iterdir()):
        dst = dst_dir / child.name
        if dst.exists():
            if child.is_dir():
                merge_move(child, dst)
                continue
            child.unlink()
        else:
            shutil.move(str(child), str(dst))
    src_dir.rmdir()


def check_py(path):
    try:
        ast.parse(path.read_text(encoding='utf-8'))
        return None
    except SyntaxError as exc:
        return f"{path.name}: {exc}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不改动文件")
    args = ap.parse_args(argv)

    entries = parse_npu_sheet(XLSX)
    gt_dir = find_gt_dir()
    if gt_dir is None:
        sys.exit("找不到 generalization_tests/assignments/kernel_records.json")
    records = {r["kernel"]: r for r in
               json.loads((gt_dir / "assignments" / "kernel_records.json").read_text(encoding='utf-8'))}
    old_manifest = {}
    for mf in (gt_dir / "manifest.json", BAK_DIR / GT_NAME / "manifest.json"):
        if mf.exists():
            raw = json.loads(mf.read_text(encoding='utf-8'))
            for e in (raw["kernels"] if isinstance(raw, dict) else raw):
                if e.get("test_function"):
                    old_manifest[e["test_function"].split("::")[-1]] = e
            break

    # 归档根：旧 generalization_tests 尚未归档时在 ROOT 下，归档后在 test_bak 下
    archive_root = ROOT / GT_NAME if (ROOT / GT_NAME).exists() else BAK_DIR / GT_NAME
    missing = []
    for k, rels in UPSTREAM_TESTS.items():
        for rel in rels:
            if not (WORK / "upstream_repos" / rel).exists():
                missing.append((k, "upstream:" + rel))
    for rel in UPSTREAM_HELPERS:
        if not (WORK / "upstream_repos" / rel).exists():
            missing.append(("-", "helper:" + rel))

    plan = []
    for ent in entries:
        k = ent["kernel"]
        rec = records.get(k)
        if rec is None:
            missing.append((k, "kernel_records.json 无记录"))
            continue
        name = Path(rec["file"]).name  # 016_test__xxx.py ...
        rel = Path(rec["file"]).relative_to(GT_NAME)  # tests/<repo>/<name>
        active = rec["device"] in NPU_DEVICES
        plan.append((ent, rec, name, rel, active))
    if missing:
        print("以下项缺失，请先补齐：")
        for k, why in missing:
            print(f"  {k}: {why}")
        sys.exit(1)

    n_active = sum(1 for *_, a in plan if a)
    print(f"NPU 清单 kernel: {len(plan)}；其中 Npu可跑(device=npu/any): {n_active}；"
          f"仅CUDA(归入归档): {len(plan) - n_active}；"
          f"上游测试去重后文件: {len({r for v in UPSTREAM_TESTS.values() for r in v})}")
    if args.dry_run:
        for ent, rec, name, rel, active in plan:
            where = "test_npu" if active else "test_bak(归档)"
            print(f"  [{ent['npu_order']:2}] {ent['kernel']:56} {rec['device']:4} -> {where}/{name}")
        return

    TEST_DIR.mkdir(parents=True, exist_ok=True)
    up_dir = TEST_DIR / UPSTREAM_DIR_NAME
    up_dir.mkdir(parents=True, exist_ok=True)

    # 1) 按 device 分拣 41 个泛化测试：NPU 可跑 -> test_npu/；仅 CUDA -> 留在归档树
    for ent, rec, name, rel, active in plan:
        in_test = TEST_DIR / name
        in_arch = archive_root / rel
        if active:
            if in_test.exists():
                continue
            src = archive_root / rel if (archive_root / rel).exists() else ROOT / rec["file"]
            if not src.exists():
                sys.exit(f"找不到泛化测试源文件: {rec['file']}")
            shutil.move(str(src), str(in_test))
        else:
            if in_test.exists():
                in_arch.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(in_test), str(in_arch))

    # 2) 拷贝上游已提供的测试及 helper（带最小 import 改写），同名只拷一份；
    #    已执行过 tools/port_upstream.py（生成 q1kernels/PORT_MANIFEST.json）后由其接管，不再用上游原件覆盖
    copied = {}
    port_manifest = ROOT / "q1kernels" / "PORT_MANIFEST.json"
    if port_manifest.exists():
        print("检测到 q1kernels/PORT_MANIFEST.json：上游测试已由 tools/port_upstream.py 移植，跳过原始拷贝")
    for rel in sorted({r for v in UPSTREAM_TESTS.values() for r in v}):
        if port_manifest.exists():
            if (up_dir / upstream_copy_name(rel)).exists():
                copied[rel] = f"{UPSTREAM_DIR_NAME}/{upstream_copy_name(rel)}"
            elif (BAK_DIR / "upstream_cuda" / upstream_copy_name(rel)).exists():
                copied[rel] = f"test_bak/upstream_cuda/{upstream_copy_name(rel)}"
            continue
        dst = up_dir / upstream_copy_name(rel)
        text = patch_text((WORK / "upstream_repos" / rel).read_text(encoding='utf-8'))
        dst.write_text(text, encoding='utf-8', newline='\n')
        copied[rel] = f"{UPSTREAM_DIR_NAME}/{dst.name}"
    for rel in UPSTREAM_HELPERS:
        if port_manifest.exists():
            continue
        dst = up_dir / Path(rel).name
        text = patch_text((WORK / "upstream_repos" / rel).read_text(encoding='utf-8'))
        dst.write_text(text, encoding='utf-8', newline='\n')

    # 3) 其余 generalization_tests 整体归档到 test_bak/generalization_tests/
    gt_now = ROOT / GT_NAME
    if gt_now.exists():
        merge_move(gt_now, BAK_DIR / GT_NAME)

    # 4) MANIFEST
    kernels = []
    for ent, rec, name, rel, active in plan:
        om = old_manifest.get(rec["test_function"], {})
        ups = UPSTREAM_TESTS.get(ent["kernel"], [])
        if active:
            gen_path = f"test_npu/{name}"
        else:
            gen_path = f"test_bak/{GT_NAME}/{rel.as_posix()}"
        kernels.append({
            "order": rec["order"],
            "npu_order": ent["npu_order"],
            "kernel": ent["kernel"],
            "category": ent["category"],
            "priority": ent["priority"],
            "source_repo": ent["source_repo"],
            "source_url": ent["source_url"],
            "desc": ent["desc"],
            "device": rec["device"],
            "in_test_npu": active,
            "generalization_test": gen_path,
            "customer_shape_autotune_test": f"customer_shape_autotune/test_{ent['kernel']}.py",
            "test_function": rec["test_function"],
            "variants": om.get("variants"),
            "estimated_seconds": om.get("estimated_seconds"),
            "upstream_tests": [copied[r] for r in ups],
            "upstream_sources": [f"upstream_repos/{r}" for r in ups],
            "upstream_note": UPSTREAM_NOTES.get(ent["kernel"], ""),
        })
    manifest = {
        "description": (
            "Q1 NPU 高优算子测试清单。每个算子一个自包含泛化测试（验证泛化），"
            "NPU 可跑的放在 test_npu/，仅 CUDA 的留在 test_bak；"
            "并按文档链接随附上游仓库/PR 已提供的对应测试文件（test_npu/upstream/，性能调优优先使用）。"
        ),
        "source_table": "2027Q1高优算子.xlsx :: 高优先级算子清单 (NPU)",
        "scope": f"NPU 清单页带链接的全部 P0 kernel（{len(plan)} 个）；test_npu/ 放 device=npu/any 的 {n_active} 个泛化测试",
        "test_dir": "test_npu",
        "upstream_dir": "test_npu/upstream",
        "archive": "test_bak/generalization_tests",
        "primary_suite": "customer_shape_autotune",
        "entry": "bash run_all_test.sh",
        "parse_perf": "pytest -sv parse_perf_npu.py",
        "format": "tools/Q4_FORMAT.md",
        "kernels": kernels,
    }
    (TEST_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding='utf-8')

    # 5) 自检
    errs = [e for p in sorted(TEST_DIR.glob("*.py")) for e in [check_py(p)] if e]
    errs += [e for p in sorted(up_dir.glob("*.py")) for e in [check_py(p)] if e]
    print(f"整理完成: test_npu/*.py={len(list(TEST_DIR.glob('*.py')))}, "
          f"test_npu/upstream/*.py={len(list(up_dir.glob('*.py')))}, "
          f"test_bak/generalization_tests 测试数={len(list((BAK_DIR / GT_NAME / 'tests').rglob('*.py'))) if (BAK_DIR / GT_NAME / 'tests').exists() else 0}")
    print("语法检查:", "全部通过" if not errs else errs)


if __name__ == "__main__":
    main()
