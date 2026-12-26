# SPDX-License-Identifier: Apache-2.0
"""_suffix_ingest_kernel 的单 kernel 测试（Q4 格式）：泛化性精度 + 性能。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L397
Local source: upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L397 (commit 59e27f2)
上游参考: test_bak/upstream_cuda/vllm__test_suffix_speculator.py
  （归档的 CUDA 专用 vllm 链接测试：依赖 vllm 原包且覆盖 suffix speculator 整条链路，
  无法拆成单 kernel 用例，故按 Q4_FORMAT.md 退回使用已有的单 kernel 泛化测试
  test_bak/generalization_tests/tests/vllm/061_test__suffix_ingest_kernel.py：
  精度用例、参数化、断言、内嵌 kernel、launcher、golden、设备选择逻辑逐字保留）
Q4 格式说明: 见 Q1TritonKernel/tools/Q4_FORMAT.md 与 .trae/skills/triton-perf-case/SKILL.md；
  单 kernel 一个文件，精度用例用 @pytest.mark.functiontest，恰好一个
  @pytest.mark.perftest 性能用例统一调用 test_common.profiling_test。
Semantics: suffix 语料摄入：对每个 (文档 f, block)，docs=[F,2] 给出 (slot, start)，文档 token 为 token_ids[slot, start:end]（end=total_len[slot]），超过 cap-1 时只保留最新 cap-1 个；程序重放本批次放置得到写入偏移（放不下则绕回 0），跳过被本批次后续文档覆盖的位置，block 0 额外写 -1 分隔符并在最后一个文档上输出新的 head/doc_seq；每个位置 j>=2/j>=4 用其前面 2/4 个 token 的 int64 哈希定位槽位，以 atomic_max 写入 (doc_seq<<32)|pos 到 table[1]/[0]。
Generalization: 单文档全新环；head 接近环尾触发绕回、超长文档截断、后一文档完全覆盖前一文档；三文档批次（含批内部分覆盖、非零 doc_seq 与 head、环内旧数据与旧索引项共存）；BLOCK=16/32 多 block。
Device: any（无设备时 skip；禁止 CPU 假通过；NPU 优先，否则 CUDA）
Notes: 启动参数与上游 on_requests_finished 一致（grid=(num_docs, cdiv(max_model_len, BLOCK))，num_warps=4），为控制规模用 BLOCK=16/32 与 max_model_len=64 代替上游的 1024。整数语料与索引输出精确比较；golden 用纯 Python 复算放置与 int64 回绕哈希。
Performance case: 恰好一个 @pytest.mark.perftest 用例
  test_suffix_ingest_kernel_performance，参数化与精度用例完全一致（同一 _CASES 列表：
  同参数、同数量、同顺序）；输入按精度用例的构造方式（同 seed/dtype/数值范围）直接建在
  目标设备上，fn_triton 只调用 _launch_ingest launcher（不含 golden/断言），热身一次后
  统一交给 test_common.profiling_test(fn_triton, DEVICE, torch.device(DEVICE)) 采集
  （DEVICE 为精度用例设备选择结果 "npu" 或 "cuda"）；_profiling_test 不可用或 DEVICE
  为 None 时 skip。
"""

import os
import sys

import pytest
import torch
import triton
import triton.language as tl

try:
    import triton.backends.ascend.runtime  # noqa: F401
except ImportError:
    pass

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ===== 设备选择（按分配的 device 要求）=====
DEVICE = "npu" if (torch_npu is not None and torch.npu.is_available()) else ("cuda" if torch.cuda.is_available() else None)

pytestmark = [
    pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU"),
]


# ===== 被测算子（从本地源码逐行照搬）=====
# ----- upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L46-L70 -----
# Odd 64-bit multiplier (golden ratio), as a signed int64.
_HASH_MUL = 0x9E3779B97F4A7C15 - (1 << 64)
# Corpus slots kept per hash bucket: the newest occurrence in each of the
# last _BUCKET_SLOTS documents that contain the bucket's key tokens. Entries
# pack (document sequence number << 32 | corpus position).
_BUCKET_SLOTS = 8
# Prompt tokens stored ahead of each response (longest hash key length - 1).
_PROMPT_CONTEXT = 3
_INGEST_BLOCK = 1024
# Adaptive verification: acceptance is tracked per (draft source, match-length
# bucket, position). Match lengths 1-6 get their own bucket, then 7-10, 11-20
# and 21+. Counts are halved every _STATS_HALF_LIFE steps so the estimate
# follows the workload.
_NUM_LEN_BUCKETS = tl.constexpr(9)
_STATS_HALF_LIFE = 1024


@triton.jit
def _len_bucket(L):
    return tl.where(L <= 6, L - 1, tl.where(L <= 10, 6, tl.where(L <= 20, 7, 8)))


@triton.jit
def _bucket(hv, NUM_BUCKETS: tl.constexpr):
    return ((hv >> 29) ^ hv) & (NUM_BUCKETS - 1)


# ----- upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L396-L498 -----
@triton.jit(do_not_specialize=["num_docs"])
def _suffix_ingest_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    docs_ptr,  # *int32  [F, 2]  (slot, start) of finished requests, sorted
    num_docs,
    total_len_ptr,  # *int32  [max_num_reqs]
    corpus_ptr,  # *int32  [corpus_len]
    corpus_len,
    head_ptr,  # *int64  [1]  next write offset
    doc_seq_ptr,  # *int64  [1]  documents ingested so far
    head_out_ptr,  # *int64  [1]
    doc_seq_out_ptr,  # *int64  [1]
    table_ptr,  # *int64  [2, NUM_BUCKETS, SLOTS]
    HASH_MUL: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Append finished responses to the corpus ring and index them, with one
    program per (document, block).

    Documents are placed one after another. A document that does not fit
    before the end of the ring wraps to offset 0, so no document straddles
    the boundary. Older documents are overwritten in FIFO order (including
    earlier documents of the same batch, if the batch exceeds the ring);
    their index entries become stale and are rejected by verification at
    lookup. Each program replays the batch's placement to find its offset
    and skips positions a later document of the batch overwrites, so every
    position is written by exactly one program and the result does not
    depend on execution order.
    """
    f = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    cap = tl.cast(corpus_len, tl.int64)
    req = tl.load(docs_ptr + 2 * f).to(tl.int64)
    end = tl.load(total_len_ptr + req).to(tl.int64)
    # Keep the newest cap - 1 tokens of an over-long response.
    start = tl.maximum(tl.load(docs_ptr + 2 * f + 1).to(tl.int64), end - (cap - 1))
    n = tl.maximum(end - start, 0)
    # Block 0 also writes the separator.
    if (blk > 0) & (blk * BLOCK >= n):
        return
    head = tl.load(head_ptr)
    for i in range(f):
        req_i = tl.load(docs_ptr + 2 * i).to(tl.int64)
        end_i = tl.load(total_len_ptr + req_i).to(tl.int64)
        start_i = tl.maximum(
            tl.load(docs_ptr + 2 * i + 1).to(tl.int64), end_i - (cap - 1)
        )
        n_i = tl.maximum(end_i - start_i, 0)
        head = tl.where(head + n_i + 1 > cap, 0, head) + n_i + 1
    head = tl.where(head + n + 1 > cap, 0, head)
    doc_seq = tl.load(doc_seq_ptr) + f

    j = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = j < n
    pos = head + j
    sep = head + n
    keep = m
    keep_sep = sep >= 0
    later = head + n + 1
    for g in range(f + 1, num_docs):
        req_g = tl.load(docs_ptr + 2 * g).to(tl.int64)
        end_g = tl.load(total_len_ptr + req_g).to(tl.int64)
        start_g = tl.maximum(
            tl.load(docs_ptr + 2 * g + 1).to(tl.int64), end_g - (cap - 1)
        )
        n_g = tl.maximum(end_g - start_g, 0)
        later = tl.where(later + n_g + 1 > cap, 0, later)
        # Document g and its separator occupy [later, later + n_g].
        keep = keep & ((pos < later) | (pos > later + n_g))
        keep_sep = keep_sep & ((sep < later) | (sep > later + n_g))
        later += n_g + 1
    if blk == 0:
        tl.store(corpus_ptr + sep, -1, mask=keep_sep)
        if f == num_docs - 1:
            tl.store(head_out_ptr, sep + 1)
            tl.store(doc_seq_out_ptr, doc_seq + 1)

    row = token_ids_ptr + req * token_ids_stride + start
    tl.store(corpus_ptr + pos, tl.load(row + j, mask=m), mask=keep)
    # Index each position j under its preceding 2 and 4 tokens, when they lie
    # in the document. Entries order by (document, position), so atomic_max
    # keeps the newest occurrence regardless of execution order.
    slot = doc_seq % SLOTS
    val = (doc_seq << 32) | pos
    hv = tl.zeros([BLOCK], tl.int64)
    for d in tl.static_range(4):
        t = tl.load(row + j - 1 - d, mask=m & (j - 1 - d >= 0), other=0)
        hv = (hv ^ t.to(tl.int64)) * HASH_MUL
        if d == 1:
            tl.atomic_max(
                table_ptr + (NUM_BUCKETS + _bucket(hv, NUM_BUCKETS)) * SLOTS + slot,
                val,
                mask=m & (j >= 2),
            )
        if d == 3:
            tl.atomic_max(
                table_ptr + _bucket(hv, NUM_BUCKETS) * SLOTS + slot,
                val,
                mask=m & (j >= 4),
            )



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch_ingest(token_ids, docs, total_len, corpus, head, doc_seq, table, max_model_len, block):
    """上游 on_requests_finished 的启动逻辑：grid=(num_docs, cdiv(max_model_len, BLOCK))。"""
    dev = corpus.device
    head_out = torch.zeros(1, dtype=torch.int64, device=dev)
    doc_seq_out = torch.zeros(1, dtype=torch.int64, device=dev)
    _suffix_ingest_kernel[(docs.shape[0], triton.cdiv(max_model_len, block))](
        token_ids,
        token_ids.stride(0),
        docs,
        docs.shape[0],
        total_len,
        corpus,
        corpus.shape[0],
        head,
        doc_seq,
        head_out,
        doc_seq_out,
        table,
        HASH_MUL=_HASH_MUL,
        NUM_BUCKETS=table.shape[1],
        SLOTS=table.shape[2],
        BLOCK=block,
        num_warps=4,
    )
    return head_out, doc_seq_out


def _s64(value):
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >> 63 else value


def _golden_ingest(token_ids, docs, total_len, corpus, head, doc_seq, table):
    """按源码复算：文档顺序放置（放不下则绕回 0）、后续文档覆盖、2/4 token 哈希索引。"""
    corpus, table = corpus.clone(), table.clone()
    cap, num_buckets, slots = corpus.shape[0], table.shape[1], table.shape[2]
    flat = table.view(-1)
    starts, lens = [], []
    for slot, start in docs.tolist():
        end = int(total_len[slot])
        s = max(start, end - (cap - 1))
        starts.append(s)
        lens.append(max(end - s, 0))
    offsets, h = [], int(head)
    for n in lens:
        h = 0 if h + n + 1 > cap else h
        offsets.append(h)
        h += n + 1
    for f, (slot, _) in enumerate(docs.tolist()):
        n, off = lens[f], offsets[f]
        seq = int(doc_seq) + f
        toks = token_ids[slot, starts[f]:starts[f] + n].tolist()
        later = off + n + 1
        keep = [True] * (n + 1)  # 前 n 项为 token，最后一项为分隔符
        for g in range(f + 1, len(lens)):
            later = 0 if later + lens[g] + 1 > cap else later
            for j in range(n + 1):
                if later <= off + j <= later + lens[g]:
                    keep[j] = False
            later += lens[g] + 1
        if keep[n]:
            corpus[off + n] = -1
        for j in range(n):
            if keep[j]:
                corpus[off + j] = toks[j]
            hv = 0
            for d in range(4):
                t = toks[j - 1 - d] if j - 1 - d >= 0 else 0
                hv = _s64((hv ^ t) * _HASH_MUL)
                if (d == 1 and j >= 2) or (d == 3 and j >= 4):
                    b = ((hv >> 29) ^ hv) & (num_buckets - 1)
                    idx = b * slots + seq % slots if d == 3 else (num_buckets + b) * slots + seq % slots
                    flat[idx] = max(int(flat[idx]), (seq << 32) | (off + j))
    return corpus, table, torch.tensor([h]), torch.tensor([int(doc_seq) + len(lens)])


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


# 精度用例与性能用例共用的同一份用例表：同参数、同数量、同顺序
_CASES = [
    pytest.param((48, 0, 0, [(0, 0)], [20, 0, 0], 16, False), id="single_doc_fresh_ring"),
    pytest.param((32, 30, 3, [(1, 5), (2, 0)], [0, 12, 40], 32, False), id="wrap_truncate_overwrite"),
    pytest.param((40, 20, 5, [(0, 0), (1, 2), (2, 0)], [10, 12, 30], 16, True), id="three_docs_stale_ring"),
]


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=25)
@pytest.mark.parametrize("case", _CASES)
def test_suffix_ingest_kernel(case):
    cap, head, doc_seq, docs, total_lens, block, prefill = case
    gen = torch.Generator().manual_seed(261)
    token_ids = torch.randint(0, 8, (3, 70), dtype=torch.int32, generator=gen)
    total_len = torch.tensor(total_lens, dtype=torch.int32)
    docs_t = torch.tensor(docs, dtype=torch.int32)
    corpus = torch.full((cap,), -1, dtype=torch.int32)
    table = torch.full((2, 16, 8), -1, dtype=torch.int64)
    if prefill:
        corpus[33:40] = 77  # 旧文档残留，不应被本批次改动
        table[0, 3, 5] = (1 << 32) | 7
        table[1, 7, 7] = (4 << 32) | 3
    head_t = torch.tensor([head], dtype=torch.int64)
    doc_seq_t = torch.tensor([doc_seq], dtype=torch.int64)
    expected = _golden_ingest(token_ids, docs_t, total_len, corpus, head_t, doc_seq_t, table)
    args = [t.to(torch.device(DEVICE)) for t in
            (token_ids, docs_t, total_len, corpus, head_t, doc_seq_t, table)]
    head_out, doc_seq_out = _launch_ingest(*args, max_model_len=64, block=block)
    _sync()
    assert torch.equal(args[3].cpu(), expected[0]) and args[3].dtype == torch.int32
    assert torch.equal(args[6].cpu(), expected[1]) and args[6].dtype == torch.int64
    assert torch.equal(head_out.cpu(), expected[2]) and head_out.dtype == torch.int64
    assert torch.equal(doc_seq_out.cpu(), expected[3])


# ---------------------------------------------------------------------------
# 性能用例：复用 Q1TritonKernel/test_common.py 的 profiling_test（Q4 格式）
#   NPU  -> torch_npu.profiler，产出 ./result_dir/.../kernel_details.csv
#   CUDA -> torch.profiler，打印 self_cuda_time_total 统计表
# ---------------------------------------------------------------------------
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:
    from test_common import profiling_test as _profiling_test
except Exception:  # test_common 依赖缺失（如 pandas）时不阻断精度测试
    _profiling_test = None


def _make_perf_inputs(case, device):
    """按精度用例的构造方式（同 seed/dtype/数值范围）直接建在目标设备上。"""
    cap, head, doc_seq, docs, total_lens, block, prefill = case
    torch.manual_seed(261)
    token_ids = torch.randint(0, 8, (3, 70), dtype=torch.int32, device=device)
    total_len = torch.tensor(total_lens, dtype=torch.int32, device=device)
    docs_t = torch.tensor(docs, dtype=torch.int32, device=device)
    corpus = torch.full((cap,), -1, dtype=torch.int32, device=device)
    table = torch.full((2, 16, 8), -1, dtype=torch.int64, device=device)
    if prefill:
        corpus[33:40] = 77
        table[0, 3, 5] = (1 << 32) | 7
        table[1, 7, 7] = (4 << 32) | 3
    head_t = torch.tensor([head], dtype=torch.int64, device=device)
    doc_seq_t = torch.tensor([doc_seq], dtype=torch.int64, device=device)
    return (token_ids, docs_t, total_len, corpus, head_t, doc_seq_t, table, block)


@pytest.mark.perftest
@pytest.mark.skipif(DEVICE is None, reason="requires CUDA GPU or Ascend NPU")
@pytest.mark.skipif(
    _profiling_test is None,
    reason="无法从 test_common 导入 profiling_test",
)
@pytest.mark.parametrize("case", _CASES)
def test_suffix_ingest_kernel_performance(case):
    """性能用例：参数化与精度用例完全一致，输入同 seed/dtype/范围，fn_triton 只调 _launch_ingest。"""
    device = torch.device(DEVICE)
    token_ids, docs_t, total_len, corpus, head_t, doc_seq_t, table, block = _make_perf_inputs(
        case, device
    )

    def fn_triton():
        _launch_ingest(
            token_ids, docs_t, total_len, corpus, head_t, doc_seq_t, table,
            max_model_len=64, block=block,
        )

    fn_triton()  # 预热一次（完成 JIT 编译）后再进入 profiler
    _profiling_test(fn_triton, DEVICE, device)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
