# SPDX-License-Identifier: Apache-2.0
"""_suffix_finalize_kernel 的泛化性精度测试。

Source: https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L255
Local source: upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L255 (commit 59e27f2)
Semantics: suffix 草稿收敛：对每个 batch 行，先由 scratch（_suffix_local_scan_kernel 输出）取最大值还原自身历史的最长匹配 (l_len, l_pos)，草稿取 token_ids[req, l_pos:l_pos+K]；HAS_CORPUS 时调用 _corpus_draft 从语料哈希表（4 token 与 2 token key，各 SLOTS 个槽位）找候选并按出现频率投票得到 (g_len, g_draft, g_n)，更长者胜（平局取自身历史）；draft_ok 的槽位写草稿，其余写 last_sampled[req]，输出 drafts(int64 [B,K]) 与 num_valid(int32 [B])；ADAPTIVE 时再按 (source, match_len 桶) 读取 stats 计算 Laplace 平滑置信度 (accepted+1)/(observed+2) 写入 conf(fp32 [B,K])，并回写 last_bucket/last_valid。
Generalization: HAS_CORPUS=False/True（含真实哈希索引与全 -1 空表）、ADAPTIVE=True/False、num_sampled=0（草稿全部回退为 last_sampled）、草稿超出 seq_len 的填充、K=3（K_PO2=4）、MAX_DEPTH=4、两个 block 的 scratch 归约。
Device: any（无设备时 skip；禁止 CPU 假通过）
Notes: 启动参数与上游 propose 一致（grid=(B,)，num_warps=4，Lp1=max_model_len+1）。scratch 直接按 _suffix_local_scan_kernel 契约构造；语料哈希表按 ingest 语义用 torch 构造。golden 用纯 Python 整数逐行复算 _corpus_draft（含 int64 回绕哈希）。drafts/num_valid/last_bucket/last_valid 精确比较；conf 为 fp32 除法，rtol=1e-5。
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


# ----- upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L122-L251 -----
@triton.jit
def _corpus_draft(
    row,
    seq_len,
    table_ptr,
    corpus_ptr,
    corpus_len,
    HASH_MUL: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    SLOTS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    DEPTH_PO2: tl.constexpr,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
):
    """(match_len, draft, num_tokens) from the corpus for one request.

    Candidates are the slots of the request's 4-token and 2-token buckets.
    Each is verified and extended against the corpus, so hash collisions and
    entries for overwritten documents only cost a slot. The draft is then
    chosen by frequency, as in SuffixDecoding: for each candidate match
    length L, the candidates matching at least L tokens vote token by token
    (prefix-consistent; ties go to the newest candidate), and the chain with
    the highest sum of per-token probabilities wins (ties: longer L).
    """
    C: tl.constexpr = 2 * SLOTS
    c_iota = tl.arange(0, C).to(tl.int64)
    d_iota = tl.arange(0, DEPTH_PO2).to(tl.int64)
    k_iota = tl.arange(0, K_PO2).to(tl.int64)

    tail_pos = seq_len - 1 - d_iota
    tail = tl.load(
        row + tail_pos, mask=(d_iota < MAX_DEPTH) & (tail_pos >= 0), other=-2
    )
    # Hash the trailing tokens newest-first, as ingestion does.
    hv = tl.zeros((), tl.int64)
    for d in tl.static_range(4):
        tok = tl.load(row + seq_len - 1 - d, mask=seq_len - 1 - d >= 0, other=0)
        hv = (hv ^ tok.to(tl.int64)) * HASH_MUL
        if d == 1:
            bucket2 = _bucket(hv, NUM_BUCKETS)
    bucket4 = _bucket(hv, NUM_BUCKETS)
    is4 = c_iota < SLOTS
    key_len = tl.where(is4, 4, 2)
    slot = tl.where(
        is4, bucket4 * SLOTS + c_iota, (NUM_BUCKETS + bucket2) * SLOTS + c_iota - SLOTS
    )
    vals = tl.load(table_ptr + slot)
    cpos = vals & 0xFFFFFFFF

    src_pos = cpos[:, None] - 1 - d_iota[None, :]
    src = tl.load(
        corpus_ptr + src_pos,
        mask=(vals[:, None] >= 0) & (src_pos >= 0) & (d_iota[None, :] < MAX_DEPTH),
        other=-1,
    )
    miss = (src != tail[None, :]).to(tl.int32)
    c_len = tl.sum((tl.cumsum(miss, axis=1) == 0).to(tl.int64), axis=1)
    nxt = tl.load(corpus_ptr + cpos, mask=(vals >= 0) & (cpos < corpus_len), other=-1)
    ok = (vals >= 0) & (nxt >= 0) & (c_len >= key_len) & (seq_len >= key_len)
    # Both buckets often hold the same position; count it once.
    dup = (
        (cpos[:, None] == cpos[None, :])
        & ok[:, None]
        & (c_iota[:, None] < c_iota[None, :])
    )
    ok = ok & (tl.max(dup.to(tl.int32), axis=0) == 0)

    # Continuations, cut at the first document separator.
    cont_pos = cpos[:, None] + k_iota[None, :]
    cont = tl.load(
        corpus_ptr + cont_pos,
        mask=ok[:, None] & (k_iota[None, :] < K) & (cont_pos < corpus_len),
        other=-1,
    ).to(tl.int64)
    cont = tl.where(tl.cumsum((cont < 0).to(tl.int32), axis=1) == 0, cont, -1)

    # Candidates sharing a match length draft identical chains; score each
    # distinct length once.
    same_len = (
        (c_len[:, None] == c_len[None, :])
        & ok[:, None]
        & (c_iota[:, None] < c_iota[None, :])
    )
    first = ok & (tl.max(same_len.to(tl.int32), axis=0) == 0)

    # A token's probability is its vote count over the candidates still
    # alive, which is the previous token's count, so a chain's score
    # telescopes to (sum of its vote counts) / (candidates at the start).
    # Scores are compared as these integer fractions, so ties are exact.
    best_num = tl.full((), -1, tl.int64)
    best_den = tl.full((), 1, tl.int64)
    best_len = tl.zeros((), tl.int64)
    best_n = tl.zeros((), tl.int64)
    best_chain = tl.zeros([K_PO2], tl.int64)
    for i in range(C):
        sel = c_iota == i
        if tl.sum(tl.where(sel, first.to(tl.int32), 0), axis=0) > 0:
            L = tl.sum(tl.where(sel, c_len, 0), axis=0)
            alive = ok & (c_len >= L)
            den = tl.maximum(tl.sum(alive.to(tl.int64), axis=0), 1)
            go = L > 0
            num = tl.zeros((), tl.int64)
            n_emit = tl.zeros((), tl.int64)
            chain = tl.zeros([K_PO2], tl.int64)
            for d in tl.static_range(K):
                col = tl.sum(tl.where(k_iota[None, :] == d, cont, 0), axis=1)
                has = alive & (col >= 0)
                cnt = tl.sum(
                    ((col[:, None] == col[None, :]) & has[None, :]).to(tl.int32), axis=1
                )
                cnt = tl.where(has, cnt, 0)
                cmax = tl.max(cnt, axis=0)
                # Most frequent next token; ties go to the newest candidate.
                newest = tl.max(tl.where(has & (cnt == cmax), vals, -1), axis=0)
                next_tok = tl.sum(tl.where(has & (vals == newest), col, 0), axis=0)
                go = go & (cmax > 0)
                num = tl.where(go, num + cmax.to(tl.int64), num)
                chain = tl.where((k_iota == d) & go, next_tok, chain)
                n_emit += go.to(tl.int64)
                alive = alive & has & (col == next_tok)
            lhs = num * best_den
            rhs = best_num * den
            take = (lhs > rhs) | ((lhs == rhs) & (best_len < L))
            best_num = tl.where(take, num, best_num)
            best_den = tl.where(take, den, best_den)
            best_len = tl.where(take, L, best_len)
            best_n = tl.where(take, n_emit, best_n)
            best_chain = tl.where(take, chain, best_chain)
    return best_len, best_chain, best_n


# ----- upstream_repos/vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py#L254-L354 -----
@triton.jit
def _suffix_finalize_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    last_sampled_ptr,  # *int64  [max_num_reqs]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    num_blocks,
    Lp1,
    corpus_ptr,  # *int32  [corpus_len]
    corpus_len,
    table_ptr,  # *int64  [2, NUM_BUCKETS, SLOTS]
    drafts_ptr,  # *int64  [B, K]  (output)
    num_valid_ptr,  # *int32  [B]  (output)
    stats_ptr,  # *int64  [2 * _NUM_LEN_BUCKETS, K, 2]  (accepted, observed)
    last_bucket_ptr,  # *int32  [max_num_reqs]  (output)
    last_valid_ptr,  # *int32  [max_num_reqs]  (output)
    conf_ptr,  # *fp32  [B, K]  (output)
    HAS_CORPUS: tl.constexpr,
    ADAPTIVE: tl.constexpr,
    HASH_MUL: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    SLOTS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    DEPTH_PO2: tl.constexpr,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    NB_PO2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    last_tok = tl.load(last_sampled_ptr + req)
    row = token_ids_ptr + req * token_ids_stride

    # Best match in the request's own history.
    nb = tl.arange(0, NB_PO2).to(tl.int64)
    l_score = tl.max(
        tl.load(scratch_ptr + b * scratch_stride + nb, mask=nb < num_blocks, other=0),
        axis=0,
    )
    l_len = l_score // Lp1
    l_pos = l_score - l_len * Lp1

    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_mask = k_iota < K
    idx = l_pos + k_iota
    draft_ok = k_mask & (idx < seq_len) & (l_len > 0)
    draft = tl.load(row + idx, mask=draft_ok, other=0).to(tl.int64)

    if HAS_CORPUS:
        g_len, g_draft, g_n = _corpus_draft(
            row,
            seq_len,
            table_ptr,
            corpus_ptr,
            corpus_len,
            HASH_MUL,
            NUM_BUCKETS,
            SLOTS,
            MAX_DEPTH,
            DEPTH_PO2,
            K,
            K_PO2,
        )
        # The longer match wins; ties go to the request's own history.
        use_corpus = g_len > l_len
        draft = tl.where(use_corpus, g_draft, draft)
        draft_ok = tl.where(use_corpus, k_iota < g_n, draft_ok)
        match_len = tl.where(use_corpus, g_len, l_len)
        source = use_corpus.to(tl.int64)
    else:
        match_len = l_len
        source = tl.zeros((), tl.int64)

    draft_ok = draft_ok & (num_sampled > 0)
    num_valid = tl.sum(draft_ok.to(tl.int32), axis=0)
    # Invalid slots fall back to the last sampled token; they are verified as
    # ordinary (rejectable) drafts, so the fill value only affects efficiency.
    out = tl.where(draft_ok, draft, last_tok)
    tl.store(drafts_ptr + b * K + k_iota, out, mask=k_mask)
    tl.store(num_valid_ptr + b, num_valid)

    if ADAPTIVE:
        # Per-position confidence for adaptive verification: the observed
        # acceptance rate for drafts like this one (Laplace-smoothed); filler
        # slots get 0 so they are trimmed first.
        bucket = source * _NUM_LEN_BUCKETS + _len_bucket(tl.maximum(match_len, 1))
        stat = stats_ptr + (bucket * K + k_iota) * 2
        accepted = tl.load(stat, mask=k_mask, other=0).to(tl.float32)
        observed = tl.load(stat + 1, mask=k_mask, other=0).to(tl.float32)
        conf = tl.where(draft_ok, (accepted + 1.0) / (observed + 2.0), 0.0)
        tl.store(conf_ptr + b * K + k_iota, conf, mask=k_mask)
        tl.store(
            last_bucket_ptr + req, tl.where(num_valid > 0, bucket, -1).to(tl.int32)
        )
        tl.store(last_valid_ptr + req, num_valid)



# ===== launcher / PyTorch golden / 泛化性测试 =====
# ===== launcher / PyTorch golden / 泛化性测试 =====
def _launch_finalize(
    token_ids, idx_mapping, total_len, num_sampled, last_sampled, scratch, max_model_len,
    corpus, table, has_corpus, adaptive, max_depth, k, stats, last_bucket, last_valid,
):
    """上游 propose 中 _suffix_finalize_kernel 的启动逻辑（grid=(B,)）。"""
    batch, n_blocks = idx_mapping.shape[0], scratch.shape[1]
    dev = token_ids.device
    drafts = torch.empty((batch, k), dtype=torch.int64, device=dev)
    num_valid = torch.empty(batch, dtype=torch.int32, device=dev)
    conf = torch.empty((batch, k), dtype=torch.float32, device=dev)
    _suffix_finalize_kernel[(batch,)](
        token_ids, token_ids.stride(0), idx_mapping, total_len, num_sampled,
        last_sampled, scratch, scratch.stride(0), n_blocks, max_model_len + 1,
        corpus, corpus.shape[0], table, drafts, num_valid, stats, last_bucket,
        last_valid, conf,
        HAS_CORPUS=has_corpus,
        ADAPTIVE=adaptive,
        HASH_MUL=_HASH_MUL,
        NUM_BUCKETS=table.shape[1],
        SLOTS=table.shape[2],
        MAX_DEPTH=max_depth,
        DEPTH_PO2=triton.next_power_of_2(max_depth),
        K=k,
        K_PO2=triton.next_power_of_2(k),
        NB_PO2=max(1, triton.next_power_of_2(n_blocks)),
        num_warps=4,
    )
    return drafts, num_valid, conf


_MASK64 = (1 << 64) - 1


def _s64(value):
    value &= _MASK64
    return value - (1 << 64) if value >> 63 else value


def _hash_buckets(tokens, num_buckets):
    """镜像源码哈希（token 从新到旧）：返回 (bucket2, bucket4)。"""
    hv, bucket2 = 0, 0
    for d in range(4):
        hv = _s64((hv ^ (tokens[d] if d < len(tokens) else 0)) * _HASH_MUL)
        if d == 1:
            bucket2 = ((hv >> 29) ^ hv) & (num_buckets - 1)
    return bucket2, ((hv >> 29) ^ hv) & (num_buckets - 1)


def _index_corpus(corpus, doc_starts, doc_seq0, num_buckets, slots):
    """按 ingest 语义构造哈希索引：位置 j 由其所在文档内前 2/4 个 token 索引。"""
    table = torch.full((2, num_buckets, slots), -1, dtype=torch.int64)
    flat = table.view(-1)
    for d_i, start in enumerate(doc_starts):
        doc_seq = doc_seq0 + d_i
        for j in range(start, len(corpus)):
            if corpus[j] < 0:
                break
            val = (doc_seq << 32) | j
            if j - start >= 2:
                b2, _ = _hash_buckets([int(corpus[j - 1]), int(corpus[j - 2])], num_buckets)
                idx = (num_buckets + b2) * slots + doc_seq % slots
                flat[idx] = max(int(flat[idx]), val)
            if j - start >= 4:
                _, b4 = _hash_buckets([int(corpus[j - i]) for i in (1, 2, 3, 4)], num_buckets)
                idx = b4 * slots + doc_seq % slots
                flat[idx] = max(int(flat[idx]), val)
    return table


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _golden_corpus_draft(seq, table, corpus, slots, max_depth, k):
    """_corpus_draft 的纯 Python 复算（int64 运算用 Python 整数）。"""
    num_buckets = table.shape[1]
    C = 2 * slots
    dp2, kp2 = triton.next_power_of_2(max_depth), triton.next_power_of_2(k)
    n = len(seq)
    tail = [seq[n - 1 - d] if (d < max_depth and n - 1 - d >= 0) else -2 for d in range(dp2)]
    b2, b4 = _hash_buckets([seq[n - 1 - d] if n - 1 - d >= 0 else 0 for d in range(4)], num_buckets)
    flat = table.reshape(-1).tolist()
    vals = [
        flat[b4 * slots + c] if c < slots
        else flat[num_buckets * slots + b2 * slots + c - slots]
        for c in range(C)
    ]
    cpos = [v & 0xFFFFFFFF for v in vals]
    src = [
        [corpus[cpos[c] - 1 - d] if (vals[c] >= 0 and cpos[c] - 1 - d >= 0 and d < max_depth) else -1
         for d in range(dp2)]
        for c in range(C)
    ]
    c_len = []
    for c in range(C):
        m = 0
        while m < dp2 and src[c][m] == tail[m]:
            m += 1
        c_len.append(m)
    nxt = [corpus[cpos[c]] if (vals[c] >= 0 and cpos[c] < len(corpus)) else -1 for c in range(C)]
    key_len = [4 if c < slots else 2 for c in range(C)]
    ok = [vals[c] >= 0 and nxt[c] >= 0 and c_len[c] >= key_len[c] and n >= key_len[c] for c in range(C)]
    ok0 = list(ok)
    for c in range(C):  # 同一位置只保留最早出现的候选
        ok[c] = ok[c] and not any(ok0[c2] and cpos[c2] == cpos[c] for c2 in range(c))
    cont = []
    for c in range(C):
        row, cut = [], False
        for i in range(kp2):
            v = corpus[cpos[c] + i] if (ok[c] and i < k and cpos[c] + i < len(corpus)) else -1
            cut = cut or v < 0
            row.append(-1 if cut else v)
        cont.append(row)
    first = [ok[c] and not any(ok[c2] and c_len[c2] == c_len[c] for c2 in range(c)) for c in range(C)]
    best_num, best_den, best_len, best_n, best_chain = -1, 1, 0, 0, [0] * kp2
    for i in range(C):
        if not first[i]:
            continue
        lm = c_len[i]
        alive = [ok[c] and c_len[c] >= lm for c in range(C)]
        den = max(sum(alive), 1)
        go, num, n_emit, chain = lm > 0, 0, 0, [0] * kp2
        for d in range(k):
            col = [cont[c][d] for c in range(C)]
            has = [alive[c] and col[c] >= 0 for c in range(C)]
            cnt = [sum(1 for c2 in range(C) if col[c] == col[c2] and has[c2]) if has[c] else 0 for c in range(C)]
            cmax = max(cnt)
            newest = max([vals[c] for c in range(C) if has[c] and cnt[c] == cmax], default=-1)
            next_tok = sum(col[c] for c in range(C) if has[c] and vals[c] == newest)
            go = go and cmax > 0
            num = num + cmax if go else num
            chain[d] = next_tok if go else chain[d]
            n_emit += int(go)
            alive = [alive[c] and has[c] and col[c] == next_tok for c in range(C)]
        take = num * best_den > best_num * den or (num * best_den == best_num * den and best_len < lm)
        if take:
            best_num, best_den, best_len, best_n, best_chain = num, den, lm, n_emit, chain
    return best_len, best_chain, best_n


# ===== launcher / PyTorch golden / 泛化性测试 =====


def _len_bucket(value):
    return value - 1 if value <= 6 else (6 if value <= 10 else (7 if value <= 20 else 8))


def _golden_finalize(
    token_ids, idx_mapping, total_len, num_sampled, last_sampled, scratch, max_model_len,
    corpus, table, has_corpus, adaptive, max_depth, k, stats, last_bucket, last_valid,
):
    batch = len(idx_mapping)
    kp2 = triton.next_power_of_2(k)
    drafts = torch.zeros((batch, k), dtype=torch.int64)
    num_valid = torch.zeros(batch, dtype=torch.int32)
    conf = torch.zeros((batch, k), dtype=torch.float32)
    last_bucket, last_valid = last_bucket.clone(), last_valid.clone()
    corpus_l = corpus.tolist()
    for b, req in enumerate(idx_mapping.tolist()):
        seq_len = int(total_len[req])
        seq = token_ids[req, :seq_len].tolist()
        l_score = max(int(v) for v in scratch[b].tolist())
        l_len = l_score // (max_model_len + 1)
        l_pos = l_score - l_len * (max_model_len + 1)
        draft_ok = [i < k and l_pos + i < seq_len and l_len > 0 for i in range(kp2)]
        draft = [seq[l_pos + i] if draft_ok[i] else 0 for i in range(kp2)]
        if has_corpus:
            g_len, g_draft, g_n = _golden_corpus_draft(
                seq, table, corpus_l, table.shape[2], max_depth, k
            )
            use = g_len > l_len
            match_len, source = (g_len if use else l_len), int(use)
            if use:
                draft, draft_ok = list(g_draft), [i < g_n for i in range(kp2)]
        else:
            match_len, source = l_len, 0
        draft_ok = [d and int(num_sampled[b]) > 0 for d in draft_ok]
        nv = sum(draft_ok[:k])
        num_valid[b] = nv
        drafts[b] = torch.tensor(
            [draft[i] if draft_ok[i] else int(last_sampled[req]) for i in range(k)]
        )
        if adaptive:
            bucket = source * 9 + _len_bucket(max(match_len, 1))
            for i in range(k):
                if draft_ok[i]:
                    conf[b, i] = (float(stats[bucket, i, 0]) + 1.0) / (float(stats[bucket, i, 1]) + 2.0)
            last_bucket[req] = bucket if nv > 0 else -1
            last_valid[req] = nv
    return drafts, num_valid, conf, last_bucket, last_valid


def _sync():
    torch.npu.synchronize() if DEVICE == "npu" else torch.cuda.synchronize()


@pytest.mark.functiontest
@pytest.mark.generalization
@pytest.mark.budget(seconds=30)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(("local_adaptive", False, [2, 3, 0]), id="local_history_adaptive"),
        pytest.param(("corpus_win", True, [2, 2, 2]), id="corpus_match_beats_local"),
        pytest.param(("corpus_empty", True, [2, 2, 2]), id="corpus_empty_table_falls_back"),
    ],
)
def test_suffix_finalize_kernel(case):
    mode, has_corpus, num_sampled = case
    adaptive = mode != "corpus_empty"
    gen = torch.Generator().manual_seed(259)
    max_model_len, k, max_depth, num_buckets, slots = 16, 3, 4, 16, 8
    seqs = [[3, 4, 5, 6, 7], [1, 2, 1, 2, 1, 2, 1], [9, 9, 9]]
    token_ids = torch.randint(0, 8, (3, max_model_len + 1), dtype=torch.int32, generator=gen)
    for r, seq in enumerate(seqs):
        token_ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.int32)
    total_len = torch.tensor([len(s) for s in seqs], dtype=torch.int32)
    idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int32)
    lp1 = max_model_len + 1
    scratch = torch.zeros((3, 2), dtype=torch.int64)  # 合法的 _suffix_local_scan 输出
    scratch[1, 0], scratch[1, 1] = 4 * lp1 + 5, 1 * lp1 + 1
    scratch[2, 0] = 2 * lp1 + 2
    last_sampled = torch.tensor([100, 101, 102], dtype=torch.int64)
    corpus = torch.full((16,), -1, dtype=torch.int32)
    corpus[0:6] = torch.tensor([4, 5, 6, 7, 8, 9], dtype=torch.int32)
    corpus[7:12] = torch.tensor([5, 6, 7, 12, 13], dtype=torch.int32)
    table = _index_corpus(corpus, [0, 7], 0, num_buckets, slots)
    if mode == "corpus_empty":
        table.fill_(-1)
    stats = torch.randint(0, 9, (18, k, 2), dtype=torch.int64, generator=gen)
    last_bucket = torch.full((3,), -1, dtype=torch.int32)
    last_valid = torch.zeros(3, dtype=torch.int32)
    expected = _golden_finalize(
        token_ids, idx_mapping, total_len, num_sampled, last_sampled, scratch,
        max_model_len, corpus, table, has_corpus, adaptive, max_depth, k, stats,
        last_bucket, last_valid,
    )
    dev = torch.device(DEVICE)
    args = [t.to(dev) for t in (token_ids, idx_mapping, total_len, last_sampled, scratch,
                                corpus, table, stats, last_bucket, last_valid)]
    sampled = torch.tensor(num_sampled, dtype=torch.int32, device=dev)
    drafts, num_valid, conf = _launch_finalize(
        args[0], args[1], args[2], sampled, args[3], args[4], max_model_len, args[5],
        args[6], has_corpus, adaptive, max_depth, k, args[7], args[8], args[9],
    )
    _sync()
    assert torch.equal(drafts.cpu(), expected[0]) and drafts.dtype == torch.int64
    assert torch.equal(num_valid.cpu(), expected[1]) and num_valid.dtype == torch.int32
    torch.testing.assert_close(conf.cpu(), expected[2], rtol=1e-5, atol=1e-6)
    assert torch.equal(args[8].cpu(), expected[3]) and torch.equal(args[9].cpu(), expected[4])
