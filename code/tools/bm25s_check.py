"""bm25s vs rank_bm25 on open retrieval dev: efficiency check only (no answer runs; the pipeline's BM25 is unchanged).
Run from code/ with the separate venv ~/data/envs/bm25s_check (bm25s 0.3.16, rank-bm25 0.2.2, numpy 1.26.4):
    ~/data/envs/bm25s_check/bin/python tools/bm25s_check.py
Same input: the corpus tokens of our setup = retrievers.tokenize (re.findall(r"\\w+", text.lower())) over
output/bioasq/open/corpus.jsonl, checked against the pickled rank_bm25 index (output/bioasq/open/bm25.pkl: corpus size and
every doc length); queries = tokenize(question body), the same token lists (incl. repeats) for both. Same k1 = 1.5, b = 0.75.
rank_bm25 = the pickled BM25Okapi (our setup, epsilon 0.25); its top-10 = ranked_top (-score, md5(qid + passage id)),
checked = the Phase 1 "BM25 alone" open lists 200/200. bm25s variant = method "robertson" (closest to BM25Okapi: same
Robertson IDF log((N-df+0.5)/(df+0.5)) and tf normalisation; bm25s drops the constant (k1+1) factor, clamps negative IDF to
0 where BM25Okapi floors it to epsilon x mean IDF, and scores in float32). Reported: (a) bm25s.retrieve top-10 (its own
order), (b) bm25s scores ranked with our ranked_top tie-break. Hit@10 over the 146 containment-labelled questions.
Latency: per query, CPU, mean over the 200 dev queries, one query at a time (rank_bm25: get_scores + ranked_top; bm25s:
retrieve k=10, and get_scores + ranked_top). Writes output/bioasq/embedders/bm25s_check.md (refuses to overwrite).
"""
import hashlib
import json
import os
import pickle
import platform
import re
import subprocess
import sys
import time

import numpy as np

M = "/media/gsk/disk4t/amber/projects/KG2RAG"
OPEN = f"{M}/output/bioasq/open"
OUT = f"{M}/output/bioasq/embedders/bm25s_check.md"


def tokenize(text):  # = retrievers.tokenize
    return re.findall(r"\w+", text.lower())


def tie_break_key(qid, cid):  # = retrievers.tie_break_key
    return hashlib.md5(f"{qid}{cid}".encode("utf-8")).hexdigest()


def ranked_top(scores, ids, qid, depth):  # = open_step0.ranked_top
    scores = np.asarray(scores)
    if len(scores) > depth:
        thr = np.partition(scores, -depth)[-depth]
        cand = np.nonzero(scores >= thr)[0]
    else:
        cand = np.arange(len(scores))
    cand = sorted(cand, key=lambda i: (-scores[i], tie_break_key(qid, ids[i])))
    return [int(i) for i in cand[:depth]]


def main():
    import bm25s
    import rank_bm25
    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/bm25s_check.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    if os.path.exists(OUT):
        sys.exit(f"refusing to overwrite {OUT}")
    with open(f"{OPEN}/corpus.jsonl") as f:
        f.readline()
        corpus = [json.loads(l) for l in f]
    ids = [c["id"] for c in corpus]
    dev = json.load(open("../data/bioasq/dev_200.json"))
    qids = [str(q["id"]) for q in dev]
    labels = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
    P1 = json.load(open(f"{M}/output/bioasq/embedders/embedders_seeds.json"))["lists"]["open"]["lex_bm25"]

    t0 = time.time()
    toks = [tokenize(c["text"]) for c in corpus]
    t_tok = time.time() - t0
    rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    same_corpus = rb.corpus_size == len(toks) and all(a == len(b) for a, b in zip(rb.doc_len, toks))
    t0 = time.time()
    rb_full = rank_bm25.BM25Okapi(toks)  # build time only; scoring uses the pickled index
    t_rb_build = time.time() - t0
    same_idf = rb_full.idf == rb.idf
    del rb_full
    t0 = time.time()
    bs = bm25s.BM25(k1=1.5, b=0.75, method="robertson")
    bs.index(toks, show_progress=False)
    t_bs_build = time.time() - t0
    qtok = {q: tokenize(d["body"]) for q, d in zip(qids, dev)}

    # rank_bm25 (our setup)
    R, lat_r = {}, []
    for q in qids:
        t0 = time.time()
        s = rb.get_scores(qtok[q])
        top = ranked_top(s, ids, q, 10)
        lat_r.append(time.time() - t0)
        R[q] = dict(scores=s, top=top)
    chk_p1 = sum([ids[i] for i in R[q]["top"]] == P1[q] for q in qids)

    # bm25s
    B, lat_b_ret, lat_b_sc = {}, [], []
    bs.retrieve([qtok[qids[0]]], k=10, show_progress=False, n_threads=0)  # warm-up
    for q in qids:
        t0 = time.time()
        docs, sc = bs.retrieve([qtok[q]], k=10, show_progress=False, n_threads=0)
        lat_b_ret.append(time.time() - t0)
        t0 = time.time()
        s = bs.get_scores(qtok[q])
        top_ours = ranked_top(s, ids, q, 10)
        lat_b_sc.append(time.time() - t0)
        B[q] = dict(native=[int(i) for i in docs[0]], ours=top_ours, scores=s)

    # score agreement: bm25s x (k1 + 1) vs rank_bm25
    k1 = 1.5
    maxrel, corr, floor_q = [], [], 0
    neg_floor = {w for w, v in rb.idf.items() if abs(v - rb.epsilon * rb.average_idf) < 1e-12}
    for q in qids:
        a, b = R[q]["scores"], B[q]["scores"].astype(np.float64) * (k1 + 1)
        maxrel.append(float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-12)))
        corr.append(float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 1.0)
        floor_q += any(t in neg_floor for t in qtok[q])

    def overlap(key):
        same = sum([ids[i] for i in B[q][key]] == [ids[i] for i in R[q]["top"]] for q in qids)
        sset = sum(set(B[q][key]) == set(R[q]["top"]) for q in qids)
        jac = float(np.mean([len(set(B[q][key]) & set(R[q]["top"])) / len(set(B[q][key]) | set(R[q]["top"])) for q in qids]))
        return same, sset, jac

    lab = [q for q in qids if labels[q]["containment_ab"]]
    ab = {q: set(labels[q]["containment_ab"]) for q in qids}
    hit = lambda tops: sum(any(i in ab[q] for i in tops[q][:10]) for q in lab) / len(lab)
    h_r = hit({q: R[q]["top"] for q in qids})
    h_bn = hit({q: B[q]["native"] for q in qids})
    h_bo = hit({q: B[q]["ours"] for q in qids})
    g_l = lambda key: (sum(any(i in ab[q] for i in B[q][key]) and not any(i in ab[q] for i in R[q]["top"]) for q in lab),
                       sum(not any(i in ab[q] for i in B[q][key]) and any(i in ab[q] for i in R[q]["top"]) for q in lab))
    on, oo = overlap("native"), overlap("ours")
    ms = lambda x: 1000 * float(np.mean(x))
    L = ["# bm25s vs rank_bm25 — open retrieval, dev (efficiency check)", "",
         f"Code: `code/tools/bm25s_check.py` at commit `{commit}` (branch feat/embedders-extra), run {time.strftime('%F')} in the separate venv "
         f"`~/data/envs/bm25s_check` (bm25s {bm25s.__version__}, rank-bm25 0.2.2, numpy {np.__version__}, Python {platform.python_version()}, "
         f"backend numpy, single thread for bm25s). No answer runs; the pipeline's BM25 (rank_bm25) is unchanged.", "",
         "## Setup", "",
         f"- Same pre-tokenised corpus and queries for both: `retrievers.tokenize` (lower-cased `\\w+` tokens) over the {len(ids):,} passages of "
         f"`output/bioasq/open/corpus.jsonl`; token counts equal the pickled rank_bm25 index (`bm25.pkl`) for every passage: "
         f"{'yes' if same_corpus else 'NO'}. Queries = the 200 dev question bodies, same token lists (repeats kept) for both.",
         "- Same parameters: k1 = 1.5, b = 0.75.",
         "- rank_bm25 = our setup: the pickled `BM25Okapi` (epsilon 0.25), top-10 by `ranked_top` (score, then MD5(qid + passage id)); "
         f"reproduces the Phase 1 \"BM25 alone\" open lists {chk_p1}/200.",
         "- bm25s variant: `method=\"robertson\"`, the closest to BM25Okapi — same Robertson IDF log((N − df + 0.5)/(df + 0.5)) and the same "
         "tf / length normalisation. Remaining differences: bm25s omits the constant (k1 + 1) factor (rank-preserving); terms in more than half "
         "of the passages get IDF 0 in bm25s but epsilon × mean IDF in BM25Okapi; bm25s scores in float32.",
         f"- Score agreement (bm25s × (k1 + 1) vs rank_bm25, full 46,242-score vectors): Pearson r mean {np.mean(corr):.6f} (min {np.min(corr):.6f}); "
         f"max relative difference mean {np.mean(maxrel):.2e} (max {np.max(maxrel):.2e}). {len(neg_floor)} vocabulary terms carry the BM25Okapi "
         f"epsilon floor; {floor_q}/200 queries contain at least one of them.", "",
         "## Top-10 overlap with rank_bm25 (200 questions)", "",
         "| bm25s ranking | identical ordered top-10 | identical top-10 set | mean Jaccard of the top-10 sets |", "|---|---|---|---|",
         f"| (a) `bm25s.retrieve` (its own order and ties) | {on[0]}/200 | {on[1]}/200 | {on[2]:.4f} |",
         f"| (b) bm25s scores, our `ranked_top` tie-break | {oo[0]}/200 | {oo[1]}/200 | {oo[2]:.4f} |", "",
         f"## Hit@10 (containment answer-bearing labels, {len(lab)} questions)", "",
         "| Retriever | Hit@10 | gains / losses vs rank_bm25 |", "|---|---|---|",
         f"| rank_bm25 (our setup) | {h_r:.3f} | – |",
         f"| bm25s robertson, (a) native | {h_bn:.3f} | {g_l('native')[0]} / {g_l('native')[1]} |",
         f"| bm25s robertson, (b) our tie-break | {h_bo:.3f} | {g_l('ours')[0]} / {g_l('ours')[1]} |", "",
         "## Latency (CPU, one query at a time, mean over the 200 dev queries)", "",
         "| Step | rank_bm25 | bm25s |", "|---|---|---|",
         f"| score all passages + top-10 | {ms(lat_r):.1f} ms (get_scores + ranked_top) | {ms(lat_b_ret):.2f} ms (`retrieve`, k = 10); "
         f"{ms(lat_b_sc):.2f} ms (get_scores + ranked_top) |",
         f"| speed-up | 1× | {np.mean(lat_r) / np.mean(lat_b_ret):.0f}× (`retrieve`); {np.mean(lat_r) / np.mean(lat_b_sc):.0f}× (get_scores + ranked_top) |",
         f"| index build (all {len(ids):,} passages, from the token lists) | {t_rb_build:.1f} s (rebuilt index has the same IDF table as `bm25.pkl`: {'yes' if same_idf else 'NO'}) | {t_bs_build:.1f} s |", "",
         f"Tokenising the corpus once: {t_tok:.1f} s (shared by both). Machine: {platform.processor() or platform.machine()}, "
         f"{os.cpu_count()} logical CPUs.", ""]
    open(OUT, "x").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
