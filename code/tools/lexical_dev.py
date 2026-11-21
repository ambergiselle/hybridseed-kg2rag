"""Lexical seed retrieval for KG2RAG, Phase 1 (no LLM). Dev only. Run from code/ (vllm_test env, GPU):
    python tools/lexical_dev.py --out_dir ../output/bioasq/lexical

Pre-declared bar (fixed before any result was computed; also at the top of the report):
    "A lexical method L earns an answer-level (Stage 3) dev run only if dense+L fusion (RRF or
    DAT-select) beats dense on Setting B answer-bearing Hit@10 or Hit@1 by >= 3 points with gains >
    losses, AND is not worse than dense on the same metric in open retrieval (containment labels).
    Results tuned on dev are reported as dev-tuned."

Settings
  closed: Setting B dev pools (gold + distractors_hard15.json), re-derived exactly as the pipeline
          (tools/k_sensitivity.py): dedup by chunk id; dense = pipeline VectorStoreIndex scores; ranking
          by (-score, MD5(qid + chunk_id)); doc-level answer-bearing Hit@k (docs by first appearance in the
          top-k chunks; 145 questions), MRR@10 over the top-10 docs.
  open:   the shared open corpus of tools/open_step0.py (46,242 passages; cached mxbai embeddings and
          L0 BM25 index); passage-level Hit@k / MRR@10 over containment answer-bearing labels (146 q);
          ranking tools/open_step0.ranked_top (exact at the cut).
Retrievers (lexical side L)
  L0  pipeline BM25: rank_bm25.BM25Okapi(k1 1.5, b 0.75, eps 0.25) over retrievers.tokenize (\\w+, lower).
  L1  biomedical tokenisation (bio_tokens below), BM25 k1 1.5 / b 0.75 (same formula, sparse impl.).
  L2  L1 with (k1, b) picked on Setting B dev Hit@10 over K1 x B (ties: higher MRR@10, then higher
      Hit@1, then the default (1.5, 0.75) if tied, else grid order). DEV-TUNED. Same (k1, b) in open.
  L3  L2 + RM3: top-5 L2 docs weighted by normalised L2 score; P(w|d) = tf / |d| (L1 doc tokens);
      top-10 terms, renormalised; query = 0.5 * original (tf / |q|) + 0.5 * feedback; BM25(L2) weighted.
  L4  L2 + abbreviation expansion (resources from tools/lexical_abbrev.py, scispaCy): corpus dictionary
      short -> most frequent long form (count >= 2) and long -> most frequent short form (count >= 2,
      long form >= 2 words); a short form found in the question (case-sensitive, not inside a word)
      adds its long form; a long form found (lower-cased, word boundaries) adds its short form; pairs
      detected in the question itself add nothing new (both forms are already there). Added forms
      are tokenised with the doc-side L1 tokenizer and appended once. Skipped if the resource is missing.
  S1  SPLADE naver/splade-cocondenser-ensembledistil (naver/splade-v3 is gated for this account),
      max_length 256, fp32 on GPU, max-pooled log(1 + relu(logits)), dot product.
Fusion: dense + L RRF, k = 60, over FULL rankings (min-rank ties), then cut.
Metrics: Hit@1/3/5/10, MRR@10, gains / losses vs dense at each k, oracle dense-or-L Hit@k.

Refuses to write unless (closed) dense / L0 / dense+L0 RRF top-10 match the saved dev seeds 200/200
and L0 Hit@10 = 0.772, and (open) dense / L0 / RRF match retrieval_dev.json 200/200 and L0 containment
Hit@10 = 0.795. Appends to <out_dir>/lexical_dev.md (must contain exactly the bar stub); writes
<out_dir>/lexical_dev_phase1_perq.json (refuses to overwrite); caches SPLADE corpus vectors in
<out_dir>/splade_open_csr.npz.
"""
import argparse
import hashlib
import json
import logging
import os
import pickle
import re
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))  # code/tools (a ~/.local `tools` pkg shadows it)
logging.disable(logging.WARNING)

import evaluate as E  # noqa: E402
from retrievers import scores_to_ranks, tie_break_key, tokenize  # noqa: E402
from k_sensitivity import ab_chunks, doc_list  # noqa: E402,F401
from open_step0 import ranked_top  # noqa: E402

D = "../data/bioasq"
KS = (1, 3, 5, 10)
K1S, BS = (0.9, 1.2, 1.5, 2.0), (0.3, 0.5, 0.75, 0.9)
SPLADE = "naver/splade-cocondenser-ensembledistil"
BAR = ('"A lexical method L earns an answer-level (Stage 3) dev run only if dense+L fusion (RRF or DAT-select) '
       'beats dense on Setting B answer-bearing Hit@10 or Hit@1 by >= 3 points with gains > losses, AND is not worse '
       'than dense on the same metric in open retrieval (containment labels). Results tuned on dev are reported as '
       'dev-tuned."')
STUB = ("# Lexical seed retrieval for KG2RAG (dev, BioASQ factoid)\n\n"
        f"**Pre-declared bar (written before computing anything):** {BAR}\n\n")
LEX = ("L0", "L1", "L2", "L3", "L4", "S1")
DESC = {"L0": "L0 BM25 (pipeline)", "L1": "L1 BM25 + bio tokens", "L2": "L2 = L1 + k1/b (dev-tuned)",
        "L3": "L3 = L2 + RM3", "L4": "L4 = L2 + abbrev. expansion", "S1": "S1 SPLADE"}

# ------------------------------------------------------------------ L1 tokenizer
GREEK = dict(zip("αβγδεζηθικλμνξοπρσςτυφχψω",
                 "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma "
                 "sigma tau upsilon phi chi psi omega".split()))
GREEK["µ"] = "mu"  # micro sign
QWORDS = frozenset("which what who whom whose when where why how name names list describe define give tell identify "
                   "mention".split())
BIOSTOP = frozenset("patient patients study studies associated association role effect effects result results method "
                    "methods using used use based case cases report reported analysis".split())
TOK_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def bio_tokens(text, query=False):
    """Lower-case, Greek letters -> names, alphanumeric tokens with internal hyphens kept; a hyphenated
    token is indexed joined AND split (il-6 -> il6, il, 6); biomedical stopwords dropped (both sides);
    question words dropped (query side)."""
    s = "".join(GREEK.get(ch, ch) for ch in text.lower())
    out = []
    for m in TOK_RE.finditer(s):
        t = m.group(0)
        parts = t.split("-")
        out += [t.replace("-", "")] + parts if len(parts) > 1 else [t]
    drop = BIOSTOP | QWORDS if query else BIOSTOP
    return [t for t in out if t not in drop]


class SparseBM25:
    """rank_bm25.BM25Okapi scoring (same idf with eps floor, same tf saturation) as a sparse matrix, so
    queries can carry term weights (RM3) and (k1, b) can be swept."""

    def __init__(self, docs, k1=1.5, b=0.75, eps=0.25):
        self.vocab, rows, cols, vals = {}, [], [], []
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                rows.append(i)
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                vals.append(c)
        n, v = len(docs), max(len(self.vocab), 1)
        tf = sp.csr_matrix((np.asarray(vals, float), (rows, cols)), shape=(n, v))
        df = np.bincount(np.asarray(cols, dtype=np.int64), minlength=v)
        idf = np.log(n - df + 0.5) - np.log(df + 0.5)
        idf[idf < 0] = eps * idf.sum() / len(idf)
        dl = np.array([len(d) for d in docs], float)
        denom = k1 * (1 - b + b * dl / (dl.sum() / n))
        r = np.repeat(np.arange(n), np.diff(tf.indptr))
        w = idf[tf.indices] * (tf.data * (k1 + 1) / (tf.data + denom[r]))
        self.W, self.n = sp.csr_matrix((w, tf.indices, tf.indptr), shape=tf.shape).tocsc(), n

    def scores(self, qw):
        cols = [(self.vocab[t], w) for t, w in qw.items() if t in self.vocab]
        if not cols:
            return np.zeros(self.n)
        idx, ws = zip(*cols)
        return np.asarray(self.W[:, list(idx)] @ np.asarray(ws, float)).ravel()


def rm3_query(qtoks, base, doc_toks, top_idx, fb_terms=10, orig_w=0.5):
    w = np.asarray([max(base[i], 0.0) for i in top_idx], float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(top_idx), 1.0 / len(top_idx))
    rel = Counter()
    for wd, i in zip(w, top_idx):
        toks = doc_toks[i]
        for t, c in Counter(toks).items():
            rel[t] += wd * c / len(toks)
    top = sorted(rel.items(), key=lambda x: (-x[1], x[0]))[:fb_terms]
    z = sum(v for _, v in top) or 1.0
    q = Counter({t: orig_w * c / len(qtoks) for t, c in Counter(qtoks).items()}) if qtoks else Counter()
    for t, v in top:
        q[t] += (1 - orig_w) * v / z
    return dict(q)


# ------------------------------------------------------------------ abbreviation expansion (L4)
def abbrev_tables(res):
    s2l, l2s = {}, {}
    for s, lst in res["corpus_dict"].items():
        if len(s) < 2 or not lst:
            continue
        if lst[0][1] >= 2:
            s2l[s] = lst[0][0]
        for l, c in lst:
            if c >= 2 and len(l.split()) >= 2 and (l not in l2s or c > l2s[l][1]):
                l2s[l] = (s, c)
    return s2l, {l: s for l, (s, _) in l2s.items()}


def expansions(question, s2l, l2s):
    ql, add = question.lower(), []
    for s, l in s2l.items():
        if s in question and re.search(rf"(?<!\w){re.escape(s)}(?!\w)", question) and l not in ql:
            add.append(l)
    for l, s in l2s.items():
        if l in ql and re.search(rf"(?<!\w){re.escape(l)}(?!\w)", ql) and not re.search(rf"(?<!\w){re.escape(s)}(?!\w)", question):
            add.append(s)
    return sorted(set(add))


# ------------------------------------------------------------------ SPLADE
class Splade:
    def __init__(self, name=SPLADE, max_length=256):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.torch, self.max_length = torch, max_length
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).cuda().eval()

    def encode(self, texts, bs=32, desc=None):
        from tqdm import tqdm
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        rows = [None] * len(texts)
        it = range(0, len(texts), bs)
        for s in (tqdm(it, desc=desc, mininterval=30, file=sys.stdout) if desc else it):
            idx = order[s:s + bs]
            enc = self.tok([texts[i] for i in idx], max_length=self.max_length, truncation=True, padding=True,
                           return_tensors="pt").to("cuda")
            with torch.no_grad():
                v = torch.log1p(torch.relu(self.model(**enc).logits)) * enc["attention_mask"].unsqueeze(-1)
                v = v.amax(dim=1).cpu().numpy()
            for j, i in enumerate(idx):
                nz = np.nonzero(v[j])[0]
                rows[i] = sp.csr_matrix((v[j][nz], (np.zeros(len(nz), int), nz)), shape=(1, v.shape[1]))
        return sp.vstack(rows).tocsr()


def minrank(s):
    """retrievers.scores_to_ranks (1 + number of strictly higher scores), vectorised."""
    s = np.asarray(s)
    return 1 + len(s) - np.searchsorted(np.sort(s), s, side="right")


def stage(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


# ------------------------------------------------------------------ closed Setting B pools
def run_closed(dev, embed_model, splade, s2l, l2s, step1, saved_dir):
    from llama_index.core import Settings, VectorStoreIndex
    from tqdm import tqdm
    from kg_rag_distractor import bioasq_candidates, build_chunks, load_ragmini_corpus, ordered_unique_doc_keys
    from retrievers import build_retriever
    Settings.embed_model = embed_model
    lookup, all_ids = load_ragmini_corpus()
    dist = json.load(open(f"{D}/distractors_hard15.json"))
    saved = {r: json.load(open(f"{saved_dir}/dev_plain_{r}_hardB.json"))["seed_docs"]
             for r in ("dense", "bm25", "rrf")}
    pools, chk = {}, dict(saved_docs={r: 0 for r in saved}, step1_chunks={r: 0 for r in saved},
                          pipeline_lists={r: 0 for r in saved}, sparse_L0_top10=0)
    stage("closed: re-deriving Setting B pools (dense via pipeline VectorStoreIndex, L0 via BM25Okapi)")
    for q in tqdm(dev, desc="closed pools", mininterval=10, file=sys.stdout):
        qid = str(q["id"])
        _, dc, _, _ = build_chunks(bioasq_candidates(q, lookup, all_ids, 15, saved=dist), {})
        idx = VectorStoreIndex(dc, show_progress=False)
        ret = build_retriever("rrf", idx, dc, top_k=10, qid=q["id"])
        ids, texts = [n.id_ for n in ret.doc_chunks], [n.text for n in ret.doc_chunks]
        dense, l0 = ret.dense_scores(q["body"]), ret.bm25_scores(q["body"])
        pools[qid] = dict(ids=ids, texts=texts, dense=np.asarray(dense, float), L0=np.asarray(l0, float))
        rk = lambda s: [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-s[i], tie_break_key(q["id"], ids[i])))[:10]]
        rrf = [1 / (60 + a) + 1 / (60 + b) for a, b in zip(scores_to_ranks(dense), scores_to_ranks(l0))]
        mine = {"dense": rk(dense), "bm25": rk(l0), "rrf": rk(rrf)}
        for r in saved:
            pipe = [n.node.id_ for n in build_retriever(r, idx, dc, top_k=10, qid=q["id"]).retrieve(q["body"])]
            chk["pipeline_lists"][r] += mine[r] == pipe
            chk["saved_docs"][r] += doc_list(mine[r]) == saved[r][qid]
            if step1:
                name = {"dense": "dense (baseline)", "bm25": "bm25", "rrf": "dense+BM25 RRF"}[r]
                chk["step1_chunks"][r] += mine[r] == step1["B"]["chunks"][name][qid]
        sl0 = SparseBM25([tokenize(t) for t in texts]).scores(Counter(tokenize(q["body"])))
        chk["sparse_L0_top10"] += rk(sl0) == mine["bm25"]
    stage(f"closed checks: {chk}")
    # SPLADE on all unique pool texts
    uniq = sorted({t for p in pools.values() for t in p["texts"]})
    stage(f"closed: SPLADE encoding {len(uniq)} unique pool passages + 200 questions")
    M = splade.encode(uniq, desc="splade pools")
    row = {t: i for i, t in enumerate(uniq)}
    Q = splade.encode([q["body"] for q in dev])
    for j, q in enumerate(dev):
        p = pools[str(q["id"])]
        p["S1"] = np.asarray((M[[row[t] for t in p["texts"]]] @ Q[j].T).todense()).ravel()
    # L1 / grid / L2 / L3 / L4
    stage("closed: L1 + k1/b grid")
    for q in dev:
        p = pools[str(q["id"])]
        p["toks"] = [bio_tokens(t) for t in p["texts"]]
        p["qtoks"] = bio_tokens(q["body"], query=True)
        p["exp"] = expansions(q["body"], s2l, l2s) if s2l is not None else []
        p["L1"] = SparseBM25(p["toks"]).scores(Counter(p["qtoks"]))
    return pools, chk


def closed_lists(pools, dev, method):
    out = {}
    for q in dev:
        qid, p = str(q["id"]), pools[str(q["id"])]
        s = p[method]
        out[qid] = [p["ids"][i] for i in sorted(range(len(p["ids"])), key=lambda i: (-s[i], tie_break_key(q["id"], p["ids"][i])))[:10]]
    return out


def closed_rrf(pools, dev, method):
    for q in dev:
        p = pools[str(q["id"])]
        p[f"rrf_{method}"] = np.asarray([1 / (60 + a) + 1 / (60 + b) for a, b in
                                         zip(scores_to_ranks(list(p["dense"])), scores_to_ranks(list(p[method])))])
    return closed_lists(pools, dev, f"rrf_{method}")


def closed_metrics(lists, dev):
    out = {}
    for q in dev:
        qid, ab = str(q["id"]), E.answer_bearing_docs(q)
        if not ab:
            continue
        top = lists[qid]
        out[qid] = dict(hit={k: E.hit_rate_at_k(doc_list(top[:k]), ab, k) for k in KS},
                        rr=E.retrieval_mrr(doc_list(top), ab), top10=top)
    return out


def open_metrics(lists, labels, ids):
    out = {}
    for qid, top in lists.items():
        rel = set(labels[qid]["containment_ab"])
        if not rel:
            continue
        out[qid] = dict(hit={k: int(any(i in rel for i in top[:k])) for k in KS},
                        rr=next((1.0 / r for r, i in enumerate(top[:10], 1) if i in rel), 0.0),
                        top10=[ids[i] for i in top[:10]])
    return out


def agg(per, base=None):
    qs = list(per)
    r = {f"hit@{k}": sum(per[q]["hit"][k] for q in qs) / len(qs) for k in KS}
    r["mrr"] = sum(per[q]["rr"] for q in qs) / len(qs)
    r["n"] = len(qs)
    if base is not None:
        for k in KS:
            r[f"g@{k}"] = sum(per[q]["hit"][k] > base[q]["hit"][k] for q in qs)
            r[f"l@{k}"] = sum(per[q]["hit"][k] < base[q]["hit"][k] for q in qs)
    return r


def oracle(a, b):
    return {q: dict(hit={k: max(a[q]["hit"][k], b[q]["hit"][k]) for k in KS}, rr=max(a[q]["rr"], b[q]["rr"]))
            for q in a}


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/lexical")
    p.add_argument("--open_dir", default="../output/bioasq/open")
    p.add_argument("--step1_seeds", default="../output/bioasq/kgseed/step1_seeds.json")
    p.add_argument("--saved_dir", default="../output/bioasq/thesis2")
    a = p.parse_args()
    O = a.out_dir
    md, js = f"{O}/lexical_dev.md", f"{O}/lexical_dev_phase1_perq.json"
    if os.path.exists(js):
        sys.exit(f"refusing to overwrite {js}")
    if not os.path.exists(md) or open(md).read() != STUB:
        sys.exit(f"{md} must exist and contain exactly the pre-declared bar stub")
    here = os.path.dirname(os.path.abspath(__file__))
    git = lambda *c: subprocess.run(["git", *c], cwd=here, capture_output=True, text=True)
    me = os.path.abspath(__file__)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/lexical_dev.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    abbrev_commit = git("log", "-1", "--format=%h", "--", os.path.join(here, "lexical_abbrev.py")).stdout.strip()

    dev = json.load(open(f"{D}/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    ab_path = f"{O}/abbrev_dev.json"
    ab_res = json.load(open(ab_path)) if os.path.exists(ab_path) else None
    s2l, l2s = abbrev_tables(ab_res) if ab_res else (None, None)
    stage(f"abbrev resource: {'loaded, %d short->long, %d long->short' % (len(s2l), len(l2s)) if ab_res else 'MISSING (L4 skipped)'}")
    step1 = json.load(open(a.step1_seeds)) if os.path.exists(a.step1_seeds) else None

    from open_step0 import get_embed, load_corpus
    embed = get_embed("cuda")
    stage(f"loading SPLADE {SPLADE}")
    splade = Splade()

    # ============================ closed
    pools, cchk = run_closed(dev, embed, splade, s2l, l2s, step1, a.saved_dir)
    C = {"dense": closed_metrics(closed_lists(pools, dev, "dense"), dev)}
    for m in ("L0", "L1", "S1"):
        C[m] = closed_metrics(closed_lists(pools, dev, m), dev)
    grid = {}
    for k1 in K1S:
        for b in BS:
            for q in dev:
                pp = pools[str(q["id"])]
                pp["g"] = SparseBM25(pp["toks"], k1=k1, b=b).scores(Counter(pp["qtoks"]))
            grid[(k1, b)] = agg(closed_metrics(closed_lists(pools, dev, "g"), dev))
            stage(f"grid k1={k1} b={b}: Hit@10 {grid[(k1, b)]['hit@10']:.3f} MRR {grid[(k1, b)]['mrr']:.3f} Hit@1 {grid[(k1, b)]['hit@1']:.3f}")
    best = max(grid, key=lambda kb: (round(grid[kb]["hit@10"], 9), round(grid[kb]["mrr"], 9), round(grid[kb]["hit@1"], 9),
                                     kb == (1.5, 0.75), -K1S.index(kb[0]) * 10 - BS.index(kb[1])))
    K1, B = best
    stage(f"L2 chosen (dev-tuned on Setting B Hit@10): k1={K1} b={B}")
    for q in dev:
        pp = pools[str(q["id"])]
        bm = SparseBM25(pp["toks"], k1=K1, b=B)
        pp["L2"] = bm.scores(Counter(pp["qtoks"]))
        top5 = sorted(range(len(pp["ids"])), key=lambda i: (-pp["L2"][i], tie_break_key(q["id"], pp["ids"][i])))[:5]
        pp["L3"] = bm.scores(rm3_query(pp["qtoks"], pp["L2"], pp["toks"], top5))
        pp["L4"] = bm.scores(Counter(pp["qtoks"] + [t for e in pp["exp"] for t in bio_tokens(e)]))
    lex = [m for m in LEX if m != "L4" or ab_res]
    for m in ("L2", "L3", "L4"):
        if m in lex:
            C[m] = closed_metrics(closed_lists(pools, dev, m), dev)
    for m in lex:
        C[f"rrf_{m}"] = closed_metrics(closed_rrf(pools, dev, m), dev)
        stage(f"closed / {m}: Hit@10 {agg(C[m])['hit@10']:.3f}; dense+{m} RRF Hit@10 {agg(C['rrf_' + m])['hit@10']:.3f} Hit@1 {agg(C['rrf_' + m])['hit@1']:.3f}")

    # ============================ open
    stage("open: loading corpus, embeddings, L0 BM25, labels, saved runs")
    corpus, _ = load_corpus(f"{a.open_dir}/corpus.jsonl")
    ids, texts = [x["id"] for x in corpus], [x["text"] for x in corpus]
    P = np.load(f"{a.open_dir}/corpus_emb.npy")
    bm25_l0 = pickle.load(open(f"{a.open_dir}/bm25.pkl", "rb"))
    labels = json.load(open(f"{a.open_dir}/labels_dev.json"))["labels"]
    saved_runs = json.load(open(f"{a.open_dir}/retrieval_dev.json"))
    assert saved_runs["ids"] == ids
    stage("open: L1 tokenising corpus + building L1 / L2 indexes")
    ctoks = [bio_tokens(t) for t in texts]
    bm_l1, bm_l2 = SparseBM25(ctoks), SparseBM25(ctoks, k1=K1, b=B)
    sp_path = f"{O}/splade_open_csr.npz"
    if os.path.exists(sp_path):
        S_open = sp.load_npz(sp_path)
        stage(f"open: SPLADE corpus vectors loaded from cache {sp_path}")
    else:
        stage(f"open: SPLADE encoding {len(texts)} corpus passages")
        S_open = splade.encode(texts, desc="splade open")
        sp.save_npz(sp_path, S_open)
    S_q = splade.encode([q["body"] for q in dev])
    ochk = dict(dense_top50=0, L0_top50=0, rrf_top10=0)
    OL = {m: {} for m in ["dense"] + lex + [f"rrf_{m}" for m in lex]}
    from tqdm import tqdm
    stage("open: retrieval per question")
    for j, q in enumerate(tqdm(dev, desc="open queries", mininterval=10, file=sys.stdout)):
        qid = str(q["id"])
        qv = np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        dense = P @ qv
        sc = {"L0": np.asarray(bm25_l0.get_scores(tokenize(q["body"])))}
        qt = bio_tokens(q["body"], query=True)
        sc["L1"] = bm_l1.scores(Counter(qt))
        sc["L2"] = bm_l2.scores(Counter(qt))
        top5 = ranked_top(sc["L2"], ids, qid, 5)
        sc["L3"] = bm_l2.scores(rm3_query(qt, sc["L2"], ctoks, top5))
        if ab_res:
            sc["L4"] = bm_l2.scores(Counter(qt + [t for e in expansions(q["body"], s2l, l2s) for t in bio_tokens(e)]))
        sc["S1"] = np.asarray((S_open @ S_q[j].T).todense()).ravel()
        d50 = ranked_top(dense, ids, qid, 50)
        OL["dense"][qid] = d50[:10]
        rd = minrank(dense)
        if j == 0:
            assert list(rd) == scores_to_ranks(list(dense))
        for m in lex:
            top = ranked_top(sc[m], ids, qid, 50 if m == "L0" else 10)
            OL[m][qid] = top[:10]
            OL[f"rrf_{m}"][qid] = ranked_top(1.0 / (60 + rd) + 1.0 / (60 + minrank(sc[m])), ids, qid, 10)
            if m == "L0":
                ochk["L0_top50"] += top == saved_runs["runs"][qid]["bm25"]
        ochk["dense_top50"] += d50 == saved_runs["runs"][qid]["dense"]
        ochk["rrf_top10"] += OL["rrf_L0"][qid] == saved_runs["runs"][qid]["rrf"]
    stage(f"open checks: {ochk}")
    Op = {m: open_metrics(v, labels, ids) for m, v in OL.items()}

    # ============================ checks
    fails = []
    for r in ("dense", "bm25", "rrf"):
        if cchk["saved_docs"][r] != 200 or cchk["pipeline_lists"][r] != 200 or (step1 and cchk["step1_chunks"][r] != 200):
            fails.append(f"closed {r}: {cchk}")
    if f"{agg(C['L0'])['hit@10']:.3f}" != "0.772" or agg(C["L0"])["n"] != 145:
        fails.append(f"closed L0 Hit@10 {agg(C['L0'])['hit@10']:.3f} (n {agg(C['L0'])['n']}), expected 0.772 (145)")
    if any(v != 200 for v in ochk.values()):
        fails.append(f"open: {ochk}")
    if f"{agg(Op['L0'])['hit@10']:.3f}" != "0.795" or agg(Op["L0"])["n"] != 146:
        fails.append(f"open L0 containment Hit@10 {agg(Op['L0'])['hit@10']:.3f} (n {agg(Op['L0'])['n']}), expected 0.795 (146)")
    if fails:
        stage("NOT WRITING; checks failed:\n  " + "\n  ".join(fails))
        sys.exit(1)

    # ============================ report
    A = {"closed": {m: agg(v, C["dense"]) for m, v in C.items()}, "open": {m: agg(v, Op["dense"]) for m, v in Op.items()}}
    ORC = {"closed": {m: agg(oracle(C["dense"], C[m]), C["dense"]) for m in lex},
           "open": {m: agg(oracle(Op["dense"], Op[m]), Op["dense"]) for m in lex}}
    L = ["## Phase 1 (no LLM)", "",
         f"Code: `code/tools/lexical_dev.py` at commit `{commit}`; abbreviation resource `code/tools/lexical_abbrev.py` "
         f"(commit `{abbrev_commit}`, scispaCy venv). Branch feat/lexical (from feat/k-sensitivity 6e21105 + "
         "open-retrieval tools cherry-picked as 48bafd0 / d5aad20 / e427864 from 8e63d65 / f0779cb / e62216d). "
         "GPU: mxbai (dense) and SPLADE only; no LLM.", "",
         "### Verification", "",
         f"- Closed Setting B: dense / L0 / dense+L0 RRF top-10 vs saved dev seed docs "
         f"{cchk['saved_docs']}; vs pipeline `build_retriever` lists {cchk['pipeline_lists']}; chunk ids vs "
         f"`step1_seeds.json` {cchk['step1_chunks']} (all of 200). Sparse BM25 re-implementation with the L0 tokenizer "
         f"= BM25Okapi top-10 for {cchk['sparse_L0_top10']}/200 pools.",
         f"- Closed L0 answer-bearing Hit@10 = {A['closed']['L0']['hit@10']:.3f} (n = {A['closed']['L0']['n']}; reference 0.772).",
         f"- Open: dense top-50 / L0 top-50 / dense+L0 RRF top-10 vs `retrieval_dev.json`: {ochk} (of 200). "
         f"Open L0 containment answer-bearing Hit@10 = {A['open']['L0']['hit@10']:.3f} (n = {A['open']['L0']['n']}; reference 0.795).", "",
         "### Mining confound", "",
         "Setting B hard distractors were mined with BM25 (L0 tokenizer) + mxbai. Retrievers that were not used in "
         "mining (SPLADE, re-tokenised / re-weighted BM25: L1-L4) face distractors that were never chosen to fool them, "
         "so they may look better in Setting B for that reason alone. Open retrieval (one shared corpus, no mined "
         "distractors) is the check; the bar requires it.", "",
         "### What L0's tokenizer does (`retrievers.tokenize` = `re.findall(r\"\\w+\", text.lower())`)", "",
         "`\\w` is Unicode-aware, so Greek letters survive as their own tokens (α, κb) but never match a spelled-out "
         "'alpha'; every hyphen splits (IL-6 -> il, 6; the pieces '6', 'il' are frequent and weak); slashes split; "
         "nothing is removed (question words and generic words stay). L1 = `bio_tokens` (query side drops question words).", "",
         "| # | Source | Text | L0 tokens | L1 tokens |", "|---|---|---|---|---|"]
    gene = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|[α-ωΑ-Ω]")
    exq = [q for q in dev if gene.search(q["body"])][:5]
    exs = []
    for q in exq:
        sn = sorted((s["text"] for s in q["snippets"] if gene.search(s["text"])), key=len)
        if sn:
            exs.append((q, sn[0][:220]))
    rows_ex = [("question", q["body"], tokenize(q["body"]), bio_tokens(q["body"], query=True)) for q in exq] + \
              [("passage", t, tokenize(t), bio_tokens(t)) for q, t in exs[:5]]
    for i, (src, t, t0, t1) in enumerate(rows_ex[:10], 1):
        cell = lambda x: " ".join(x).replace("|", "\\|")
        L.append(f"| {i} | {src} | {t.replace('|', '/')} | {cell(t0)} | {cell(t1)} |")
    L += ["", f"Question words removed (query side): {', '.join(sorted(QWORDS))}. Biomedical stopwords (both sides): "
          f"{', '.join(sorted(BIOSTOP))}. Greek: {len(GREEK)} letters -> names.", "",
          "### L2 k1/b grid (Setting B dev, L1 tokenisation) — DEV-TUNED", "",
          "Hit@10 / MRR@10 / Hit@1, answer-bearing (145 q). Chosen by Hit@10, then MRR@10, then Hit@1, then the default.", "",
          "| k1 \\ b | " + " | ".join(str(b) for b in BS) + " |", "|---|" + "---|" * len(BS)]
    for k1 in K1S:
        L.append(f"| {k1} | " + " | ".join(
            ("**" if (k1, b) == best else "") + f"{grid[(k1, b)]['hit@10']:.3f} / {grid[(k1, b)]['mrr']:.3f} / {grid[(k1, b)]['hit@1']:.3f}"
            + ("**" if (k1, b) == best else "") for b in BS) + " |")
    L += ["", f"Chosen: **k1 = {K1}, b = {B}** (used unchanged for L2-L4 in both settings).", ""]
    if ab_res:
        nexp = {qid: expansions(gold[qid]["body"], s2l, l2s) for qid in gold}
        withe = [q for q in nexp if nexp[q]]
        mta = ab_res["meta"]
        L += ["### L4 abbreviation resource", "",
              f"scispaCy {mta['scispacy']} / spaCy {mta['spacy']} / {mta['model']}. Corpus pass over {mta['n_passages']} "
              f"passages (tokenizer + detector; identical pair lists to the full pipeline on {mta['sample_agree'][0]}/"
              f"{mta['sample_agree'][1]} sampled passages): {mta['n_pairs']} distinct pairs, {mta['n_short']} short forms; "
              f"dictionary used: {len(s2l)} short->long, {len(l2s)} long->short. Questions with a pair detected in the "
              f"question itself: {sum(bool(v) for v in ab_res['questions'].values())}/200. **Questions expanded: "
              f"{len(withe)}/200.** Note: the open corpus includes test gold snippet texts, so the dictionary saw them "
              "(no labels used).", "", "Examples:", ""]
        for qid in withe[:8]:
            L.append(f"- {gold[qid]['body']} -> + {'; '.join(nexp[qid])}")
        L.append("")
    else:
        L += ["### L4", "", "Skipped: abbreviation resource missing.", ""]
    L += ["### S1", "", f"`{SPLADE}` (`naver/splade-v3` is gated: 403 for this account's token). max_length 256, fp32, GPU.", "",
          "### L3 note", "", "RM3 on a closed pool feeds back from ~27 passages of one question (gold + hard distractors), "
          "so the feedback model is weak/noisy there; open retrieval is the meaningful test.", ""]

    def table(key, title, n_note):
        T = A[key]
        rows = ["dense"] + lex + [f"rrf_{m}" for m in lex]
        nm = lambda m: "dense" if m == "dense" else (DESC[m] if m in DESC else f"dense+{m.split('_')[1]} RRF")
        out = [f"### {title}", "", f"{n_note} Cells: Hit@k (+gain/−loss vs dense at that k).", "",
               "| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |", "|---|---|---|---|---|---|"]
        for m in rows:
            x = T[m]
            cells = [f"{x[f'hit@{k}']:.3f}" + ("" if m == "dense" else f" (+{x[f'g@{k}']}/−{x[f'l@{k}']})") for k in KS]
            out.append(f"| {nm(m)} | " + " | ".join(cells) + f" | {x['mrr']:.3f} |")
        out += ["", "Oracle dense-or-L (per question):", "", "| Oracle | Hit@1 | Hit@3 | Hit@5 | Hit@10 |", "|---|---|---|---|---|"]
        for m in lex:
            x = ORC[key][m]
            out.append(f"| dense or {m} | " + " | ".join(f"{x[f'hit@{k}']:.3f} (+{x[f'g@{k}']})" for k in KS) + " |")
        return out + [""]

    L += table("closed", "Setting B dev pools (closed)", f"Doc-level answer-bearing, n = {A['closed']['dense']['n']}.")
    L += table("open", "Open retrieval dev (46,242 passages)", f"Passage-level, containment answer-bearing labels, n = {A['open']['dense']['n']}.")
    L += ["### Bar check (Phase 1: RRF fusion; DAT-select in Phase 2)", "",
          "B = Setting B Δ vs dense (points) with gains/losses; open = fusion − dense on the same metric (must be ≥ 0).", "",
          "| Fusion | Hit@1: B | Hit@1: open | Hit@10: B | Hit@10: open | Earns Stage 3 run |", "|---|---|---|---|---|---|"]
    verdict = {}
    for m in lex:
        f, cells, ok_any = f"rrf_{m}", [], False
        for k in (1, 10):
            b, o = A["closed"][f], A["open"][f]
            db = 100 * (b[f"hit@{k}"] - A["closed"]["dense"][f"hit@{k}"])
            do = 100 * (o[f"hit@{k}"] - A["open"]["dense"][f"hit@{k}"])
            okb = db >= 3.0 - 1e-9 and b[f"g@{k}"] > b[f"l@{k}"]
            oko = do >= -1e-9
            ok_any |= okb and oko
            cells += [f"{db:+.1f} (+{b[f'g@{k}']}/−{b[f'l@{k}']}) {'✓' if okb else '✗'}", f"{do:+.1f} {'✓' if oko else '✗'}"]
        verdict[f] = ok_any
        L.append(f"| dense+{m} RRF{' (dev-tuned)' if m in ('L2', 'L3', 'L4') else ''} | " + " | ".join(cells) + f" | {'**✓**' if ok_any else '✗'} |")
    L += ["", "L2-L4 use k1/b tuned on Setting B dev: any pass for them is dev-tuned.", ""]
    with open(md, "a") as f:
        f.write("\n".join(L) + "\n")
    json.dump(dict(meta=dict(commit=commit, abbrev_commit=abbrev_commit, k1=K1, b=B, splade=SPLADE, lex=lex,
                             closed_checks=cchk, open_checks=ochk, verdict_rrf=verdict,
                             grid={f"{k1},{b}": v for (k1, b), v in grid.items()}),
                   closed=C, open=Op, aggregate=A, oracle=ORC), open(js, "w"))
    stage(f"wrote {md} (Phase 1) and {js}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
