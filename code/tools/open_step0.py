"""Open retrieval, Step 0: seed-level check on dev against ONE shared corpus. Run from code/:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/open_step0.py

No LLM calls, no KG extraction, no Stage 3. Nothing is evaluated on test: test_1400.json is
read only for its gold snippet texts, which become extra corpus passages.

Corpus = rag-mini-bioasq passages kept by pools.skip_empty_passages (the corpus
make_hard_distractors.py uses; drops 'nan' / empty / < 5-word rows) + every gold snippet of
dev_200.json and test_1400.json, de-duplicated by MD5 of the stripped text (a gold snippet equal
to a rag-mini passage keeps the rag-mini entry). IDs: ragmini_<pmid> or gold_<md5[:12]>.

Retrieval reuses the baseline pieces:
  - dense: llama_index HuggingFaceEmbedding(mxbai-embed-large-v1) exactly as init_models
    configures it (get_text_embedding_batch for passages, get_query_embedding for questions;
    normalised, so dot product = cosine, as in VectorStoreIndex)
  - BM25: rank_bm25.BM25Okapi over retrievers.tokenize, scored with retrievers.tokenize(query)
  - ties: retrievers.tie_break_key(qid, passage_id); RRF ranks: retrievers.scores_to_ranks, k = 60
  - fuse_rerank: dense top-10 U BM25 top-10 (dense order, then new BM25), bge-reranker-large
    compute_score(normalize=True), top-10 by (-score, tie_break_key) -- as FuseRerankRetriever
The re-implementations are first checked on the closed Setting B pools against the saved seed
docs of dev_plain_{dense,bm25,rrf}_hardB.json and dev_hardB_fuserank_plain.json.

Labels per dev question (cumulative: strict c containment c same-article):
  strict       corpus passages that are one of the question's gold snippets (MD5 match)
  containment  + passages containing a gold snippet verbatim after whitespace normalisation
  same-article + rag-mini passages whose PMID is a gold snippet's PubMed ID
  answer-bearing version of each: relevant passages containing an exact answer (lower-cased
  substring, as evaluate.answer_bearing_docs), over questions with >= 1 such passage.

Caches in <out_dir>: corpus.jsonl, corpus_emb.npy, bm25.pkl, labels_dev.json; results in
retrieval_dev.json and step0_report.md (refuses to overwrite the report).
"""
import argparse
import bisect
import hashlib
import json
import logging
import os
import pickle
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
logging.disable(logging.WARNING)

import evaluate as E  # noqa: E402
from pools import doc_key_from_url, gold_pmids, skip_empty_passages  # noqa: E402
from retrievers import scores_to_ranks, tie_break_key, tokenize  # noqa: E402

D = "../data/bioasq"
DENSE = "mixedbread-ai/mxbai-embed-large-v1"
LABELS = ("strict", "containment", "same_article")
DEPTH = 50
CLOSED_B = {  # closed-pool Setting B dev, answer-bearing doc-level (145 q), from earlier reports
    "dense": dict(hit=0.931, mrr=0.717), "bm25": dict(hit=0.772, mrr=0.434), "rrf": dict(hit=0.869, mrr=0.717),
    "union": dict(hit=0.945, mrr=0.718), "fuse_rerank": dict(hit=0.924, mrr=0.751)}
NAMES = {"dense": "dense", "bm25": "BM25", "rrf": "dense+BM25 RRF", "union": "union dense+BM25 top-10 (upper bound)",
         "fuse_rerank": "fuse_rerank"}

md5 = lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()
ws = lambda s: re.sub(r"\s+", " ", s).strip()


def get_embed(device="cuda"):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(model_name=DENSE, device=device)  # as kg_rag_distractor.init_models


def ranked_top(scores, ids, qid, depth):
    """Indices of the top-`depth` by (-score, tie_break_key); exact at the cut (all ties kept)."""
    scores = np.asarray(scores)
    if len(scores) > depth:
        thr = np.partition(scores, -depth)[-depth]
        cand = np.nonzero(scores >= thr)[0]
    else:
        cand = np.arange(len(scores))
    cand = sorted(cand, key=lambda i: (-scores[i], tie_break_key(qid, ids[i])))
    return [int(i) for i in cand[:depth]]


def rrf_top(dense, bm25, ids, qid, k=60, depth=10):
    rd, rb = scores_to_ranks(list(dense)), scores_to_ranks(list(bm25))
    fused = [1.0 / (k + a) + 1.0 / (k + b) for a, b in zip(rd, rb)]
    return ranked_top(fused, ids, qid, depth)


def union_list(d10, b10):
    seen, out = set(), []
    for i in d10 + b10:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def fuse_rerank(reranker, question, union, texts, ids, qid, top_k=10):
    sc = reranker.compute_score([(question, texts[i]) for i in union], normalize=True)
    sc = sc if isinstance(sc, list) else [sc]
    order = sorted(range(len(union)), key=lambda j: (-sc[j], tie_break_key(qid, ids[union[j]])))
    return [union[j] for j in order[:top_k]]


# ------------------------------------------------------------------ closed-pool equivalence check
def check_closed(dev, embed, reranker):
    from rank_bm25 import BM25Okapi
    from kg_rag_distractor import bioasq_candidates, build_chunks, load_ragmini_corpus, ordered_unique_doc_keys
    from retrievers import dedup_chunks
    from llama_index.core.schema import NodeWithScore

    T = "../output/bioasq/thesis2"
    saved = {r: json.load(open(f"{T}/dev_plain_{r}_hardB.json"))["seed_docs"] for r in ("dense", "bm25", "rrf")}
    fr = "../output/bioasq/fuserank/dev_hardB_fuserank_plain.json"
    if os.path.exists(fr):
        saved["fuse_rerank"] = json.load(open(fr))["seed_docs"]
    lookup, all_ids = load_ragmini_corpus()
    dist = json.load(open(f"{D}/distractors_hard15.json"))
    mism = {r: 0 for r in saved}
    for q in dev:
        qid = str(q["id"])
        _, dc, _, _ = build_chunks(bioasq_candidates(q, lookup, all_ids, 15, saved=dist), {})
        nodes = dedup_chunks(dc)
        ids, texts = [n.id_ for n in nodes], [n.text for n in nodes]
        P = np.asarray(embed.get_text_embedding_batch(texts), dtype=np.float32)
        qv = np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        dense = P @ qv
        bm25 = BM25Okapi([tokenize(t) for t in texts]).get_scores(tokenize(q["body"]))
        d10, b10 = ranked_top(dense, ids, qid, 10), ranked_top(bm25, ids, qid, 10)
        lists = {"dense": d10, "bm25": b10, "rrf": rrf_top(dense, bm25, ids, qid)}
        if "fuse_rerank" in saved:
            lists["fuse_rerank"] = fuse_rerank(reranker, q["body"], union_list(d10, b10), texts, ids, qid)
        for r, idx in lists.items():
            docs = ordered_unique_doc_keys([NodeWithScore(node=nodes[i], score=0.0) for i in idx])
            mism[r] += docs != saved[r][qid]
    return mism


# ------------------------------------------------------------------ corpus, labels, indexes
def build_corpus(dev, test, path):
    from datasets import load_dataset
    rows = load_dataset("rag-datasets/rag-mini-bioasq", "text-corpus")["passages"]
    n_raw = len(rows)
    corpus, by_md5 = [], {}
    for r in rows:
        if not skip_empty_passages(r["passage"]):
            continue
        t = r["passage"].strip()
        h = md5(t)
        if h in by_md5:
            continue
        by_md5[h] = len(corpus)
        corpus.append(dict(id=f"ragmini_{r['id']}", text=t, source="ragmini", pmid=int(r["id"])))
    n_rm = len(corpus)
    stats = dict(ragmini_rows=n_raw, ragmini_kept=n_rm, gold_snippets=0, gold_unique=0, gold_in_ragmini=0,
                 gold_added=0)
    gold_hashes = set()
    for q in dev + test:
        for s in q["snippets"]:
            stats["gold_snippets"] += 1
            t = s["text"].strip()
            h = md5(t)
            if h in gold_hashes:
                continue
            gold_hashes.add(h)
            stats["gold_unique"] += 1
            if h in by_md5:
                if corpus[by_md5[h]]["source"] == "ragmini":
                    stats["gold_in_ragmini"] += 1
                continue
            by_md5[h] = len(corpus)
            last = s["document"].rstrip("/").split("/")[-1]
            corpus.append(dict(id=f"gold_{h[:12]}", text=t, source="gold", pmid=int(last) if last.isdigit() else None))
            stats["gold_added"] += 1
    stats["corpus"] = len(corpus)
    with open(path, "w") as f:
        f.write(json.dumps({"stats": stats}) + "\n")
        for p in corpus:
            f.write(json.dumps(p) + "\n")
    return corpus, stats


def load_corpus(path):
    with open(path) as f:
        stats = json.loads(f.readline())["stats"]
        return [json.loads(l) for l in f], stats


def build_labels(dev, corpus):
    by_md5 = {md5(p["text"]): i for i, p in enumerate(corpus)}
    sep = "\x00"
    big = sep.join(ws(p["text"]) for p in corpus)
    starts, pos = [], 0
    for p in corpus:
        starts.append(pos)
        pos += len(ws(p["text"])) + 1
    pmid_idx = {}
    for i, p in enumerate(corpus):
        if p["source"] == "ragmini":
            pmid_idx.setdefault(p["pmid"], []).append(i)
    labels, short = {}, {"snippets_lt40": 0, "containment_from_lt40_only": 0}
    for q in dev:
        qid = str(q["id"])
        strict = {by_md5[md5(s["text"].strip())] for s in q["snippets"]}
        cont, short_hits, long_hits = set(strict), set(), set()
        for s in q["snippets"]:
            needle = ws(s["text"])
            if not needle:
                continue
            hits = set()
            j = big.find(needle)
            while j != -1:  # needle has no separator, so a match lies inside one passage
                hits.add(bisect.bisect_right(starts, j) - 1)
                j = big.find(needle, j + 1)
            if len(needle) < 40:
                short["snippets_lt40"] += 1
                short_hits |= hits
            else:
                long_hits |= hits
            cont |= hits
        short["containment_from_lt40_only"] += len(short_hits - long_hits - strict)
        same = set(cont)
        for pm in gold_pmids(q):
            same.update(pmid_idx.get(pm, []))
        answers = [a.lower() for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g])]
        ab = lambda S: sorted(i for i in S if any(a in corpus[i]["text"].lower() for a in answers))
        labels[qid] = {"strict": sorted(strict), "containment": sorted(cont), "same_article": sorted(same),
                       "strict_ab": ab(strict), "containment_ab": ab(cont), "same_article_ab": ab(same)}
    return labels, short


# ------------------------------------------------------------------ metrics
def metrics(lst, rel, ks=(10,)):
    rel = set(rel)
    out = {f"hit@{k}": int(any(i in rel for i in lst[:k])) for k in ks}
    out["mrr"] = next((1.0 / r for r, i in enumerate(lst[:10], 1) if i in rel), 0.0)
    out["recall@10"] = len(set(lst[:10]) & rel) / len(rel)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/open")
    p.add_argument("--reranker", default="../model/bge-reranker-large")
    p.add_argument("--rerank_batch_size", type=int, default=8)
    p.add_argument("--embed_batch_size", type=int, default=16)
    p.add_argument("--skip_closed_check", action="store_true")
    a = p.parse_args()
    O = a.out_dir
    os.makedirs(O, exist_ok=True)
    if not os.path.exists(f"{O}/.gitignore"):
        open(f"{O}/.gitignore", "w").write("*\n")
    report = f"{O}/step0_report.md"
    if os.path.exists(report):
        sys.exit(f"refusing to overwrite {report}")

    from FlagEmbedding import FlagReranker
    from rank_bm25 import BM25Okapi
    dev = json.load(open(f"{D}/dev_200.json"))
    test_snips = [{"snippets": [{"text": s["text"], "document": s["document"]} for s in q["snippets"]]}
                  for q in json.load(open(f"{D}/test_1400.json"))]  # gold snippet texts only
    embed = get_embed()
    embed.embed_batch_size = a.embed_batch_size
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=a.rerank_batch_size)

    closed = None if a.skip_closed_check else check_closed(dev, embed, reranker)
    print("closed-pool Setting B seed-doc mismatches vs saved (of 200):", closed)

    if os.path.exists(f"{O}/corpus.jsonl"):
        corpus, cstats = load_corpus(f"{O}/corpus.jsonl")
    else:
        corpus, cstats = build_corpus(dev, test_snips, f"{O}/corpus.jsonl")
    del test_snips
    print("corpus:", cstats)
    ids, texts = [p_["id"] for p_ in corpus], [p_["text"] for p_ in corpus]

    if os.path.exists(f"{O}/labels_dev.json"):
        lab = json.load(open(f"{O}/labels_dev.json"))
        labels, short = lab["labels"], lab["short"]
    else:
        labels, short = build_labels(dev, corpus)
        json.dump({"labels": labels, "short": short}, open(f"{O}/labels_dev.json", "w"))

    if os.path.exists(f"{O}/corpus_emb.npy"):
        P = np.load(f"{O}/corpus_emb.npy")
    else:
        P = np.asarray(embed.get_text_embedding_batch(texts, show_progress=True), dtype=np.float32)
        np.save(f"{O}/corpus_emb.npy", P)
    assert P.shape[0] == len(corpus)
    if os.path.exists(f"{O}/bm25.pkl"):
        bm25 = pickle.load(open(f"{O}/bm25.pkl", "rb"))
    else:
        bm25 = BM25Okapi([tokenize(t) for t in texts])
        pickle.dump(bm25, open(f"{O}/bm25.pkl", "wb"))

    runs = {}
    for q in dev:
        qid = str(q["id"])
        qv = np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        dense = P @ qv
        bs = bm25.get_scores(tokenize(q["body"]))
        d, b = ranked_top(dense, ids, qid, DEPTH), ranked_top(bs, ids, qid, DEPTH)
        u = union_list(d[:10], b[:10])
        runs[qid] = {"dense": d, "bm25": b, "rrf": rrf_top(dense, bs, ids, qid), "union": u,
                     "fuse_rerank": fuse_rerank(reranker, q["body"], u, texts, ids, qid)}
    json.dump({"runs": runs, "ids": ids}, open(f"{O}/retrieval_dev.json", "w"))

    # ---------------------------------------------------------------- report
    qids = [str(q["id"]) for q in dev]
    gold = {str(q["id"]): q for q in dev}
    R = ["dense", "bm25", "rrf", "union", "fuse_rerank"]

    def agg(r, lab, ab):
        key = f"{lab}_ab" if ab else lab
        qs = [q for q in qids if labels[q][key]]
        ks = (10, 20, 50) if r in ("dense", "bm25") else (10,)
        ms = []
        for q in qs:
            lst = runs[q][r]
            m = metrics(lst, labels[q][key], ks)
            if r == "union":  # whole union (up to 20) is the candidate set
                m["hit@10"] = int(any(i in set(labels[q][key]) for i in lst))
                m["recall@10"] = len(set(lst) & set(labels[q][key])) / len(labels[q][key])
                m["mrr"] = next((1.0 / k for k, i in enumerate(lst, 1) if i in set(labels[q][key])), 0.0)
            ms.append(m)
        return {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]}, len(qs)

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# Open retrieval, Step 0: seed-level check (dev, 200 questions, one shared corpus)", "",
         f"Code commit `{commit}`. No LLM calls, no KG, no Stage 3; nothing evaluated on test.", "",
         "## Corpus", "",
         f"- rag-mini-bioasq rows: {cstats['ragmini_rows']}; kept by `skip_empty_passages` (the filter "
         f"make_hard_distractors.py / pools.py use): {cstats['ragmini_kept']} after MD5 de-duplication. "
         "The dropped rows are almost all the literal string 'nan' (12,220) plus 24 passages under 5 words.",
         f"- Gold snippets in dev_200 + test_1400: {cstats['gold_snippets']} ({cstats['gold_unique']} unique by MD5); "
         f"already a rag-mini passage: {cstats['gold_in_ragmini']}; added as new passages: {cstats['gold_added']}.",
         f"- **Corpus size: {cstats['corpus']} passages.** Indexes: mxbai embeddings ({P.shape[1]}-d, cosine) and "
         "BM25Okapi over `retrievers.tokenize`, cached in this folder.",
         "- PubMed IDs: available. rag-mini `id` is the PubMed ID, and every BioASQ gold snippet has a PubMed "
         "document URL, so the same-article label is used.", ""]
    if closed is not None:
        L += [f"- Equivalence check on the closed Setting B pools (re-implemented ranking vs saved seed docs, 200 "
              f"questions): " + ", ".join(f"{r} {200 - n}/200 identical" for r, n in closed.items()) + ".", ""]
    L += ["## Labels", "",
          "Cumulative: strict ⊆ containment ⊆ same-article. Answer-bearing (AB) = relevant passages containing an "
          "exact answer (lower-cased substring, as `evaluate.answer_bearing_docs`).", "",
          "| Label | Relevant passages / q (mean) | median | Questions with ≥ 1 | AB passages / q | Questions with ≥ 1 AB |",
          "|---|---|---|---|---|---|"]
    for lab in LABELS:
        n = [len(labels[q][lab]) for q in qids]
        nab = [len(labels[q][f"{lab}_ab"]) for q in qids]
        L.append(f"| {lab} | {np.mean(n):.1f} | {np.median(n):.0f} | {sum(x > 0 for x in n)} | {np.mean(nab):.1f} | "
                 f"{sum(x > 0 for x in nab)} |")
    L += ["", f"Containment note: {short['snippets_lt40']} dev gold snippets are shorter than 40 characters "
          f"(e.g. 'Saxagliptin.'); {short['containment_from_lt40_only']} containment labels come only from such "
          "short snippets.", ""]

    for ab in (False, True):
        L += [f"## Seed retrieval: {'answer-bearing relevant passages' if ab else 'all relevant passages'}", "",
              ("Over the questions with ≥ 1 answer-bearing relevant passage under that label. " if ab else
               "Over all 200 questions. ") + "Hit@10 / MRR@10 / Recall@10 (Recall = relevant in top-10 / all relevant). "
              "Union row: whole dense ∪ BM25 top-10 set (up to 20 passages), MRR in candidate order.", "",
              "| Seeding | " + " | ".join(f"{l} Hit@10 | {l} MRR | {l} R@10" for l in LABELS) + " | n (strict/cont/same) |",
              "|---|" + "---|" * (3 * len(LABELS) + 1)]
        for r in R:
            cells, ns = [], []
            for lab in LABELS:
                m, n = agg(r, lab, ab)
                cells += [f"{m['hit@10']:.3f}", f"{m['mrr']:.3f}", f"{m['recall@10']:.3f}"]
                ns.append(str(n))
            L.append(f"| {NAMES[r]} | " + " | ".join(cells) + f" | {'/'.join(ns)} |")
        L += ["", "| Seeding | " + " | ".join(f"{l} Hit@20 | {l} Hit@50" for l in LABELS) + " |",
              "|---|" + "---|" * (2 * len(LABELS))]
        for r in ("dense", "bm25"):
            cells = []
            for lab in LABELS:
                m, _ = agg(r, lab, ab)
                cells += [f"{m['hit@20']:.3f}", f"{m['hit@50']:.3f}"]
            L.append(f"| {NAMES[r]} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## Open vs closed pool (Setting B)", "",
          "Closed = earlier Setting B dev reports: answer-bearing docs, 145 questions, doc-level (docs ranked by "
          "first appearance in the top-10 seed chunks). Open = answer-bearing passages under each label, "
          "passage-level. Union Hit is over the whole union in both.", "",
          "| Seeding | Closed B Hit@10 | Closed B MRR | " + " | ".join(f"Open {l} AB Hit@10 | Open {l} AB MRR" for l in LABELS) + " |",
          "|---|---|---|" + "---|" * (2 * len(LABELS))]
    for r in R:
        cells = []
        for lab in LABELS:
            m, _ = agg(r, lab, True)
            cells += [f"{m['hit@10']:.3f}", f"{m['mrr']:.3f}"]
        L.append(f"| {NAMES[r]} | {CLOSED_B[r]['hit']:.3f} | {CLOSED_B[r]['mrr']:.3f} | " + " | ".join(cells) + " |")

    L += ["", "## Complementarity (top-10)", "",
          "Rescue = dense top-10 has no relevant passage, BM25 top-10 has one; reverse = the opposite.", "",
          "| Label | Relevance | Questions | BM25 rescues | Dense-only (reverse) | Neither | Headroom of union over dense (points) |",
          "|---|---|---|---|---|---|---|"]
    rescues_ex = []
    for lab in LABELS:
        for ab in (False, True):
            key = f"{lab}_ab" if ab else lab
            qs = [q for q in qids if labels[q][key]]
            rel = {q: set(labels[q][key]) for q in qs}
            dh = {q: any(i in rel[q] for i in runs[q]["dense"][:10]) for q in qs}
            bh = {q: any(i in rel[q] for i in runs[q]["bm25"][:10]) for q in qs}
            resc = [q for q in qs if bh[q] and not dh[q]]
            L.append(f"| {lab} | {'AB' if ab else 'all'} | {len(qs)} | {len(resc)} | "
                     f"{sum(dh[q] and not bh[q] for q in qs)} | {sum(not dh[q] and not bh[q] for q in qs)} | "
                     f"{100 * len(resc) / len(qs):+.1f} |")
            if lab == "strict" and not ab:
                rescues_ex = [(q, next(i for i in runs[q]["bm25"][:10] if i in rel[q])) for q in resc]
    L += ["", "### 10 example BM25 rescues (strict label, all relevant)", ""]
    for q, i in rescues_ex[:10]:
        rank = runs[q]["bm25"].index(i) + 1
        drank = runs[q]["dense"].index(i) + 1 if i in runs[q]["dense"] else f">{DEPTH}"
        L += [f"- **{gold[q]['body']}** (qid {q}; exact answer: {gold[q]['exact_answer']})",
              f"  BM25 rank {rank}, dense rank {drank}, `{ids[i]}`: {texts[i][:300]}{'…' if len(texts[i]) > 300 else ''}", ""]
    open(report, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
