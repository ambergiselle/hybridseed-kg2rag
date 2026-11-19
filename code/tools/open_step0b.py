"""Open retrieval, Step 0b: deep rerank of dense / BM25 / hybrid candidates (dev, seed level only).
Run from code/ (after tools/open_step0.py has built the caches):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/open_step0b.py

Same corpus, indexes and labels as step0_report.md (corpus.jsonl, corpus_emb.npy, bm25.pkl,
labels_dev.json in output/bioasq/open/). No LLM, no KG.

Final top-10 seeds for
  (a) dense top-10 (baseline)
  (b) dense top-50 reranked, top-10
  (c) BM25 top-50 reranked, top-10
  (d) dense top-50 U BM25 top-50 reranked, top-10
  (e) as (d) at depth 20 and 100
Reranker: bge-reranker-large, compute_score(normalize=True) (sigmoid), batch size 8, top-10 by
(-score, tie_break_key(qid, passage_id)) -- the fuse_rerank rule. Each (question, passage) pair
is scored once on the depth-100 union (a superset of every candidate set) and the score is reused
by all configurations, so the configurations differ only in their candidate sets.
Dense / BM25 rankings are recomputed to depth 100 with the open_step0 code; their top-50 is
checked against retrieval_dev.json.

Metrics over the questions with >= 1 answer-bearing relevant passage: containment label
(primary) and strict (secondary). Hit@10, MRR@10, Recall@10; union@k upper bound (any relevant in
the whole candidate set); rescues / losses vs (a); (d) vs (b) per question; answer-string Hit@10
(any top-10 passage contains an exact answer, lower-cased; ignores labels).
Writes step0b_report.md and step0b_rerank_scores.json (refuses to overwrite the report).
"""
import argparse
import json
import os
import pickle
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
from open_step0 import get_embed, load_corpus, metrics, ranked_top  # noqa: E402
from retrievers import tie_break_key, tokenize  # noqa: E402

D = "../data/bioasq"
DEPTHS = (20, 50, 100)
CONFIGS = [("a", "dense top-10 (baseline)"), ("b", "dense@50 + rerank"), ("c", "BM25@50 + rerank"),
           ("d20", "dense@20 ∪ BM25@20 + rerank"), ("d", "dense@50 ∪ BM25@50 + rerank"),
           ("d100", "dense@100 ∪ BM25@100 + rerank")]
LABELS = (("containment_ab", "containment, answer-bearing (primary)"), ("strict_ab", "strict, answer-bearing"))


def rerank_top(cands, score, ids, qid, k=10):
    return sorted(cands, key=lambda i: (-score[i], tie_break_key(qid, ids[i])))[:k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/open")
    p.add_argument("--reranker", default="../model/bge-reranker-large")
    p.add_argument("--rerank_batch_size", type=int, default=8)
    a = p.parse_args()
    O = a.out_dir
    report, sc_path = f"{O}/step0b_report.md", f"{O}/step0b_rerank_scores.json"
    if os.path.exists(report):
        sys.exit(f"refusing to overwrite {report}")

    from FlagEmbedding import FlagReranker
    corpus, _ = load_corpus(f"{O}/corpus.jsonl")
    ids, texts = [c["id"] for c in corpus], [c["text"] for c in corpus]
    P = np.load(f"{O}/corpus_emb.npy")
    bm25 = pickle.load(open(f"{O}/bm25.pkl", "rb"))
    labels = json.load(open(f"{O}/labels_dev.json"))["labels"]
    cached = json.load(open(f"{O}/retrieval_dev.json"))
    assert cached["ids"] == ids
    dev = json.load(open(f"{D}/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    embed = get_embed()

    dense, bm = {}, {}
    mism = 0
    for q in dev:
        qid = str(q["id"])
        qv = np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        dense[qid] = ranked_top(P @ qv, ids, qid, 100)
        bm[qid] = ranked_top(bm25.get_scores(tokenize(q["body"])), ids, qid, 100)
        mism += dense[qid][:50] != cached["runs"][qid]["dense"] or bm[qid][:50] != cached["runs"][qid]["bm25"]
    print(f"top-50 dense/BM25 vs step0 cache: {200 - mism}/200 questions identical")

    if os.path.exists(sc_path):
        scores = {q: {int(k): v for k, v in d.items()} for q, d in json.load(open(sc_path)).items()}
    else:
        reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=a.rerank_batch_size)
        scores = {}
        for n, q in enumerate(dev):
            qid = str(q["id"])
            cand = sorted(set(dense[qid]) | set(bm[qid]))
            s = reranker.compute_score([(q["body"], texts[i]) for i in cand], normalize=True)
            scores[qid] = dict(zip(cand, s if isinstance(s, list) else [s]))
            if (n + 1) % 20 == 0:
                print(f"reranked {n + 1}/200", flush=True)
        json.dump({q: {str(k): v for k, v in d.items()} for q, d in scores.items()}, open(sc_path, "w"))

    cands = {}
    for qid in qids:
        u = {k: sorted(set(dense[qid][:k]) | set(bm[qid][:k])) for k in DEPTHS}
        cands[qid] = {"union20": u[20], "union50": u[50], "union100": u[100]}
    top = {}
    for qid in qids:
        s = scores[qid]
        top[qid] = {"a": dense[qid][:10],
                    "b": rerank_top(dense[qid][:50], s, ids, qid),
                    "c": rerank_top(bm[qid][:50], s, ids, qid),
                    "d20": rerank_top(cands[qid]["union20"], s, ids, qid),
                    "d": rerank_top(cands[qid]["union50"], s, ids, qid),
                    "d100": rerank_top(cands[qid]["union100"], s, ids, qid)}

    answers = {q: [x.lower() for g in gold[q]["exact_answer"] for x in (g if isinstance(g, list) else [g])] for q in qids}
    ans_hit = lambda q, lst: int(any(any(x in texts[i].lower() for x in answers[q]) for i in lst[:10]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# Open retrieval, Step 0b: deep rerank (dev, seed level only)", "",
         f"Code commit `{commit}`. Corpus, indexes and labels as `step0_report.md` (46,242 passages). Reranker "
         f"`{a.reranker}`, batch size {a.rerank_batch_size}, sigmoid scores, top-10 by (-score, MD5(qid + "
         "passage_id)); config fixed, no tuning. Each (question, passage) pair is scored once and reused across "
         "configurations.", "",
         f"- Dense / BM25 top-50 recomputed vs step0 cache: {200 - mism}/200 questions identical.",
         f"- Mean candidate-set size: " + ", ".join(
             f"union@{k} {np.mean([len(cands[q][f'union{k}']) for q in qids]):.1f}" for k in DEPTHS) + ".", "",
         "Metrics over the questions with ≥ 1 answer-bearing relevant passage under the label. "
         "+/- = questions whose Hit@10 goes 0→1 / 1→0 vs (a). Answer-string Hit@10 = some top-10 passage "
         "contains an exact answer (lower-cased), regardless of labels.", ""]
    for key, title in LABELS:
        qs = [q for q in qids if labels[q][key]]
        rel = {q: set(labels[q][key]) for q in qs}
        hit = {c: {q: metrics(top[q][c], rel[q])["hit@10"] for q in qs} for c, _ in CONFIGS}
        L += [f"## {title}: {len(qs)} questions", "",
              "| Seeding | Hit@10 | MRR@10 | Recall@10 | +/- vs (a) | Answer-string Hit@10 |",
              "|---|---|---|---|---|---|"]
        for c, name in CONFIGS:
            ms = [metrics(top[q][c], rel[q]) for q in qs]
            g = sum(hit[c][q] > hit["a"][q] for q in qs)
            l_ = sum(hit[c][q] < hit["a"][q] for q in qs)
            L.append(f"| ({c}) {name} | {np.mean([m['hit@10'] for m in ms]):.3f} | {np.mean([m['mrr'] for m in ms]):.3f} | "
                     f"{np.mean([m['recall@10'] for m in ms]):.3f} | +{g}/-{l_} | "
                     f"{np.mean([ans_hit(q, top[q][c]) for q in qs]):.3f} |")
        L += ["", "| Upper bound (whole candidate set) | Hit | Answer-string Hit |", "|---|---|---|"]
        for nm, f in [("dense@50", lambda q: dense[q][:50]), ("BM25@50", lambda q: bm[q][:50])] + \
                     [(f"union@{k}", (lambda k: lambda q: cands[q][f"union{k}"])(k)) for k in DEPTHS]:
            L.append(f"| {nm} | {np.mean([int(bool(set(f(q)) & rel[q])) for q in qs]):.3f} | "
                     f"{np.mean([int(any(any(x in texts[i].lower() for x in answers[q]) for i in f(q))) for q in qs]):.3f} |")
        rr = lambda c, q: metrics(top[q][c], rel[q])["mrr"]
        L += ["", "(d) vs (b), i.e. does BM25 add anything beyond deep dense + rerank:", "",
              f"- Hit@10: (d) right, (b) wrong: {sum(hit['d'][q] > hit['b'][q] for q in qs)}; "
              f"(b) right, (d) wrong: {sum(hit['d'][q] < hit['b'][q] for q in qs)}.",
              f"- Reciprocal rank: (d) higher: {sum(rr('d', q) > rr('b', q) for q in qs)}; (b) higher: "
              f"{sum(rr('d', q) < rr('b', q) for q in qs)}; equal: {sum(rr('d', q) == rr('b', q) for q in qs)}.",
              f"- Identical top-10 sets: {sum(set(top[q]['d']) == set(top[q]['b']) for q in qs)}/{len(qs)}; mean "
              f"BM25-only passages (not in dense@50) in (d)'s top-10: "
              f"{np.mean([sum(i not in set(dense[q][:50]) for i in top[q]['d']) for q in qs]):.2f}.", ""]
    open(report, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
