"""Open retrieval, Step 0c: MedCPT cross-encoder vs bge-reranker-large on the same candidates
(dev, seed level only, no LLM, no KG). Run from code/ after tools/open_step0b.py:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/open_step0c.py

Same corpus, labels and candidates as step0b: dense / BM25 rankings to depth 100 are recomputed
with the open_step0 code and checked against the step0 cache (top-50); bge scores are read from
step0b_rerank_scores.json (scored once on union@100, a superset of every candidate set here).

MedCPT (ncbi/MedCPT-Cross-Encoder), as on its model card: AutoTokenizer +
AutoModelForSequenceClassification, pairs [query, article], tokenizer(truncation=True,
padding=True, return_tensors="pt", max_length=512), score = logits.squeeze(dim=1) (raw logit,
higher = more relevant; no sigmoid). The card's article is "title. abstract"; our passages have
no separate title (rag-mini abstracts, BioASQ snippet sentences), so the article is the passage
text as is. Batch size 8, eval mode, no_grad. Each (question, passage) pair is scored once on
union@100 and reused. Top-10 by (-score, tie_break_key(qid, passage_id)) as for bge.

Rows: dense top-10; {dense, union} @ {20, 50, 100} x {bge, MedCPT}. Metrics as step0b over the
answer-bearing questions (containment primary, strict secondary), plus union - dense-only at each
depth. Writes step0c_report.md and step0c_medcpt_scores.json (refuses to overwrite the report).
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
from open_step0b import rerank_top  # noqa: E402
from retrievers import tokenize  # noqa: E402

D = "../data/bioasq"
MEDCPT = "ncbi/MedCPT-Cross-Encoder"
DEPTHS = (20, 50, 100)
LABELS = (("containment_ab", "containment, answer-bearing (primary)"), ("strict_ab", "strict, answer-bearing"))


def medcpt_scores(model, tok, question, passages, bs, device):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(passages), bs):
            pairs = [[question, p] for p in passages[i:i + bs]]
            enc = tok(pairs, truncation=True, padding=True, return_tensors="pt", max_length=512).to(device)
            out.extend(model(**enc).logits.squeeze(dim=1).float().cpu().tolist())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/open")
    p.add_argument("--batch_size", type=int, default=8)
    a = p.parse_args()
    O = a.out_dir
    report, sc_path = f"{O}/step0c_report.md", f"{O}/step0c_medcpt_scores.json"
    if os.path.exists(report):
        sys.exit(f"refusing to overwrite {report}")

    corpus, _ = load_corpus(f"{O}/corpus.jsonl")
    ids, texts = [c["id"] for c in corpus], [c["text"] for c in corpus]
    P = np.load(f"{O}/corpus_emb.npy")
    bm25 = pickle.load(open(f"{O}/bm25.pkl", "rb"))
    labels = json.load(open(f"{O}/labels_dev.json"))["labels"]
    cached = json.load(open(f"{O}/retrieval_dev.json"))
    assert cached["ids"] == ids
    bge = {q: {int(k): v for k, v in d.items()} for q, d in json.load(open(f"{O}/step0b_rerank_scores.json")).items()}
    dev = json.load(open(f"{D}/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)

    embed = get_embed()
    dense, bm, mism = {}, {}, 0
    for q in dev:
        qid = str(q["id"])
        qv = np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        dense[qid] = ranked_top(P @ qv, ids, qid, 100)
        bm[qid] = ranked_top(bm25.get_scores(tokenize(q["body"])), ids, qid, 100)
        mism += dense[qid][:50] != cached["runs"][qid]["dense"] or bm[qid][:50] != cached["runs"][qid]["bm25"]
    del embed
    print(f"top-50 dense/BM25 vs step0 cache: {200 - mism}/200 identical")
    cand = {q: {("dense", k): dense[q][:k] for k in DEPTHS} for q in qids}
    for q in qids:
        for k in DEPTHS:
            cand[q][("union", k)] = sorted(set(dense[q][:k]) | set(bm[q][:k]))
    missing_bge = sum(i not in bge[q] for q in qids for i in cand[q][("union", 100)])
    print("union@100 pairs without a cached bge score:", missing_bge)
    assert missing_bge == 0

    if os.path.exists(sc_path):
        med = {q: {int(k): v for k, v in d.items()} for q, d in json.load(open(sc_path)).items()}
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev_ = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(MEDCPT)
        model = AutoModelForSequenceClassification.from_pretrained(MEDCPT).to(dev_).eval()
        med = {}
        for n, q in enumerate(dev):
            qid = str(q["id"])
            c = cand[qid][("union", 100)]
            med[qid] = dict(zip(c, medcpt_scores(model, tok, q["body"], [texts[i] for i in c], a.batch_size, dev_)))
            if (n + 1) % 20 == 0:
                print(f"MedCPT scored {n + 1}/200", flush=True)
        json.dump({q: {str(k): v for k, v in d.items()} for q, d in med.items()}, open(sc_path, "w"))

    RS = {"bge": bge, "MedCPT": med}
    configs = [("dense top-10 (baseline)", lambda q: dense[q][:10])]
    for rname in ("bge", "MedCPT"):
        for src in ("dense", "union"):
            for k in DEPTHS:
                nm = f"{src}@{k} + {rname}"
                configs.append((nm, (lambda s, k, r: lambda q: rerank_top(cand[q][(s, k)], RS[r][q], ids, q))(src, k, rname)))
    top = {nm: {q: f(q) for q in qids} for nm, f in configs}

    answers = {q: [x.lower() for g in gold[q]["exact_answer"] for x in (g if isinstance(g, list) else [g])] for q in qids}
    ans_hit = lambda q, lst: int(any(any(x in texts[i].lower() for x in answers[q]) for i in lst[:10]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# Open retrieval, Step 0c: MedCPT cross-encoder vs bge-reranker-large (dev, seed level only)", "",
         f"Code commit `{commit}`. Corpus, labels and candidates as `step0b_report.md`. bge scores: cached from step0b "
         "(sigmoid). MedCPT: `ncbi/MedCPT-Cross-Encoder` per its model card: pairs [question, passage], "
         "truncation, padding, max_length 512, raw logit (no sigmoid; ranking is the same either way). Passages "
         f"have no separate title, so the article is the passage text. Batch size {a.batch_size}. Top-10 by "
         "(-score, MD5(qid + passage_id)); no tuning.", "",
         f"- Dense / BM25 top-50 recomputed vs step0 cache: {200 - mism}/200 identical; union@100 pairs without a "
         f"cached bge score: {missing_bge}.",
         "- dense@100 rows are added so the union - dense-only difference exists at every depth.", "",
         "Metrics over the questions with ≥ 1 answer-bearing relevant passage under the label. +/- = Hit@10 0→1 / "
         "1→0 vs dense top-10. Answer-string Hit@10 = some top-10 passage contains an exact answer (lower-cased).", ""]
    for key, title in LABELS:
        qs = [q for q in qids if labels[q][key]]
        rel = {q: set(labels[q][key]) for q in qs}
        M = {nm: {q: metrics(top[nm][q], rel[q]) for q in qs} for nm, _ in configs}
        base = M["dense top-10 (baseline)"]
        L += [f"## {title}: {len(qs)} questions", "",
              "| Seeding | Hit@10 | MRR@10 | Recall@10 | +/- vs dense | Answer-string Hit@10 |", "|---|---|---|---|---|---|"]
        for nm, _ in configs:
            m = M[nm]
            L.append(f"| {nm} | {np.mean([m[q]['hit@10'] for q in qs]):.3f} | {np.mean([m[q]['mrr'] for q in qs]):.3f} | "
                     f"{np.mean([m[q]['recall@10'] for q in qs]):.3f} | +{sum(m[q]['hit@10'] > base[q]['hit@10'] for q in qs)}"
                     f"/-{sum(m[q]['hit@10'] < base[q]['hit@10'] for q in qs)} | "
                     f"{np.mean([ans_hit(q, top[nm][q]) for q in qs]):.3f} |")
        L += ["", "Union − dense-only at the same depth and reranker (BM25's contribution):", "",
              "| Reranker | Depth | Δ Hit@10 (points) | Δ MRR@10 | Δ answer-string Hit@10 | Hit@10: union only / dense-only only |",
              "|---|---|---|---|---|---|"]
        for rname in ("bge", "MedCPT"):
            for k in DEPTHS:
                u, d = M[f"union@{k} + {rname}"], M[f"dense@{k} + {rname}"]
                dh = np.mean([u[q]["hit@10"] - d[q]["hit@10"] for q in qs]) * 100
                dm = np.mean([u[q]["mrr"] - d[q]["mrr"] for q in qs])
                da = np.mean([ans_hit(q, top[f"union@{k} + {rname}"][q]) - ans_hit(q, top[f"dense@{k} + {rname}"][q]) for q in qs]) * 100
                L.append(f"| {rname} | {k} | {dh:+.1f} | {dm:+.3f} | {da:+.1f} | "
                         f"{sum(u[q]['hit@10'] > d[q]['hit@10'] for q in qs)} / {sum(u[q]['hit@10'] < d[q]['hit@10'] for q in qs)} |")
        L += ["", "Upper bound (any relevant passage in the whole candidate set): " + ", ".join(
            f"{s}@{k} {np.mean([int(bool(set(cand[q][(s, k)]) & rel[q])) for q in qs]):.3f}"
            for s in ("dense", "union") for k in DEPTHS) + ".", ""]
    open(report, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
