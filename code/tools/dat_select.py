"""DAT-select on Setting B dev: per-question hard switch between dense and BM25 seeding.

Based on DAT (Hsu & Tzeng, 2025, arXiv:2503.23013): an LLM judge scores the top-1 dense
and the top-1 BM25 passage on DAT's 0-5 rubric. Rule (fixed in advance, no tuning; DAT's
alpha = 0 case): use BM25 iff BM25 scores 5 and dense scores < 5; otherwise dense.
No new Stage 3 runs: each question's answer is taken from the EXISTING Setting B dev run of
the chosen retriever (KG2RAG entity+siblings and plain RAG).

Run from code/ (vLLM with Llama-3.1-8B-Instruct on localhost:8000):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/dat_select.py

Steps
  1. Re-derive the dense and BM25 top-10 seed chunks of every dev question in Setting B with
     build_retriever (checked against the saved seed_docs of dev_plain_{dense,bm25}_hardB.json).
  2. Judge (temperature 0, max_tokens 8): one prompt per question with the question, passage A
     (dense top-1) and passage B (BM25 top-1), fixed order; reply = two integers "A B". Cached
     to <out_dir>/judge_scores_dev.json (reused if present, never overwritten). Unparseable
     replies fall back to dense and are counted. If both top-1 chunks are the same chunk the
     rule cannot pick BM25 (scores are still requested).
  3. DAT-select answer files <out_dir>/dev_hardB_datselect_{kg,plain}.json (answer / sp /
     seed_docs copied from the chosen run; extra key "choice").
  4. SAcc / LAcc vs dense, McNemar exact + Holm over the 4 tests; switches, captured BM25
     rescues (BM25 right, dense wrong), lost dense-correct questions.
  5. Retrieval check of the BM25 rescues: answer-bearing chunk (gold snippet containing an
     exact answer) in BM25's seeds / final context (sp) that dense's lacks.
Writes <out_dir>/report.md. Refuses to overwrite the answer files and the report.
"""
import argparse
import json
import logging
import os
import re
import subprocess
import sys

sys.path.insert(0, os.getcwd())
logging.disable(logging.WARNING)
from scipy.stats import binomtest  # noqa: E402

import evaluate as E  # noqa: E402
from pools import doc_key_from_url, snippet_key  # noqa: E402

D, T = "../data/bioasq", "../output/bioasq/thesis2"
RUNS = {"kg": {"dense": f"{T}/dev_kg_dense_hardB_entsib.json", "bm25": f"{T}/dev_kg_bm25_hardB_entsib.json"},
        "plain": {"dense": f"{T}/dev_plain_dense_hardB.json", "bm25": f"{T}/dev_plain_bm25_hardB.json"}}
MODE_NAME = {"kg": "KG2RAG, KG-64, entity+siblings", "plain": "Plain RAG"}

JUDGE_PROMPT = """You are evaluating how well two retrieved passages answer a biomedical question.

Score each passage on this 0-5 scale:
5 = the passage directly answers the question
3-4 = the passage is conceptually close to the answer but does not state it directly
1-2 = the passage is only loosely related or could be misleading
0 = the passage is off-track

Question: {question}

Passage A: {a}

Passage B: {b}

Output exactly two integers separated by a space: the score of Passage A, then the score of Passage B. No other text."""


def judge_messages(question, a, b, max_chars=2000):
    return [{"role": "user", "content": JUDGE_PROMPT.format(question=question, a=a[:max_chars], b=b[:max_chars])}]


def parse_scores(raw):
    """First two integers in 0..5, or None."""
    nums = [int(x) for x in re.findall(r"\b\d\b", raw or "") if 0 <= int(x) <= 5]
    return (nums[0], nums[1]) if len(nums) >= 2 else None


def choose(dense_score, bm25_score):
    """DAT alpha = 0 rule: BM25 iff BM25 = 5 and dense < 5."""
    return "bm25" if bm25_score == 5 and dense_score < 5 else "dense"


def ab_chunks(q):
    answers = [a.lower() for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g])]
    return {f"{doc_key_from_url(s['document'])}##{snippet_key(s['text'])}"
            for s in q["snippets"] if any(a in s["text"].lower() for a in answers)}


def derive_seeds(dev):
    """Dense and BM25 top-10 seed chunks (ids, texts) per question, Setting B pools."""
    from llama_index.core import Settings, VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from kg_rag_distractor import bioasq_candidates, build_chunks, load_ragmini_corpus, ordered_unique_doc_keys
    from retrievers import build_retriever

    Settings.embed_model = HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1", device="cuda")
    lookup, all_ids = load_ragmini_corpus()
    saved = json.load(open(f"{D}/distractors_hard15.json"))
    saved_docs = {r: json.load(open(RUNS["plain"][r]))["seed_docs"] for r in ("dense", "bm25")}
    seeds, mism = {"dense": {}, "bm25": {}}, 0
    for q in dev:
        qid = str(q["id"])
        _, dc, _, _ = build_chunks(bioasq_candidates(q, lookup, all_ids, 15, saved=saved), {})
        idx = VectorStoreIndex(dc, show_progress=False)
        for r in ("dense", "bm25"):
            out = build_retriever(r, idx, dc, top_k=10, qid=q["id"]).retrieve(q["body"])
            seeds[r][qid] = [(n.node.id_, n.node.text) for n in out]
            mism += ordered_unique_doc_keys(out) != saved_docs[r][qid]
    return seeds, mism


def judge(dev, seeds, path, api_base, model):
    from openai import OpenAI
    client = OpenAI(base_url=api_base, api_key="dummy")
    out = {}
    for q in dev:
        qid = str(q["id"])
        (dcid, dtxt), (bcid, btxt) = seeds["dense"][qid][0], seeds["bm25"][qid][0]
        resp = client.chat.completions.create(model=model, messages=judge_messages(q["body"], dtxt, btxt),
                                              temperature=0.0, max_tokens=8)
        raw = resp.choices[0].message.content or ""
        sc = parse_scores(raw)
        out[qid] = dict(dense_chunk=dcid, bm25_chunk=bcid, same_chunk=dcid == bcid, raw=raw,
                        dense=sc[0] if sc else None, bm25=sc[1] if sc else None)
    meta = dict(model=model, temperature=0.0, max_tokens=8, order="A = dense top-1, B = BM25 top-1",
                prompt=JUDGE_PROMPT, setting="B (distractors_hard15.json)")
    json.dump({"meta": meta, "scores": out}, open(path, "w"), indent=1)
    return out


def mcnemar(a, b, qids):
    both = sum(a[q] and b[q] for q in qids)
    ao = sum(a[q] and not b[q] for q in qids)
    bo = sum(b[q] and not a[q] for q in qids)
    p = binomtest(min(ao, bo), ao + bo, 0.5).pvalue if ao + bo else 1.0
    return both, ao, bo, len(qids) - both - ao - bo, p


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(rows) - rank) * rows[i]["p"]))
        rows[i]["holm"] = run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/datselect")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cache, report = f"{a.out_dir}/judge_scores_dev.json", f"{a.out_dir}/report.md"
    ans_out = {m: f"{a.out_dir}/dev_hardB_datselect_{m}.json" for m in RUNS}
    for f in [report, *ans_out.values()]:
        if os.path.exists(f):
            sys.exit(f"refusing to overwrite {f}")

    dev = json.load(open(f"{D}/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    seeds, mism = derive_seeds(dev)
    print(f"re-derived seed docs vs saved: {400 - mism}/400 identical")
    if os.path.exists(cache):
        scores = json.load(open(cache))["scores"]
        print(f"judge scores loaded from {cache}")
    else:
        scores = judge(dev, seeds, cache, a.llm_api_base, a.llm_model)
    n_fail = sum(scores[q]["dense"] is None for q in qids)
    choice = {q: ("dense" if scores[q]["dense"] is None else choose(scores[q]["dense"], scores[q]["bm25"]))
              for q in qids}

    # per-question correctness of the existing runs and of DAT-select
    pred, corr = {}, {}
    for m, runs in RUNS.items():
        for r, path in runs.items():
            pred[(m, r)] = json.load(open(path))
            corr[(m, r)] = {q: E.factoid_scores(E.parse_response(pred[(m, r)]["answer"][q])[0], gold[q]["exact_answer"])[:2]
                            for q in qids}
        sel = {"answer": {}, "sp": {}, "seed_docs": {}, "choice": choice}
        for q in qids:
            src = pred[(m, choice[q])]
            for k in ("answer", "sp", "seed_docs"):
                sel[k][q] = src[k][q]
        json.dump(sel, open(ans_out[m], "w"))
        corr[(m, "dat")] = {q: corr[(m, choice[q])][q] for q in qids}

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sw = [q for q in qids if choice[q] == "bm25"]
    hist = lambda r: " ".join(f"{s}:{sum(scores[q][r] == s for q in qids)}" for s in range(6))
    L = ["# DAT-select (dense vs BM25 hard switch), Setting B dev", "",
         f"Code commit `{commit}`. Judge: Llama-3.1-8B-Instruct, temperature 0, DAT 0-5 rubric on the top-1 dense "
         "chunk (passage A) and top-1 BM25 chunk (passage B), one prompt per question. Rule fixed in advance "
         "(DAT alpha = 0): BM25 iff BM25 = 5 and dense < 5, else dense. Answers are taken from the existing "
         "Setting B dev runs (`dev_kg_{r}_hardB_entsib.json`, `dev_plain_{r}_hardB.json`); no new Stage 3 runs.", "",
         f"- Re-derived dense / BM25 seed docs vs saved: {400 - mism}/400 identical.",
         f"- Judge replies unparseable (fell back to dense): {n_fail}/200. Same top-1 chunk for dense and BM25: "
         f"{sum(scores[q]['same_chunk'] for q in qids)}/200.",
         f"- Score histogram, dense top-1: {hist('dense')}; BM25 top-1: {hist('bm25')}.",
         f"- **Switched to BM25: {len(sw)}/200.**", "",
         "## Accuracy", "",
         "| Mode | Seeding | SAcc | LAcc |", "|---|---|---|---|"]
    mean = lambda d, i: sum(v[i] for v in d.values()) / len(d)
    for m in RUNS:
        for r, lab in (("dense", "dense (baseline)"), ("bm25", "BM25"), ("dat", "DAT-select")):
            L.append(f"| {MODE_NAME[m]} | {lab} | {mean(corr[(m, r)], 0):.3f} | {mean(corr[(m, r)], 1):.3f} |")
    tests = []
    for m in RUNS:
        for i, lab in ((0, "SAcc"), (1, "LAcc")):
            a_ = {q: corr[(m, 'dat')][q][i] for q in qids}
            b_ = {q: corr[(m, 'dense')][q][i] for q in qids}
            both, ao, bo, bw, pv = mcnemar(a_, b_, qids)
            tests.append(dict(ctx=MODE_NAME[m], lab=lab, both=both, ao=ao, bo=bo, bw=bw, p=pv,
                              d=(sum(a_.values()) - sum(b_.values())) / len(qids)))
    holm(tests)
    L += ["", f"McNemar exact tests, A = DAT-select, B = dense. Holm over these {len(tests)} tests.", "",
          "| Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in tests:
        L.append(f"| {x['ctx']} | {x['lab']} | {x['both']} | {x['ao']} | {x['bo']} | {x['bw']} | "
                 f"{x['d'] * 100:+.1f} | {x['p']:.3f}{' *' if x['p'] < 0.05 else ''} | {x['holm']:.3f} |")

    L += ["", "## Switches vs the oracle", "",
          "BM25 rescue = BM25 right, dense wrong (the oracle's \"dense or BM25\" gain). Lost = switched, dense "
          "right, BM25 wrong.", "",
          "| Mode | Metric | BM25 rescues | Captured (switched) | Lost dense-correct | Switched, both right | Switched, both wrong |",
          "|---|---|---|---|---|---|---|"]
    rescues = {}
    for m in RUNS:
        for i, lab in ((0, "SAcc"), (1, "LAcc")):
            dn, bm = corr[(m, "dense")], corr[(m, "bm25")]
            rs = [q for q in qids if bm[q][i] and not dn[q][i]]
            rescues[(m, lab)] = rs
            L.append(f"| {MODE_NAME[m]} | {lab} | {len(rs)} | {sum(choice[q] == 'bm25' for q in rs)} | "
                     f"{sum(dn[q][i] and not bm[q][i] for q in sw)} | {sum(dn[q][i] and bm[q][i] for q in sw)} | "
                     f"{sum(not dn[q][i] and not bm[q][i] for q in sw)} |")

    # 5. retrieval check of the rescues
    abc = {q: ab_chunks(gold[q]) for q in qids}
    seed_ids = {r: {q: {c for c, _ in seeds[r][q]} for q in qids} for r in ("dense", "bm25")}
    ctx_ids = {(m, r): {q: {"##".join(x) for x in pred[(m, r)]["sp"][q]} for q in qids}
               for m in RUNS for r in ("dense", "bm25")}

    def check(qs, m):
        n = len(qs)
        sd_new = sum(bool((seed_ids["bm25"][q] & abc[q]) - seed_ids["dense"][q]) for q in qs)
        sd_none = sum(bool(seed_ids["bm25"][q] & abc[q]) and not seed_ids["dense"][q] & abc[q] for q in qs)
        cx_new = sum(bool((ctx_ids[(m, "bm25")][q] & abc[q]) - ctx_ids[(m, "dense")][q]) for q in qs)
        cx_none = sum(bool(ctx_ids[(m, "bm25")][q] & abc[q]) and not ctx_ids[(m, "dense")][q] & abc[q] for q in qs)
        no_ab = sum(not abc[q] for q in qs)
        return n, sd_new, sd_none, cx_new, cx_none, no_ab

    L += ["", "## Are the BM25 rescues explained by retrieval?", "",
          "Answer-bearing chunk = gold snippet containing an exact-answer string. \"BM25 has AB chunk dense lacks\" = "
          "BM25's set contains an answer-bearing chunk not in dense's set; \"dense has none\" = BM25's set has one and "
          "dense's has none. Seeds = top-10 seed chunks; context = the final LLM context (`sp`) of that mode's run. "
          "The \"all 200\" rows are the same counts over every question, for contrast.", "",
          "| Mode | Questions | n | No AB chunk exists | Seeds: BM25 has AB chunk dense lacks | Seeds: dense has none | "
          "Context: BM25 has AB chunk dense lacks | Context: dense has none |", "|---|---|---|---|---|---|---|---|"]
    for m in RUNS:
        for lab in ("SAcc", "LAcc"):
            n, a1, a2, b1, b2, z = check(rescues[(m, lab)], m)
            L.append(f"| {MODE_NAME[m]} | BM25 rescues ({lab}) | {n} | {z} | {a1} | {a2} | {b1} | {b2} |")
        n, a1, a2, b1, b2, z = check(qids, m)
        L.append(f"| {MODE_NAME[m]} | all 200 | {n} | {z} | {a1} | {a2} | {b1} | {b2} |")

    L += ["", "### Per-question detail of the BM25 rescues", "",
          "| qid | Mode | Metric | Judge dense / BM25 | Switched | AB seeds dense / BM25 | AB context dense / BM25 | Question |",
          "|---|---|---|---|---|---|---|---|"]
    for m in RUNS:
        for lab in ("SAcc", "LAcc"):
            for q in rescues[(m, lab)]:
                L.append(f"| {q} | {m} | {lab} | {scores[q]['dense']} / {scores[q]['bm25']} | {choice[q] == 'bm25'} | "
                         f"{len(seed_ids['dense'][q] & abc[q])} / {len(seed_ids['bm25'][q] & abc[q])} | "
                         f"{len(ctx_ids[(m, 'dense')][q] & abc[q])} / {len(ctx_ids[(m, 'bm25')][q] & abc[q])} | "
                         f"{gold[q]['body'][:70]} |")
    open(report, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
