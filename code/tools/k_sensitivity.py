"""Seed-level k-sensitivity on dev (no LLM, no GPU). Run from code/:
    python tools/k_sensitivity.py --out_dir ../output/bioasq/ksens

Pre-declared bar (fixed before any result was computed):
    "A method earns an answer-level run at a given k only if, on Setting B, it beats dense
    on answer-bearing Hit@k by >= 3 points with gains > losses."

For Setting B (hard distractors, primary) and Setting A (random distractors), per dev question:
  - re-derives the dense / BM25 / RRF (k=60) seed rankings with build_retriever, exactly as the
    pipeline does (pool de-duplicated by chunk id, min-rank ties, MD5(qid + chunk_id)
    tie-break; RRF fuses the FULL dense and BM25 rankings and then cuts, so every top-k is a
    prefix of the top-10). mxbai-embed-large-v1 runs on --device (cpu default, or cuda; no LLM, no vLLM).
  - checks the top-10 against the saved dev seed_docs (dev_plain_{r}[_hardB].json) and, when
    present, against the saved top-10 seed chunks of tools/kgseed_step1.py (step1_seeds.json)
  - DAT-select (Setting B only; no dev judge decisions exist for Setting A): the saved
    per-question dense/BM25 choice of tools/dat_select.py; its top-k = the chosen retriever's
    top-k. The LLM judge is NOT re-run; the choice is cross-checked against the cached judge
    scores and the DAT rule.
  - oracle "dense or BM25": hit if either top-k hits (headroom).

Metrics per (setting, method, k), k in 1, 3, 5, 10. The seed set is the top-k chunks; docs are
ranked by first appearance in it (evaluate.py convention, so k=10 reproduces the existing reports).
  - Hit@k answer-bearing: >= 1 answer-bearing doc (evaluate.answer_bearing_docs) among the top-k
    docs; over the questions that have one (145 in dev).
  - Hit@k any-gold: >= 1 gold (BioASQ) doc in the top-k; over all 200 questions.
  - MRR@k: 1 / rank of the first answer-bearing doc among the top-k docs, 0 if none; over the
    answer-bearing questions.
  - mean # gold chunks in top-k (over 200) and # answer-bearing chunks (gold snippet containing an
    exact answer, as in tools/dat_select.py) in top-k (over the answer-bearing questions).
  - gains / losses vs dense at the same k on answer-bearing Hit@k (method hits & dense misses /
    dense hits & method misses); also reported for any-gold Hit@k.
Refuses to write unless every top-10 matches the saved seeds for 200/200 and the k=10 values
match the reference values. Appends to <out_dir>/k_sensitivity_dev.md, which must already
contain exactly the pre-declared bar stub; writes <out_dir>/k_sensitivity_dev_perq.json
(refuses to overwrite it).
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time

sys.path.insert(0, os.getcwd())
logging.disable(logging.WARNING)

import evaluate as E  # noqa: E402
from pools import doc_key_from_url, snippet_key  # noqa: E402

D = "../data/bioasq"
KS = (1, 3, 5, 10)
BASE = ("dense", "bm25", "rrf")
SETTINGS = {
    "B": dict(distractors="distractors_hard15.json", saved_tag="_hardB", label="Setting B (hard distractors, primary)"),
    "A": dict(distractors="distractors_15.json", saved_tag="", label="Setting A (random distractors)"),
}
STEP1_NAME = {"dense": "dense (baseline)", "bm25": "bm25", "rrf": "dense+BM25 RRF"}
# answer-bearing Hit@10 / MRR@10 from the existing reports (None = not given)
REFERENCE = {("B", "dense"): (0.931, 0.717), ("B", "rrf"): (0.869, None), ("B", "bm25"): (0.772, None),
             ("A", "dense"): (0.972, 0.772), ("A", "bm25"): (0.897, 0.670), ("A", "rrf"): (0.959, 0.770)}
BAR = ('"A method earns an answer-level run at a given k only if, on Setting B, it beats dense '
       'on answer-bearing Hit@k by >= 3 points with gains > losses."')
STUB = ("# Seed-level k-sensitivity (dev, 200 questions)\n\n"
        f"**Pre-declared bar (written before computing anything):** {BAR}\n\n")
def stage(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


NAME = {"dense": "dense", "bm25": "BM25", "rrf": "RRF (k=60)", "dat": "DAT-select", "oracle": "oracle dense|BM25"}


def ab_chunks(q):  # same definition as tools/dat_select.py
    answers = [a.lower() for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g])]
    return {f"{doc_key_from_url(s['document'])}##{snippet_key(s['text'])}"
            for s in q["snippets"] if any(a in s["text"].lower() for a in answers)}


def doc_list(chunk_ids):
    seen, out = set(), []
    for c in chunk_ids:
        d = c.split("##")[0]
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def derive(dev, saved_dir, step1, device):
    from llama_index.core import Settings, VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from kg_rag_distractor import bioasq_candidates, build_chunks, load_ragmini_corpus, ordered_unique_doc_keys
    from retrievers import build_retriever

    from tqdm import tqdm
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda but CUDA is not available")
    stage(f"loading mxbai-embed-large-v1 on {device}")
    Settings.embed_model = HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1", device=device)
    stage("loading rag-mini-bioasq corpus")
    lookup, all_ids = load_ragmini_corpus()
    chunks, check = {}, {}
    for key, cfg in SETTINGS.items():
        saved = json.load(open(f"{D}/{cfg['distractors']}"))
        saved_docs = {r: json.load(open(f"{saved_dir}/dev_plain_{r}{cfg['saved_tag']}.json"))["seed_docs"] for r in BASE}
        chunks[key] = {r: {} for r in BASE}
        check[key] = {r: dict(docs=0, chunks=0 if step1 else None) for r in BASE}
        stage(f"setting {key}: re-deriving dense / bm25 / rrf top-10 ({cfg['distractors']})")
        for q in tqdm(dev, desc=f"setting {key} pools", mininterval=10, file=sys.stdout):
            qid = str(q["id"])
            _, dc, _, _ = build_chunks(bioasq_candidates(q, lookup, all_ids, 15, saved=saved), {})
            idx = VectorStoreIndex(dc, show_progress=False)
            for r in BASE:
                seeds = build_retriever(r, idx, dc, top_k=10, qid=q["id"]).retrieve(q["body"])
                chunks[key][r][qid] = [n.node.id_ for n in seeds]
                check[key][r]["docs"] += ordered_unique_doc_keys(seeds) == saved_docs[r][qid]
                if step1:
                    check[key][r]["chunks"] += chunks[key][r][qid] == step1[key]["chunks"][STEP1_NAME[r]][qid]
        for r in BASE:
            stage(f"setting {key} / {r}: top-10 vs saved: {check[key][r]}")
    return chunks, check


def perq_metrics(q, top, k):
    ab, gold_docs, abc = E.answer_bearing_docs(q), {doc_key_from_url(s["document"]) for s in q["snippets"]}, ab_chunks(q)
    c = top[:k]
    docs = doc_list(c)
    return dict(hit_ab=E.hit_rate_at_k(docs, ab, k) if ab else None,
                hit_gold=E.hit_rate_at_k(docs, gold_docs, k),
                rr_ab=E.retrieval_mrr(docs, ab) if ab else None,
                n_gold=sum(not x.startswith("ragmini_") for x in c),
                n_ab=sum(x in abc for x in c) if ab else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/ksens")
    p.add_argument("--saved_dir", default="../output/bioasq/thesis2")
    p.add_argument("--dat_choice", default="../output/bioasq/datselect/dev_hardB_datselect_plain.json")
    p.add_argument("--dat_judge", default="../output/bioasq/datselect/judge_scores_dev.json")
    p.add_argument("--step1_seeds", default="../output/bioasq/kgseed/step1_seeds.json")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="mxbai device only")
    a = p.parse_args()
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch is imported (in derive)
    md, js = f"{a.out_dir}/k_sensitivity_dev.md", f"{a.out_dir}/k_sensitivity_dev_perq.json"
    if os.path.exists(js):
        sys.exit(f"refusing to overwrite {js}")
    if not os.path.exists(md) or open(md).read() != STUB:
        sys.exit(f"{md} must exist and contain exactly the pre-declared bar stub")
    here = os.path.dirname(os.path.abspath(__file__))
    git = lambda *c: subprocess.run(["git", *c], cwd=here, capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", os.path.abspath(__file__)).returncode != 0 or \
            git("ls-files", "--error-unmatch", os.path.abspath(__file__)).returncode != 0:
        sys.exit("commit tools/k_sensitivity.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()

    dev = json.load(open(f"{D}/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    q_ab = [q for q in qids if E.answer_bearing_docs(gold[q])]
    step1 = json.load(open(a.step1_seeds)) if os.path.exists(a.step1_seeds) else None

    # DAT-select decisions (Setting B), cross-checked against the cached judge scores + rule
    sys.path.insert(0, here)  # code/tools (an installed `tools` package shadows it as a package)
    from dat_select import choose
    dat = json.load(open(a.dat_choice))["choice"]
    judge = json.load(open(a.dat_judge))["scores"]
    re_dat = {q: "dense" if judge[q]["dense"] is None else choose(judge[q]["dense"], judge[q]["bm25"]) for q in qids}
    dat_agree = sum(dat[q] == re_dat[q] for q in qids)
    n_switch = sum(dat[q] == "bm25" for q in qids)

    stage(f"DAT-select (B): {n_switch}/200 switched to BM25, {dat_agree}/200 agree with judge + rule")
    chunks, check = derive(dev, a.saved_dir, step1, a.device)
    chunks["B"]["dat"] = {q: chunks["B"][dat[q]][q] for q in qids}

    per, agg, fails = {}, {}, []
    for key in SETTINGS:
        methods = list(chunks[key])
        per[key] = {m: {k: {q: perq_metrics(gold[q], chunks[key][m][q], k) for q in qids} for k in KS} for m in methods}
        per[key]["oracle"] = {k: {q: dict(
            hit_ab=None if per[key]["dense"][k][q]["hit_ab"] is None else
            max(per[key]["dense"][k][q]["hit_ab"], per[key]["bm25"][k][q]["hit_ab"]),
            hit_gold=max(per[key]["dense"][k][q]["hit_gold"], per[key]["bm25"][k][q]["hit_gold"])) for q in qids} for k in KS}
        agg[key] = {}
        for m in per[key]:
            agg[key][m] = {}
            for k in KS:
                P, Dn = per[key][m][k], per[key]["dense"][k]
                row = dict(hit_ab=sum(P[q]["hit_ab"] for q in q_ab) / len(q_ab),
                           hit_gold=sum(P[q]["hit_gold"] for q in qids) / len(qids),
                           gain=sum(P[q]["hit_ab"] > Dn[q]["hit_ab"] for q in q_ab),
                           loss=sum(P[q]["hit_ab"] < Dn[q]["hit_ab"] for q in q_ab),
                           gain_gold=sum(P[q]["hit_gold"] > Dn[q]["hit_gold"] for q in qids),
                           loss_gold=sum(P[q]["hit_gold"] < Dn[q]["hit_gold"] for q in qids))
                if m != "oracle":
                    row.update(mrr=sum(P[q]["rr_ab"] for q in q_ab) / len(q_ab),
                               n_gold=sum(P[q]["n_gold"] for q in qids) / len(qids),
                               n_ab=sum(P[q]["n_ab"] for q in q_ab) / len(q_ab))
                agg[key][m][k] = row
                stage(f"setting {key} / {m} / k={k}: Hit_ab {row['hit_ab']:.3f}"
                      + (f" MRR {row['mrr']:.3f}" if 'mrr' in row else '') + f" +{row['gain']} -{row['loss']}")
        for r in BASE:
            if check[key][r]["docs"] != 200 or check[key][r]["chunks"] not in (None, 200):
                fails.append(f"{key} {r} top-10 match {check[key][r]}")
        for (s, r), (h, m) in REFERENCE.items():
            if s == key:
                got = agg[key][r][10]
                if f"{got['hit_ab']:.3f}" != f"{h:.3f}" or (m is not None and f"{got['mrr']:.3f}" != f"{m:.3f}"):
                    fails.append(f"{key} {r} k=10: Hit {got['hit_ab']:.3f} MRR {got['mrr']:.3f}, expected {h} / {m}")
    if len(q_ab) != 145:
        fails.append(f"{len(q_ab)} answer-bearing questions, expected 145")
    if n_switch != 26 or dat_agree != 200:
        fails.append(f"DAT: {n_switch} switched (expected 26), {dat_agree}/200 agree with judge+rule")
    if fails:
        print("NOT WRITING; checks failed:\n  " + "\n  ".join(fails))
        sys.exit(1)

    # ------------------------------------------------------------------ report
    L = [f"Code: `code/tools/k_sensitivity.py` at commit `{commit}` (branch feat/k-sensitivity, from 52a0132). "
         f"No LLM / vLLM: dense/BM25/RRF re-derived with `build_retriever` (mxbai-embed-large-v1 on {a.device}); "
         "DAT-select uses the saved dev decisions (judge not re-run).", "",
         "## Verification", ""]
    for key in SETTINGS:
        L.append(f"- Setting {key}, top-10 vs saved dev seeds: " + ", ".join(
            f"{NAME[r]} docs {check[key][r]['docs']}/200" +
            (f", chunks {check[key][r]['chunks']}/200" if check[key][r]["chunks"] is not None else "") for r in BASE)
            + f" (`dev_plain_{{r}}{SETTINGS[key]['saved_tag']}.json` seed_docs; chunk ids vs `step1_seeds.json`).")
    L.append("- k=10 reproduces the reference values: " + "; ".join(
        f"{s} {NAME[r]} {agg[s][r][10]['hit_ab']:.3f}/{agg[s][r][10]['mrr']:.3f}" for (s, r) in REFERENCE) + ".")
    L.append(f"- DAT-select (Setting B): {n_switch}/200 switched to BM25 (`{os.path.basename(a.dat_choice)}` "
             f"`choice`); {dat_agree}/200 agree with the cached judge scores + DAT rule. No dev DAT decisions "
             "exist for Setting A, so DAT is reported for Setting B only.")
    L.append(f"- Answer-bearing questions: {len(q_ab)}/200 (same `answer_bearing_docs` set in both settings).")
    L += ["", "## Definitions", "",
          "Seed set = top-k chunks; docs ranked by first appearance in it (evaluate.py). "
          f"**Hit@k** = answer-bearing doc in the top-k, over the {len(q_ab)} answer-bearing questions. "
          "**MRR@k** = 1/rank of the first answer-bearing doc within the top-k docs (0 if none), same questions. "
          "**+g −l** = questions where the method hits and dense misses / dense hits and the method misses "
          "(answer-bearing Hit@k, same k). Oracle = dense or BM25 hits (per question). "
          "Any-gold Hit@k is over all 200 questions; # gold chunks is over 200, # answer-bearing chunks "
          f"(gold snippet containing an exact answer) over the {len(q_ab)}.", ""]
    for key in SETTINGS:
        ms = [m for m in ("dense", "bm25", "rrf", "dat", "oracle") if m in agg[key]]
        L += [f"## {SETTINGS[key]['label']}", "", "Hit@k (answer-bearing) / MRR@k / +gain −loss vs dense", "",
              "| Method | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
        for m in ms:
            cells = []
            for k in KS:
                x = agg[key][m][k]
                mr = f" / {x['mrr']:.3f}" if "mrr" in x else ""
                gl = "" if m == "dense" else f" / +{x['gain']} −{x['loss']}"
                cells.append(f"{x['hit_ab']:.3f}{mr}{gl}")
            L.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
        L += ["", "Any-gold Hit@k (+gain −loss vs dense) / mean # gold chunks / mean # answer-bearing chunks in top-k", "",
              "| Method | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
        for m in ms:
            cells = []
            for k in KS:
                x = agg[key][m][k]
                gl = "" if m == "dense" else f" (+{x['gain_gold']} −{x['loss_gold']})"
                ch = f" / {x['n_gold']:.2f} / {x['n_ab']:.2f}" if "n_gold" in x else ""
                cells.append(f"{x['hit_gold']:.3f}{gl}{ch}")
            L.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Pre-declared bar (Setting B)", "",
          "Δ = method − dense answer-bearing Hit@k, in points. Passes iff Δ >= 3.0 and gains > losses.", "",
          "| Method | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    verdict = {}
    for m in ("bm25", "rrf", "dat"):
        cells = []
        for k in KS:
            x, d = agg["B"][m][k], agg["B"]["dense"][k]
            delta = 100 * (x["hit_ab"] - d["hit_ab"])
            ok = delta >= 3.0 - 1e-9 and x["gain"] > x["loss"]
            verdict[f"{m}@{k}"] = ok
            cells.append(f"{delta:+.1f} pts, +{x['gain']} −{x['loss']}: {'**PASS**' if ok else 'fail'}")
        L.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    passed = [v for v, ok in verdict.items() if ok]
    L += ["", f"Methods/k that earn an answer-level run: {', '.join(passed) if passed else 'none'}.", ""]
    open(md, "a").write("\n".join(L) + "\n")
    json.dump(dict(meta=dict(commit=commit, ks=KS, answer_bearing_qids=q_ab, dat_choice_B=dat,
                             check=check, bar=BAR, verdict=verdict),
                   top10_chunks=chunks, perq=per, aggregate=agg), open(js, "w"), indent=1)
    print(open(md).read())


if __name__ == "__main__":
    main()
