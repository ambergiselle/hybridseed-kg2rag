"""Lexical seed retrieval, Phase 2 (needs vLLM on localhost:8000) + post-hoc L4b. Dev only. From code/:
    python tools/lexical_phase2.py --out_dir ../output/bioasq/lexical ...

Same settings, ranking, labels, metrics and bar as tools/lexical_dev.py (Phase 1); L2 uses the Phase 1
dev-tuned (k1, b) read from lexical_dev_phase1_perq.json.
  L4b (POST-HOC, added after Phase 1 showed L4's dictionary was dominated by lower-case false-positive
       short forms such as "is" -> "in omnivores"): L4 with every short form required to contain an
       upper-case letter (both expansion directions). Everything else as L4.
  Q1  Query2doc-style expansion. Llama-3.1-8B-Instruct, temperature 0, max_tokens 128, one user message:
        Q1_PROMPT below. Generations cached in <out_dir>/q1_generations_dev.json (reused, never overwritten).
      Q1-BM25 = L2 BM25 with query tokens bio_tokens(question, query) + bio_tokens(pseudo-passage, query);
      Q1-SPLADE = S1 on the text "question pseudo-passage" (max_length 256).
  DAT DAT-select (tools/dat_select.py, 52a0132: same JUDGE_PROMPT, parse_scores, rule `choose`): passage A
      = dense top-1, passage B = lexical-side top-1; use the lexical side iff B scores 5 and A < 5;
      unparseable -> dense. Lexical sides: L2, S1, Q1-BM25, Q1-SPLADE (and L0 as a harness check: on the
      closed pools it re-judges the cached 52a0132 decisions). Judge scores cached per (setting, side) in
      <out_dir>/judge_{setting}_{side}.json (reused, never overwritten).
Checks: closed dense / L0 / RRF vs saved seeds 200/200 (as Phase 1); recomputed L2 / S1 / dense+S1 RRF
top-10 identical to Phase 1's per-question lists. Appends "## Phase 2" to <out_dir>/lexical_dev.md (Phase 1
must be present, Phase 2 absent); writes <out_dir>/lexical_dev_phase2_perq.json (refuses to overwrite).
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import lexical_dev as LD  # noqa: E402
from lexical_dev import (KS, SparseBM25, abbrev_tables, agg, bio_tokens, closed_lists, closed_metrics,  # noqa: E402
                         closed_rrf, expansions, minrank, open_metrics, oracle, stage)
from dat_select import JUDGE_PROMPT, choose, judge_messages, parse_scores  # noqa: E402
from open_step0 import get_embed, load_corpus, ranked_top  # noqa: E402
from retrievers import tie_break_key, tokenize  # noqa: E402

Q1_PROMPT = ("Write a short passage (2-4 sentences) that answers the following biomedical question. "
             "Write it like a passage from a scientific abstract.\n\nQuestion: {question}\n\nPassage:")
SIDES = ("L0", "L2", "S1", "Q1b", "Q1s")
NAME = {"L0": "L0 BM25", "L2": "L2 (dev-tuned)", "S1": "S1 SPLADE", "L4b": "L4b abbrev, upper-case filter (post-hoc)",
        "Q1b": "Q1-BM25 (L2 + pseudo-passage)", "Q1s": "Q1-SPLADE", "dense": "dense"}


class Splade8(LD.Splade):  # vLLM holds 0.72 of the GPU: smaller SPLADE batches
    def encode(self, texts, bs=8, desc=None):
        return super().encode(texts, bs=bs, desc=desc)


def upper_tables(res):
    return abbrev_tables(dict(corpus_dict={s: v for s, v in res["corpus_dict"].items() if any(c.isupper() for c in s)}))


def llm(client, model, messages, max_tokens):
    r = client.chat.completions.create(model=model, messages=messages, temperature=0.0, max_tokens=max_tokens)
    return r.choices[0].message.content or ""


def generate_q1(dev, path, client, model):
    if os.path.exists(path):
        stage(f"Q1 generations loaded from cache {path}")
        return json.load(open(path))["generations"]
    stage("Q1: generating pseudo-passages (temperature 0, max_tokens 128)")
    with ThreadPoolExecutor(16) as ex:
        outs = list(ex.map(lambda q: llm(client, model, [{"role": "user", "content": Q1_PROMPT.format(question=q["body"])}], 128), dev))
    gen = {str(q["id"]): o.strip() for q, o in zip(dev, outs)}
    json.dump(dict(meta=dict(model=model, temperature=0.0, max_tokens=128, prompt=Q1_PROMPT), generations=gen), open(path, "w"), indent=1)
    stage(f"Q1: wrote {path}")
    return gen


def run_judge(dev, path, client, model, a_txt, b_txt, a_id, b_id, label):
    if os.path.exists(path):
        stage(f"judge {label}: loaded from cache {path}")
        return json.load(open(path))["scores"]
    stage(f"judge {label}: {len(dev)} prompts")
    qids = [str(q["id"]) for q in dev]
    with ThreadPoolExecutor(16) as ex:
        raws = list(ex.map(lambda q: llm(client, model, judge_messages(q["body"], a_txt[str(q["id"])], b_txt[str(q["id"])]), 8), dev))
    out = {}
    for qid, raw in zip(qids, raws):
        sc = parse_scores(raw)
        out[qid] = dict(dense_id=a_id[qid], lex_id=b_id[qid], same=a_id[qid] == b_id[qid], raw=raw,
                        dense=sc[0] if sc else None, lex=sc[1] if sc else None)
    json.dump(dict(meta=dict(model=model, temperature=0.0, max_tokens=8, order="A = dense top-1, B = lexical top-1",
                             prompt=JUDGE_PROMPT, label=label), scores=out), open(path, "w"), indent=1)
    return out


def decide(scores):
    return {q: "dense" if s["dense"] is None else ("lex" if choose(s["dense"], s["lex"]) == "bm25" else "dense")
            for q, s in scores.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/lexical")
    p.add_argument("--open_dir", default="../output/bioasq/open")
    p.add_argument("--step1_seeds", default="../output/bioasq/kgseed/step1_seeds.json")
    p.add_argument("--saved_dir", default="../output/bioasq/thesis2")
    p.add_argument("--dat_cache", default="../output/bioasq/datselect/judge_scores_dev.json")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    O = a.out_dir
    md, js = f"{O}/lexical_dev.md", f"{O}/lexical_dev_phase2_perq.json"
    if os.path.exists(js):
        sys.exit(f"refusing to overwrite {js}")
    rep = open(md).read()
    if "## Phase 1 (no LLM)" not in rep or "## Phase 2" in rep:
        sys.exit(f"{md}: Phase 1 must be present and Phase 2 absent")
    here = os.path.dirname(os.path.abspath(__file__))
    git = lambda *c: subprocess.run(["git", *c], cwd=here, capture_output=True, text=True)
    me = os.path.abspath(__file__)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/lexical_phase2.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    P1 = json.load(open(f"{O}/lexical_dev_phase1_perq.json"))
    K1, B = P1["meta"]["k1"], P1["meta"]["b"]
    stage(f"Phase 2 at commit {commit}; L2 k1={K1} b={B} (from Phase 1)")

    from openai import OpenAI
    client = OpenAI(base_url=a.llm_api_base, api_key="dummy")
    stage(f"vLLM models: {[m.id for m in client.models.list().data]}")

    dev = json.load(open(f"{LD.D}/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    gen = generate_q1(dev, f"{O}/q1_generations_dev.json", client, a.llm_model)
    ab_res = json.load(open(f"{O}/abbrev_dev.json"))
    s2l, l2s = upper_tables(ab_res)
    stage(f"L4b tables: {len(s2l)} short->long, {len(l2s)} long->short")
    step1 = json.load(open(a.step1_seeds)) if os.path.exists(a.step1_seeds) else None

    embed = get_embed("cuda")
    splade = Splade8()
    # ============================ closed
    pools, cchk = LD.run_closed(dev, embed, splade, s2l, l2s, step1, a.saved_dir)  # p["exp"] = L4b expansions
    q1s_q = splade.encode([f"{q['body']} {gen[str(q['id'])]}" for q in dev])
    uniq = sorted({t for pp in pools.values() for t in pp["texts"]})
    row = {t: i for i, t in enumerate(uniq)}
    Mp = splade.encode(uniq, desc="splade pools (Q1)")
    for j, q in enumerate(dev):
        pp = pools[str(q["id"])]
        bm = SparseBM25(pp["toks"], k1=K1, b=B)
        pp["L2"] = bm.scores(Counter(pp["qtoks"]))
        pp["L4b"] = bm.scores(Counter(pp["qtoks"] + [t for e in pp["exp"] for t in bio_tokens(e)]))
        pp["Q1b"] = bm.scores(Counter(pp["qtoks"] + bio_tokens(gen[str(q["id"])], query=True)))
        pp["Q1s"] = np.asarray((Mp[[row[t] for t in pp["texts"]]] @ q1s_q[j].T).todense()).ravel()
    CL = {m: closed_lists(pools, dev, m) for m in ("dense", "L0", "L2", "S1", "L4b", "Q1b", "Q1s")}
    for m in ("L0", "L2", "S1", "L4b", "Q1b", "Q1s"):
        CL[f"rrf_{m}"] = closed_rrf(pools, dev, m)
    p1c = {m: sum(CL[m][q] == P1["closed"][m][q]["top10"] for q in P1["closed"][m]) for m in ("L2", "S1", "rrf_S1")}
    stage(f"closed: recomputed vs Phase 1 top-10 {p1c} (of {len(P1['closed']['L2'])})")

    # ============================ open
    stage("open: loading corpus / embeddings / SPLADE cache; building L2 index")
    corpus, _ = load_corpus(f"{a.open_dir}/corpus.jsonl")
    ids, texts = [x["id"] for x in corpus], [x["text"] for x in corpus]
    P = np.load(f"{a.open_dir}/corpus_emb.npy")
    import pickle
    bm25_l0 = pickle.load(open(f"{a.open_dir}/bm25.pkl", "rb"))
    labels = json.load(open(f"{a.open_dir}/labels_dev.json"))["labels"]
    bm_l2 = SparseBM25([bio_tokens(t) for t in texts], k1=K1, b=B)
    S_open = sp.load_npz(f"{O}/splade_open_csr.npz")
    S_q = splade.encode([q["body"] for q in dev])
    OL = {m: {} for m in CL}
    stage("open: retrieval per question")
    for j, q in enumerate(dev):
        qid = str(q["id"])
        dense = P @ np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        qt = bio_tokens(q["body"], query=True)
        sc = {"L0": np.asarray(bm25_l0.get_scores(tokenize(q["body"]))),
              "L2": bm_l2.scores(Counter(qt)),
              "S1": np.asarray((S_open @ S_q[j].T).todense()).ravel(),
              "L4b": bm_l2.scores(Counter(qt + [t for e in expansions(q["body"], s2l, l2s) for t in bio_tokens(e)])),
              "Q1b": bm_l2.scores(Counter(qt + bio_tokens(gen[qid], query=True))),
              "Q1s": np.asarray((S_open @ q1s_q[j].T).todense()).ravel()}
        OL["dense"][qid] = ranked_top(dense, ids, qid, 10)
        rd = minrank(dense)
        for m, s in sc.items():
            OL[m][qid] = ranked_top(s, ids, qid, 10)
            OL[f"rrf_{m}"][qid] = ranked_top(1.0 / (60 + rd) + 1.0 / (60 + minrank(s)), ids, qid, 10)
    p1o = {m: sum([ids[i] for i in OL[m][q]] == P1["open"][m][q]["top10"] for q in P1["open"][m]) for m in ("L2", "S1", "rrf_S1")}
    stage(f"open: recomputed vs Phase 1 top-10 {p1o} (of {len(P1['open']['L2'])})")

    # ============================ DAT judges
    dense_c = {q: CL["dense"][q][0] for q in qids}
    ptext = {q: dict(zip(pools[q]["ids"], pools[q]["texts"])) for q in qids}
    judges, dat_lists = {}, {"closed": {}, "open": {}}
    for side in SIDES:
        for setting in ("closed", "open"):
            if setting == "closed":
                a_id, b_id = dense_c, {q: CL[side][q][0] for q in qids}
                at, bt = {q: ptext[q][a_id[q]] for q in qids}, {q: ptext[q][b_id[q]] for q in qids}
            else:
                a_i, b_i = {q: OL["dense"][q][0] for q in qids}, {q: OL[side][q][0] for q in qids}
                a_id, b_id = {q: ids[i] for q, i in a_i.items()}, {q: ids[i] for q, i in b_i.items()}
                at, bt = {q: texts[i] for q, i in a_i.items()}, {q: texts[i] for q, i in b_i.items()}
            sc = run_judge(dev, f"{O}/judge_{setting}_{side}.json", client, a.llm_model, at, bt, a_id, b_id, f"{setting}/{side}")
            ch = decide(sc)
            judges[(setting, side)] = dict(scores=sc, choice=ch, n_switch=sum(v == "lex" for v in ch.values()),
                                           n_fail=sum(s["dense"] is None for s in sc.values()),
                                           n_same=sum(s["same"] for s in sc.values()))
            src = CL if setting == "closed" else OL
            dat_lists[setting][f"dat_{side}"] = {q: src[side][q] if ch[q] == "lex" else src["dense"][q] for q in qids}
            stage(f"DAT {setting}/{side}: switched {judges[(setting, side)]['n_switch']}/200, unparseable {judges[(setting, side)]['n_fail']}, same top-1 {judges[(setting, side)]['n_same']}")
    cached = json.load(open(a.dat_cache))["scores"]
    jl0 = judges[("closed", "L0")]["scores"]
    harness = dict(same_top1=sum(cached[q]["dense_chunk"] == jl0[q]["dense_id"] and cached[q]["bm25_chunk"] == jl0[q]["lex_id"] for q in qids),
                   same_scores=sum((cached[q]["dense"], cached[q]["bm25"]) == (jl0[q]["dense"], jl0[q]["lex"]) for q in qids),
                   same_choice=sum((choose(cached[q]["dense"], cached[q]["bm25"]) == "bm25") == (judges[("closed", "L0")]["choice"][q] == "lex")
                                   for q in qids if cached[q]["dense"] is not None))
    stage(f"DAT harness check vs cached 52a0132 judge (closed L0): {harness}")

    # ============================ metrics
    Cm = {m: closed_metrics(v, dev) for m, v in {**CL, **dat_lists["closed"]}.items()}
    Om = {m: open_metrics(v, labels, ids) for m, v in {**OL, **dat_lists["open"]}.items()}
    A = {"closed": {m: agg(v, Cm["dense"]) for m, v in Cm.items()}, "open": {m: agg(v, Om["dense"]) for m, v in Om.items()}}
    new_lex = ("L4b", "Q1b", "Q1s")
    ORC = {s: {m: agg(oracle(M["dense"], M[m]), M["dense"]) for m in new_lex} for s, M in (("closed", Cm), ("open", Om))}
    for s in ("closed", "open"):  # Phase 1 dense must be unchanged
        assert abs(A[s]["dense"]["hit@10"] - P1["aggregate"][s]["dense"]["hit@10"]) < 1e-12

    # ============================ report
    L = ["## Phase 2 (vLLM: Q1, DAT-select) + post-hoc L4b", "",
         f"Code: `code/tools/lexical_phase2.py` at commit `{commit}` (helpers from `lexical_dev.py`). vLLM "
         f"`{a.llm_model}`, `--gpu-memory-utilization 0.72 --max-model-len 8192 --max-num-seqs 16 --enforce-eager`; "
         "temperature 0. L2 (k1, b) = "
         f"({K1}, {B}) from Phase 1 (dev-tuned).", "",
         "### Checks", "",
         f"- Closed: dense / L0 / RRF vs saved seeds {cchk['saved_docs']}, vs pipeline {cchk['pipeline_lists']} (of 200). "
         f"Recomputed top-10 identical to Phase 1: closed {p1c} (of {len(P1['closed']['L2'])}), open {p1o} (of {len(P1['open']['L2'])}).",
         f"- DAT harness: re-judging the closed Setting B L0 side (= 52a0132's DAT-select) vs the cached judge "
         f"`judge_scores_dev.json`: same top-1 pair {harness['same_top1']}/200, identical scores {harness['same_scores']}/200, "
         f"same decision {harness['same_choice']}/200.", "",
         "### Q1 prompt", "", f"```\n{Q1_PROMPT}\n```", "", "Examples:", ""]
    for q in qids[:3]:
        L.append(f"- **{gold[q]['body']}** → {gen[q][:300]}{'…' if len(gen[q]) > 300 else ''}")
    nexp = {q: expansions(gold[q]["body"], s2l, l2s) for q in qids}
    wb = [q for q in qids if nexp[q]]
    L += ["", "### L4b (POST-HOC)", "",
          "Added after Phase 1: L4 is **broken** (its dictionary is dominated by lower-case false-positive short forms, "
          "e.g. 'is' -> 'in omnivores' appended to 129/200 questions). L4b = L4 with short forms required to contain an "
          f"upper-case letter: {len(s2l)} short->long, {len(l2s)} long->short; **questions expanded {len(wb)}/200**. "
          "Post-hoc and dev-informed.", "", "Examples:", ""]
    for q in wb[:8]:
        L.append(f"- {gold[q]['body']} -> + {'; '.join(nexp[q])}")
    L += ["", "### DAT-select decisions", "", "| Setting | Lexical side | Switched to lexical | Same top-1 | Unparseable |", "|---|---|---|---|---|"]
    for side in SIDES:
        for s in ("closed", "open"):
            j = judges[(s, side)]
            L.append(f"| {s} | {NAME[side]} | {j['n_switch']}/200 | {j['n_same']} | {j['n_fail']} |")
    rows = ["dense", "L4b", "Q1b", "Q1s", "rrf_L4b", "rrf_Q1b", "rrf_Q1s"] + [f"dat_{s}" for s in SIDES]
    nm = lambda m: NAME.get(m) or (f"dense+{NAME[m[4:]]} RRF" if m.startswith("rrf_") else f"DAT dense/{NAME[m[4:]]}")

    def table(key, title, note):
        T = A[key]
        out = ["", f"### {title}", "", f"{note} Cells: Hit@k (+gain/−loss vs dense at that k).", "",
               "| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |", "|---|---|---|---|---|---|"]
        for m in rows:
            x = T[m]
            out.append(f"| {nm(m)} | " + " | ".join(f"{x[f'hit@{k}']:.3f}" + ("" if m == "dense" else f" (+{x[f'g@{k}']}/−{x[f'l@{k}']})") for k in KS)
                       + f" | {x['mrr']:.3f} |")
        out += ["", "| Oracle | Hit@1 | Hit@3 | Hit@5 | Hit@10 |", "|---|---|---|---|---|"]
        for m in new_lex:
            x = ORC[key][m]
            out.append(f"| dense or {NAME[m]} | " + " | ".join(f"{x[f'hit@{k}']:.3f} (+{x[f'g@{k}']})" for k in KS) + " |")
        return out

    L += table("closed", "Setting B dev pools (closed), Phase 2 methods", f"n = {A['closed']['dense']['n']}.")
    L += table("open", "Open retrieval dev, Phase 2 methods", f"n = {A['open']['dense']['n']}.")
    # combined bar check: Phase 1 RRF rows (from Phase 1 aggregates) + Phase 2 fusions
    P1A = P1["aggregate"]
    fus = [(f"rrf_{m}", P1A, f"dense+{m} RRF" + (" (dev-tuned)" if m in ("L2", "L3") else "") + (" [L4 broken]" if m == "L4" else ""))
           for m in P1["meta"]["lex"]]
    fus += [("rrf_L4b", A, "dense+L4b RRF (post-hoc, dev-tuned)"), ("rrf_Q1b", A, "dense+Q1-BM25 RRF (dev-tuned k1/b)"),
            ("rrf_Q1s", A, "dense+Q1-SPLADE RRF")]
    fus += [(f"dat_{s}", A, f"DAT dense/{NAME[s]}") for s in SIDES]
    L += ["", "### Bar check (all fusions, Phase 1 + 2)", "",
          "B = Setting B Δ vs dense (points, +gains/−losses); open = Δ vs dense on the same metric (≥ 0 required). "
          "Per the note under the bar, the deciding seed result is **Hit@10 in open retrieval** (last data column).", "",
          "| Fusion | Hit@1: B | Hit@1: open | Hit@10: B | Hit@10: open | Bar (as written) |", "|---|---|---|---|---|---|"]
    verdict = {}
    for f, src, label in fus:
        cells, ok_any = [], False
        for k in (1, 10):
            b, o = src["closed"][f], src["open"][f]
            db = 100 * (b[f"hit@{k}"] - src["closed"]["dense"][f"hit@{k}"])
            do = 100 * (o[f"hit@{k}"] - src["open"]["dense"][f"hit@{k}"])
            okb, oko = db >= 3.0 - 1e-9 and b[f"g@{k}"] > b[f"l@{k}"], do >= -1e-9
            ok_any |= okb and oko
            cells += [f"{db:+.1f} (+{b[f'g@{k}']}/−{b[f'l@{k}']}) {'✓' if okb else '✗'}",
                      f"{do:+.1f} (+{o[f'g@{k}']}/−{o[f'l@{k}']}) {'✓' if oko else '✗'}"]
        verdict[f] = ok_any
        L.append(f"| {label} | " + " | ".join(cells) + f" | {'✓' if ok_any else '✗'} |")
    L += ["", "No row passes on Hit@10 in Setting B (≥ 3 points)." if not any(
        100 * (src["closed"][f]["hit@10"] - src["closed"]["dense"]["hit@10"]) >= 3 for f, src, _ in fus) else "", ""]
    with open(md, "a") as fh:
        fh.write("\n".join(L) + "\n")
    json.dump(dict(meta=dict(commit=commit, k1=K1, b=B, harness=harness, closed_checks=cchk, phase1_consistency=dict(closed=p1c, open=p1o),
                             verdict=verdict, q1_prompt=Q1_PROMPT,
                             dat={f"{s}/{side}": {k: v for k, v in j.items() if k != "scores"} for (s, side), j in judges.items()}),
                   closed=Cm, open={m: v for m, v in Om.items()}, aggregate=A, oracle=ORC), open(js, "w"))
    stage(f"wrote Phase 2 to {md} and {js}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
