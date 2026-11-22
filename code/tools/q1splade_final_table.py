"""Final table, Setting B KG2RAG mode, PYTHONHASHSEED = 0: dense (B_kg_dense_h0) vs dense+Q1-SPLADE RRF
(B_kg_q1s_h0), from EXISTING outputs only (no runs, no GPU, no vLLM). Dev only (dev_200.json; never reads
test_1400.json). From code/:
    CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 python tools/q1splade_final_table.py

Retrieval (answer-bearing questions, n = 145): seed Hit@5 / Hit@10 / MRR@10 = the per-question seed metrics
  in seeds.json (seeds stage, c486b25); first checked that each run's recorded seed docs equal the seeds-stage
  lists 200/200.
Response (200 q): strict SAcc / LAcc / ROUGE-2 = evaluate.py, normalised SAcc = normalised_sacc.py, scored as in
  q1splade_full_dev.py --stage score.
Tests (run 2 vs run 1): McNemar exact on strict SAcc, normalised SAcc, LAcc, Hit@5, Hit@10; paired Wilcoxon
  signed-rank on ROUGE-2 (questions where both arms have a justification) and on per-question RR@10 (145 q);
  Holm over these 7 tests (a separate family from the 12-test answer family in the report).
Checks: seed metrics vs the step-1 seed table and answer metrics vs the seed-0 table (perq.json); exits 2 on
  a mismatch. Appends "## Final table — Setting B, KG2RAG, seed 0" to the report; refuses if it exists.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402

M = "/media/gsk/disk4t/amber/projects/KG2RAG"
TITLE = "## Final table — Setting B, KG2RAG, seed 0"
EXPECT_SEED = {"dense": (0.855, 0.931, 0.717), "q1s": (0.897, 0.945, 0.791)}
EXPECT_ANS = {"dense": (0.475, 0.510, 0.590, 0.223), "q1s": (0.480, 0.510, 0.615, 0.219)}


def main():
    from scipy.stats import binomtest, wilcoxon
    from normalised_sacc import sacc_normalised
    p = argparse.ArgumentParser()
    p.add_argument("--report", default=f"{M}/output/bioasq/lexical/answers/q1splade_full_dev.md")
    p.add_argument("--run_dir", default=f"{M}/output/bioasq/lexical/answers/q1splade_full")
    p.add_argument("--data_dir", default="../data/bioasq")
    a = p.parse_args()
    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/q1splade_final_table.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    rep = open(a.report).read()
    if TITLE in rep:
        sys.exit(f"{a.report}: '{TITLE}' already present; refusing")

    dev = json.load(open(f"{a.data_dir}/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    S = json.load(open(f"{a.run_dir}/seeds.json"))
    perq = json.load(open(f"{a.run_dir}/perq.json"))
    names = {"dense": "B_kg_dense_h0", "q1s": "B_kg_q1s_h0"}
    pred = {arm: json.load(open(f"{a.run_dir}/{n}.json")) for arm, n in names.items()}

    doc_list = lambda ids: list(dict.fromkeys(i.split("##")[0] for i in ids))
    chk = {}
    for arm in names:
        if pred[arm]["meta"]["pythonhashseed"] != 0:
            sys.exit(f"{names[arm]}: recorded hash seed is not 0")
        chk[arm] = sum(pred[arm]["seed_docs"][q] == doc_list([c for c, _ in S["lists"][arm][q]]) for q in qids)

    # retrieval (answer-bearing questions)
    sm = S["seed_metrics"]
    ab = [q for q in qids if "hit" in sm["dense"][q]]
    ret = {arm: {"h5": {q: sm[arm][q]["hit"]["5"] for q in ab}, "h10": {q: sm[arm][q]["hit"]["10"] for q in ab},
                 "rr": {q: sm[arm][q]["rr"] for q in ab}} for arm in names}

    # response (200 q)
    def per_q(pr):
        out = {}
        for q in qids:
            ents, just = E.parse_response(pr["answer"][q])
            s, l, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            r = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            out[q] = dict(s=s, n=sacc_normalised(ents, gold[q]["exact_answer"]), l=l, r=r)
        return out
    R = {arm: per_q(pred[arm]) for arm in names}
    mean = lambda xs: sum(xs) / len(xs)
    resp = {arm: {k: mean([R[arm][q][k] for q in qids if R[arm][q][k] is not None]) for k in "snlr"} for arm in names}
    retm = {arm: {k: mean(list(ret[arm][k].values())) for k in ("h5", "h10", "rr")} for arm in names}

    # verification against the report's earlier tables / perq.json
    ok_seed = {arm: tuple(round(retm[arm][k], 3) for k in ("h5", "h10", "rr")) == EXPECT_SEED[arm] for arm in names}
    ok_ans = {arm: tuple(round(resp[arm][k], 3) for k in "snlr") == EXPECT_ANS[arm] for arm in names}
    ok_perq = {arm: all(R[arm][q][k] == perq["perq"]["B_kg"][arm][q][k] for q in qids for k in "snlr") for arm in names}

    def mcn(d, m):
        ao = sum(m[q] and not d[q] for q in d)
        do = sum(d[q] and not m[q] for q in d)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)

    T = []
    for key, lab in (("s", "strict SAcc"), ("n", "normalised SAcc"), ("l", "LAcc")):
        ao, do, pv = mcn({q: R["dense"][q][key] for q in qids}, {q: R["q1s"][q][key] for q in qids})
        T.append(dict(lab=lab, d=100 * (resp["q1s"][key] - resp["dense"][key]), ao=ao, do=do, test="McNemar exact (200 q)", p=pv))
    both = [q for q in qids if R["dense"][q]["r"] is not None and R["q1s"][q]["r"] is not None]
    diff = [R["q1s"][q]["r"] - R["dense"][q]["r"] for q in both]
    T.append(dict(lab="ROUGE-2 F1", d=100 * (resp["q1s"]["r"] - resp["dense"]["r"]), ao=sum(x > 0 for x in diff),
                  do=sum(x < 0 for x in diff), test=f"Wilcoxon ({len(both)} pairs)", p=float(wilcoxon(diff).pvalue)))
    for key, lab in (("h5", "seed Hit@5"), ("h10", "seed Hit@10")):
        ao, do, pv = mcn(ret["dense"][key], ret["q1s"][key])
        T.append(dict(lab=lab, d=100 * (retm["q1s"][key] - retm["dense"][key]), ao=ao, do=do, test=f"McNemar exact ({len(ab)} q)", p=pv))
    rd = [ret["q1s"]["rr"][q] - ret["dense"]["rr"][q] for q in ab]
    T.append(dict(lab="seed MRR@10", d=100 * (retm["q1s"]["rr"] - retm["dense"]["rr"]), ao=sum(x > 0 for x in rd),
                  do=sum(x < 0 for x in rd), test=f"Wilcoxon ({sum(x != 0 for x in rd)} non-zero of {len(ab)})",
                  p=float(wilcoxon(rd).pvalue)))
    order = sorted(range(len(T)), key=lambda i: T[i]["p"])
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(T) - rank) * T[i]["p"]))
        T[i]["holm"] = run_max

    NM = {"dense": "1 dense (`B_kg_dense_h0`)", "q1s": "2 dense+Q1-SPLADE RRF (`B_kg_q1s_h0`)"}
    L = [TITLE, "", f"Added {time.strftime('%F')}. Code: `code/tools/q1splade_final_table.py` at commit `{commit}`; "
         "existing files only (no new runs). Both runs: Setting B, KG2RAG mode (KG-64 `extract_subkgs_hard`, entity+siblings), "
         "PYTHONHASHSEED = 0 (recorded in `meta.pythonhashseed`), k = 10, frozen reader.", "",
         f"### Table 1 — retrieval (answer-bearing questions, n = {len(ab)}) and response (all 200)", "",
         "| Run | seed Hit@5 | seed Hit@10 | seed MRR@10 | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2 F1 |",
         "|---|---|---|---|---|---|---|---|"]
    for arm in names:
        L.append(f"| {NM[arm]} | {retm[arm]['h5']:.3f} | {retm[arm]['h10']:.3f} | {retm[arm]['rr']:.3f} | "
                 f"{resp[arm]['s']:.3f} | {resp[arm]['n']:.3f} | {resp[arm]['l']:.3f} | {resp[arm]['r']:.3f} |")
    L += ["", "### Table 2 — run 2 vs run 1", "",
          "Δ = run 2 − run 1 in points (MRR@10 ×100). arm-only / dense-only = discordant questions (McNemar) or questions "
          "where run 2 / run 1 is higher (Wilcoxon). Holm over these 7 tests (its own family; the 12-test answer family above is unchanged).", "",
          "| Metric | Δ (points) | arm-only / dense-only | test | p | Holm p (7 tests) |", "|---|---|---|---|---|---|"]
    for t in T:
        L.append(f"| {t['lab']} | {t['d']:+.1f} | {t['ao']} / {t['do']} | {t['test']} | {t['p']:.3f} | {t['holm']:.3f} |")
    yn = lambda b: "match" if b else "MISMATCH"
    L += ["", "### Checks", "",
          f"- Seed docs recorded in each run = seeds-stage lists: dense {chk['dense']}/200, Q1-SPLADE {chk['q1s']}/200.",
          f"- Seed metrics vs the step-1 seed table (dense 0.855 / 0.931 / 0.717, Q1-SPLADE 0.897 / 0.945 / 0.791): "
          f"dense {yn(ok_seed['dense'])}, Q1-SPLADE {yn(ok_seed['q1s'])}.",
          f"- Answer metrics vs the seed-0 table (0.475 / 0.510 / 0.590 / 0.223 and 0.480 / 0.510 / 0.615 / 0.219): "
          f"dense {yn(ok_ans['dense'])}, Q1-SPLADE {yn(ok_ans['q1s'])}; per-question scores = `perq.json` B_kg: "
          f"dense {yn(ok_perq['dense'])}, Q1-SPLADE {yn(ok_perq['q1s'])}.", ""]
    txt = "\n".join(L)
    print(txt)
    if not (all(ok_seed.values()) and all(ok_ans.values()) and all(ok_perq.values()) and set(chk.values()) == {200}):
        sys.exit(2)
    with open(a.report, "a") as f:
        f.write(("\n" if not rep.endswith("\n") else "") + "\n" + txt)


if __name__ == "__main__":
    main()
