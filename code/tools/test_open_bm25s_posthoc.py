"""Post-hoc EXPLORATORY comparisons for test_open_bm25s (requested 2026-12-03, after the final results; not pre-declared).

7. MiniLM + BM25 (bm25s) RRF vs 3. mxbai + BM25 (bm25s) RRF and vs 5. MedCPT + BM25 (bm25s) RRF, strict SAcc over the 1,400 test
questions: exact McNemar (two-sided) and TOST equivalence, margin +-3 points, exactly as for the primary 7 vs 2 in
test_open_bm25s.stage_score. Reads the stored answers (*_h0.json) and scores.json only; no retrieval or generation.

Checks before anything is written (else exit without writing):
  - per-question strict SAcc re-scored from the stored answers with the same scoring code (evaluate.parse_response /
    factoid_scores) equals scores.json["perq"] for all 7 runs;
  - the test code below reproduces the committed primary 7 vs 2 numbers (mean, SE, CI, TOST p, McNemar counts and p).
Then appends a new section to test_open_bm25s_internal_stats.md (the pre-declared sections are not touched).

Run from code/:  python tools/test_open_bm25s_posthoc.py
"""
import datetime
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, t as tdist

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import test_open_bm25s as T  # noqa: E402

E, TF = T.E, T.TF
STATS = T.SPLIT["test"]["stats"]
HEAD = "## Post-hoc exploratory comparisons (added %s, after final results)"


def mcnemar(R, arm, ref, qids):  # = stage_score.mcn
    ao = sum(R[arm][q]["s"] and not R[ref][q]["s"] for q in qids)
    ro = sum(R[ref][q]["s"] and not R[arm][q]["s"] for q in qids)
    return ao, ro, (binomtest(min(ao, ro), ao + ro, 0.5).pvalue if ao + ro else 1.0)


def tost(R, arm, ref, qids, marg=0.03):  # = stage_score primary TOST
    N = len(qids)
    d = np.array([R[arm][q]["s"] - R[ref][q]["s"] for q in qids], dtype=float)
    dm, se = d.mean(), d.std(ddof=1) / np.sqrt(N)
    p_lo, p_hi = (1 - tdist.cdf((dm + marg) / se, N - 1), tdist.cdf((dm - marg) / se, N - 1)) if se > 0 else (float("nan"),) * 2
    ci = (dm - tdist.ppf(0.95, N - 1) * se, dm + tdist.ppf(0.95, N - 1) * se)
    return dm, se, ci, p_lo, p_hi


def main():
    T.S.update(T.SPLIT["test"], name="test")
    commit = TF.git_commit()
    qs = T.load_qs()
    gold = {str(q["id"]): q for q in qs}
    qids = list(gold)
    N = len(qids)
    SC = json.load(open(f"{T.BASE}/scores.json"))
    R = SC["perq"]
    # 1. re-score strict SAcc from the stored answers with the same scoring code and compare with scores.json
    for r in T.RUNS:
        pred = json.load(open(f"{T.BASE}/{r}_h0.json"))
        if set(pred["answer"]) != set(qids) or pred["meta"]["pythonhashseed"] != 0:
            sys.exit(f"{r}: question set / hash seed mismatch")
        bad = [q for q in qids if E.factoid_scores(E.parse_response(pred["answer"][q])[0], gold[q]["exact_answer"])[0] != R[r][q]["s"]]
        if bad:
            sys.exit(f"{r}: re-scored strict SAcc differs from scores.json on {len(bad)} questions, e.g. {bad[:3]}")
    print(f"re-scored strict SAcc = scores.json perq for all 7 runs ({N} questions each)")
    # 2. the test code reproduces the committed primary 7 vs 2
    dm, se, ci, p_lo, p_hi = tost(R, "minilm_bm25s", "mxbai_dense", qids)
    ao, ro, p = mcnemar(R, "minilm_bm25s", "mxbai_dense", qids)
    got = (f"- mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points",
           f"- p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; TOST p = {max(p_lo, p_hi):.4f}",
           f"| {ao} / {ro} | {p:.4f} |")
    text = open(STATS).read()
    if not all(g in text for g in got):
        sys.exit(f"the test code does not reproduce the committed primary 7 vs 2: {got}")
    print("reproduced the committed primary 7 vs 2:", *got, sep="\n  ")
    today = datetime.date.today().isoformat()
    if "## Post-hoc exploratory comparisons" in text:
        sys.exit("a post-hoc section is already present; refusing")
    # 3. post-hoc comparisons
    L = ["", HEAD % today, "",
         f"Requested on {today}, after the final results; **not pre-declared**, exploratory only; **no multiple-comparison correction** is applied "
         "(to these or to the comparisons above). Computed from the stored answers and `scores.json` only (no retrieval or generation rerun), "
         f"script `code/tools/test_open_bm25s_posthoc.py` at commit `{commit}`, with the same scoring (strict SAcc re-scored from the stored "
         "answers = `scores.json`, all 7 runs) and the same tests as the primary 7 vs 2 (which this script reproduces exactly): strict SAcc over "
         f"{N} questions; McNemar exact, two-sided; TOST margin ±3 points, two one-sided paired t-tests on the per-question differences, α = 0.05. "
         "Δ = 7 minus the reference configuration.", "",
         "| Comparison | Δ strict SAcc (points) | reference correct only / 7 correct only | McNemar p |", "|---|---|---|---|"]
    tl = []
    for ref, num in (("mxbai_bm25s", 3), ("medcpt_bm25s", 5)):
        ao, ro, p = mcnemar(R, "minilm_bm25s", ref, qids)
        dpt = 100 * (np.mean([R["minilm_bm25s"][q]["s"] for q in qids]) - np.mean([R[ref][q]["s"] for q in qids]))
        L.append(f"| 7. MiniLM + BM25 (bm25s) RRF vs {num}. {T.NAME[ref]} | {dpt:+.1f} | {ro} / {ao} | {p:.4f} |")
        dm, se, ci, p_lo, p_hi = tost(R, "minilm_bm25s", ref, qids)
        tl += [f"- **7 vs {num}** ({T.NAME[ref]}): mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI "
               f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points; p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; "
               f"TOST p = {max(p_lo, p_hi):.4f} → "
               f"{'equivalent within ±3 points' if max(p_lo, p_hi) < 0.05 else 'equivalence NOT shown within ±3 points'}"]
    L += ["", "TOST equivalence, margin ±3 points strict SAcc:", "", *tl, ""]
    with open(STATS, "a") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"appended to {STATS}")


if __name__ == "__main__":
    main()
