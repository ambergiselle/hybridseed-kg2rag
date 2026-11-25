"""Addendum to output/bioasq/test_open7/test_open7_internal_stats.md (no new runs; reads scores.json only, CPU):
(1) McNemar exact (strict SAcc) for each hybrid vs its own dense-only and MiniLM dense vs mxbai dense;
(2) TOST +-3 points (paired t, as in test_open7.stage_score) for MiniLM+bm25s vs mxbai dense.
Appends a dated section (existing text untouched); refuses if the section is already there. From code/:
    python tools/test_open7_stats2.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import test_final as TF  # noqa: E402  (git_commit)
from test_open7 import NAME, RD  # noqa: E402

OUT = f"{RD}/test_open7_internal_stats.md"
HEAD = "## Addendum: hybrid vs own dense-only, MiniLM vs mxbai, TOST MiniLM+bm25s vs mxbai"


def main():
    from scipy.stats import binomtest, t as tdist
    commit = TF.git_commit()
    if HEAD in open(OUT).read():
        sys.exit("addendum already present; refusing")
    S = json.load(open(f"{RD}/scores.json"))
    R, qual = S["perq"], S["quality"]
    qids = list(R["mxbai_dense"])
    assert len(qids) == 1400 and all(set(R[r]) == set(qids) for r in R)

    def mcn(ref, arm):
        ao = sum(R[arm][q]["s"] and not R[ref][q]["s"] for q in qids)
        ro = sum(R[ref][q]["s"] and not R[arm][q]["s"] for q in qids)
        return ao, ro, (binomtest(min(ao, ro), ao + ro, 0.5).pvalue if ao + ro else 1.0)
    L = ["", HEAD, "",
         f"Added {time.strftime('%F')} at commit `{commit}` (`code/tools/test_open7_stats2.py`) from `scores.json` (scoring commit "
         f"`{S['meta']['commit']}`, answers `{S['meta']['answers_commit']}`); no new runs. Strict SAcc, 1,400 questions; McNemar exact, two-sided.", "",
         "| Comparison | Δ (points) | arm-only / reference-only | McNemar p |", "|---|---|---|---|"]
    for ref, arm in (("mxbai_dense", "mxbai_bm25"), ("medcpt_dense", "medcpt_bm25"), ("minilm_dense", "minilm_bm25"),
                     ("minilm_dense", "minilm_bm25s"), ("mxbai_dense", "minilm_dense")):
        ao, ro, p = mcn(ref, arm)
        L.append(f"| {NAME[arm]} vs {NAME[ref]} | {100 * (qual[arm]['s'] - qual[ref]['s']):+.1f} | {ao} / {ro} | {p:.4f} |")
    d = np.array([R["minilm_bm25s"][q]["s"] - R["mxbai_dense"][q]["s"] for q in qids], dtype=float)
    n = len(d)
    dm, se, marg = d.mean(), d.std(ddof=1) / np.sqrt(n), 0.03
    p_lo, p_hi = 1 - tdist.cdf((dm + marg) / se, n - 1), tdist.cdf((dm - marg) / se, n - 1)
    ci = (dm - tdist.ppf(0.95, n - 1) * se, dm + tdist.ppf(0.95, n - 1) * se)
    L += ["", "TOST equivalence, MiniLM+BM25 (bm25s) RRF vs mxbai dense only, margin ±3 points strict SAcc (paired per-question "
          "differences, two one-sided paired t-tests, α = 0.05):", "",
          f"- mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points",
          f"- p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; TOST p = {max(p_lo, p_hi):.4f} → "
          f"{'equivalent within ±3 points' if max(p_lo, p_hi) < 0.05 else 'equivalence NOT shown within ±3 points'}", ""]
    with open(OUT, "a") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
