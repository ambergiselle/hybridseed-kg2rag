"""Final 4-row table (kg_final_dev.md) with paired ROUGE-2 F1. Scoring only, existing files only (no runs, no GPU):
    python tools/kg_final_paired_table.py
Hit@5 / Hit@10 / MRR@10 / strict SAcc / normalised SAcc / LAcc = kg_final/perq.json (open_kg_dev score stage);
paired ROUGE-2 = output/bioasq/rouge_paired/rouge2_paired_open.json (rouge_paired.py --rouge_mode paired --tag open):
both runs of a setting over the questions where both have a justification. Checks that the skip-rule ROUGE-2 there
equals the old table's and that the Wilcoxon p equals the 14-test family's. Appends a new section; keeps the old one.
"""
import json
import os
import subprocess
import sys
import time


M = "/media/gsk/disk4t/amber/projects/KG2RAG"
REP = f"{M}/output/bioasq/lexical/answers/kg_final_dev.md"
TITLE = "## Final table with paired ROUGE-2 — KG2RAG mode, PYTHONHASHSEED 0"


def main():
    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/kg_final_paired_table.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    rep = open(REP).read()
    if TITLE in rep:
        sys.exit("section already present; refusing")
    K = json.load(open(f"{M}/output/bioasq/lexical/answers/kg_final/perq.json"))
    RP = json.load(open(f"{M}/output/bioasq/rouge_paired/rouge2_paired_open.json"))
    comp = {"B": next(c for c in RP["comparisons"] if c["ctx"].startswith("Setting B dev")),
            "open": next(c for c in RP["comparisons"] if c["ctx"].startswith("Open retrieval dev"))}
    rows, tests = K["rows"], K["tests"]
    ok = []
    for sk, c in comp.items():
        t = next(t for t in tests if t["set"] == sk and t["lab"] == "ROUGE-2 F1")
        ok.append(round(c["skip_b"], 6) == round(rows[sk]["resp"]["dense"]["r"], 6)
                  and round(c["skip_m"], 6) == round(rows[sk]["resp"]["q1s"]["r"], 6)
                  and abs(c["p"] - t["p"]) < 1e-12)
    NM = {("B", "dense"): "1 Setting B, dense", ("B", "q1s"): "2 Setting B, dense+Q1-SPLADE RRF",
          ("open", "dense"): "3 Open, dense", ("open", "q1s"): "4 Open, dense+Q1-SPLADE RRF"}
    L = [TITLE, "", f"Added {time.strftime('%F')}; the table above is kept unchanged. Code: `code/tools/kg_final_paired_table.py` at "
         f"commit `{commit}`; existing files only. ROUGE-2 here is the paired rule (`rouge_paired.py --rouge_mode paired --tag open`, "
         f"commit `{RP['meta']['commit']}`, `output/bioasq/rouge_paired/rouge2_paired_open.json`): both runs of a setting averaged over the "
         "questions where both have a non-empty justification (n per setting below). All other columns as in the table above.", "",
         f"| Run | seed Hit@5 | seed Hit@10 | seed MRR@10 | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2 F1 (paired) |",
         "|---|---|---|---|---|---|---|---|"]
    for sk in ("B", "open"):
        c = comp[sk]
        for arm in ("dense", "q1s"):
            m, r = rows[sk]["retm"][arm], rows[sk]["resp"][arm]
            pr = c["pair_b"] if arm == "dense" else c["pair_m"]
            L.append(f"| {NM[(sk, arm)]} | {m['h5']:.3f} | {m['h10']:.3f} | {m['rr']:.3f} | {r['s']:.3f} | {r['n']:.3f} | {r['l']:.3f} | "
                     f"{pr:.3f} (n = {c['n_pair']}) |")
    hp = {sk: next(t for t in tests if t["set"] == sk and t["lab"] == "ROUGE-2 F1")["holm"] for sk in comp}
    L += ["", "Paired ROUGE-2, dense+Q1-SPLADE RRF − dense: "
          + "; ".join(f"{'Setting B' if sk == 'B' else 'open'} {100 * (c['pair_m'] - c['pair_b']):+.1f} points "
                      f"({c['m_higher']} / {c['b_higher']} questions higher; Wilcoxon p = {c['p']:.3f}; Holm p = {hp[sk]:.3f} in the 14-test family)"
                      for sk, c in comp.items()) + ".",
          f"- Check: skip-rule ROUGE-2 in rouge2_paired_open.json = the table above, and its Wilcoxon p = the 14-test family's "
          f"(the test was already on the paired questions): {'yes' if all(ok) else 'NO'}. So only the reported means change; "
          "p and Holm p are unchanged.", ""]
    txt = "\n".join(L)
    print(txt)
    if not all(ok):
        sys.exit(2)
    with open(REP, "a") as f:
        f.write("\n" + txt + "\n")


if __name__ == "__main__":
    main()
