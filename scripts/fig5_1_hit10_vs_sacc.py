"""Figure 5.1: seed retrieval quality (Hit@10) vs answer accuracy (strict SAcc), Spearman correlation, 7 configurations.

CPU only, a second. Reads the stored scores of the thesis run (read only; nothing in it is written):
  output/bioasq/test_open_bm25s/scores.json   "quality": {<run>: {"h10": Hit@10, "s": strict SAcc, ...}}
(root = KG2RAG_ROOT or this checkout, as code/corpus.py). These are the values of Tables 5.1 and 5.3:
Hit@10 over the n = 1102 questions with an answer-bearing passage, strict SAcc over all 1,400.

    python scripts/fig5_1_hit10_vs_sacc.py                                   # -> figures/fig5_1_hit10_vs_sacc.{png,pdf}
    python scripts/fig5_1_hit10_vs_sacc.py --scores /path/to/scores.json --out_dir figures
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("KG2RAG_ROOT") or os.path.join(HERE, ".."))
NAME = "fig5_1_hit10_vs_sacc"
PROPOSED = "minilm_bm25s"

# run key in scores.json -> label; (dx, dy) label offset in points, chosen so the close points do not collide
CONFIGS = {
    "mxbai_dense": ("mxbai", (6, -12)),
    "medcpt_dense": ("MedCPT", (7, -3)),
    "minilm_dense": ("MiniLM", (7, -3)),
    "mxbai_bm25s": ("mxbai + BM25", (-8, 6)),
    "medcpt_bm25s": ("MedCPT + BM25", (7, -3)),
    "minilm_bm25s": ("MiniLM + BM25 (bm25s)", (-10, 7)),
    "bm25s": ("BM25 only", (7, -3)),
}


def load(path):
    if not os.path.exists(path):
        sys.exit(f"scores file not found: {path}\n(set KG2RAG_ROOT to the checkout holding the thesis run, or pass --scores)")
    qual = json.load(open(path)).get("quality")
    if not isinstance(qual, dict):
        sys.exit(f"{path}: no 'quality' block")
    missing = [f"{CONFIGS[r][0]} ({r})" for r in CONFIGS if r not in qual or not {"h10", "s"} <= set(qual[r])]
    if missing:
        sys.exit(f"{path}: Hit@10 / strict SAcc missing for: {', '.join(missing)}")
    return {r: (qual[r]["h10"], qual[r]["s"]) for r in CONFIGS}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default=f"{ROOT}/output/bioasq/test_open_bm25s/scores.json", help="scores.json of the run")
    p.add_argument("--out_dir", default=os.path.join(HERE, "..", "figures"), help="folder for the PNG and PDF")
    a = p.parse_args()

    out_dir = os.path.abspath(a.out_dir)
    if out_dir.startswith(os.path.join(ROOT, "output") + os.sep) or out_dir == os.path.dirname(os.path.abspath(a.scores)):
        sys.exit(f"refusing to write figures into a run output folder: {out_dir}")

    v = load(a.scores)
    xs, ys = [v[r][0] for r in CONFIGS], [v[r][1] for r in CONFIGS]
    rho, pval = spearmanr(xs, ys)
    n = len(xs)
    for r in CONFIGS:
        print(f"{CONFIGS[r][0]:24s} Hit@10 {v[r][0]:.4f}  strict SAcc {v[r][1]:.4f}")
    print(f"Spearman rho = {rho:.4f}, p = {pval:.4f}, n = {n}  (scores: {os.path.abspath(a.scores)})")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.grid(True, color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)
    for r, (label, (dx, dy)) in CONFIGS.items():
        x, y = v[r]
        if r == PROPOSED:
            ax.scatter(x, y, marker="*", s=260, color="#d62728", edgecolor="white", linewidth=0.8, zorder=4)
        else:
            ax.scatter(x, y, marker="o", s=55, color="#4c6a92", edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                    ha="right" if dx < 0 else "left", color="0.15",
                    fontweight="bold" if r == PROPOSED else "normal")
    ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f} (p = {pval:.2f}, n = {n})", transform=ax.transAxes, ha="left", va="top",
            fontsize=9.5, bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="0.6"))
    ax.set_xlabel("Seed retrieval quality (Hit@10)")
    ax.set_ylabel("Answer accuracy (strict SAcc)")
    ax.set_title("Seed Retrieval Quality vs Answer Accuracy")
    ax.margins(y=0.22)
    ax.set_xlim(min(xs) - 0.012, max(xs) + 0.024)  # room on the right for the labels of the rightmost points
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        path = os.path.join(out_dir, f"{NAME}.{ext}")
        fig.savefig(path, **kw)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
