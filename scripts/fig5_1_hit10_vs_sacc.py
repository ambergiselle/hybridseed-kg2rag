"""Figure 5.1: seed retrieval quality (Hit@10) vs answer accuracy (strict SAcc), 7 configurations.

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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("KG2RAG_ROOT") or os.path.join(HERE, ".."))
NAME = "fig5_1_hit10_vs_sacc"

# run key in scores.json -> (label, group, label offset in points)
CONFIGS = {
    "mxbai_dense": ("mxbai", "dense", (5, 5)),
    "medcpt_dense": ("MedCPT", "dense", (5, 5)),
    "minilm_dense": ("MiniLM", "dense", (5, 5)),
    "bm25s": ("BM25", "lexical", (5, 5)),
    "mxbai_bm25s": ("mxbai + BM25", "hybrid", (-6, 5)),
    "medcpt_bm25s": ("MedCPT + BM25", "hybrid", (6, 5)),
    "minilm_bm25s": ("MiniLM + BM25 (Ours)", "ours", (-6, 5)),
}

# group -> (legend label, marker, colour, size)
STYLES = {
    "dense": ("Dense only", "o", "#3a6ea5", 55),
    "lexical": ("Lexical only", "s", "#7f7f7f", 55),
    "hybrid": ("Hybrid", "^", "#f28e2b", 65),
    "ours": ("Hybrid (Ours)", "*", "#d62728", 220),
}


def load(path):
    if not os.path.exists(path):
        sys.exit(
            f"scores file not found: {path}\n(set KG2RAG_ROOT to the checkout holding the thesis run, or pass --scores)"
        )
    qual = json.load(open(path)).get("quality")
    if not isinstance(qual, dict):
        sys.exit(f"{path}: no 'quality' block")
    missing = [
        f"{CONFIGS[r][0]} ({r})"
        for r in CONFIGS
        if r not in qual or not {"h10", "s"} <= set(qual[r])
    ]
    if missing:
        sys.exit(f"{path}: Hit@10 / SAcc missing for: {', '.join(missing)}")
    return {r: (qual[r]["h10"], qual[r]["s"]) for r in CONFIGS}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--scores",
        default=f"{ROOT}/output/bioasq/test_open_bm25s/scores.json",
        help="scores.json of the run",
    )
    p.add_argument(
        "--out_dir",
        default=os.path.join(HERE, "..", "figures"),
        help="folder for the PNG and PDF",
    )
    a = p.parse_args()

    out_dir = os.path.abspath(a.out_dir)
    if out_dir.startswith(
        os.path.join(ROOT, "output") + os.sep
    ) or out_dir == os.path.dirname(os.path.abspath(a.scores)):
        sys.exit(f"refusing to write figures into a run output folder: {out_dir}")

    v = load(a.scores)
    hit10, sacc = [v[r][0] for r in CONFIGS], [v[r][1] for r in CONFIGS]
    for r in CONFIGS:
        print(f"{CONFIGS[r][0]:16s} Hit@10 {v[r][0]:.4f}  strict SAcc {v[r][1]:.4f}")
    print(f"(scores: {os.path.abspath(a.scores)})")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for group, (legend, marker, colour, size) in STYLES.items():
        runs = [r for r in CONFIGS if CONFIGS[r][1] == group]
        ax.scatter(
            [v[r][0] for r in runs],
            [v[r][1] for r in runs],
            marker=marker,
            s=size,
            color=colour,
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
            label=legend,
        )
    for r, (label, group, (dx, dy)) in CONFIGS.items():
        ax.annotate(
            label,
            v[r],
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=9,
            ha="right" if dx < 0 else "left",
        )
    ax.legend(loc="upper left", fontsize=9, frameon=False)

    ax.set_xlabel("Seed retrieval quality (Hit@10)")
    ax.set_ylabel("Answer accuracy (SAcc)")
    ax.set_title("Seed Retrieval Quality vs Answer Accuracy")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(min(hit10) - 0.008, max(hit10) + 0.026)
    ax.set_ylim(0.46, 0.52)
    ax.margins(y=0.25)
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        path = os.path.join(out_dir, f"{NAME}.{ext}")
        fig.savefig(path, **kw)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
