"""Figure 5.2: computational cost (CPU corpus encoding time) vs answer accuracy (strict SAcc), 7 configurations.

CPU only, a second. Reads the stored outputs of the thesis run (read only; nothing in them is written):
  output/bioasq/test_open_bm25s/scores.json    "quality": {<run>: {"s": strict SAcc, ...}}
  output/bioasq/embedders/answers/cost.json    "embedders": {<enc>: {"enc_cpu_corpus_min_extrap": min, ...}}
  output/bioasq/test_open_bm25s/latency.json   "bm25s_build": {"total_s": s}  (tokenisation + indexing, mean of 3)
(root = KG2RAG_ROOT or this checkout, as code/corpus.py). These are the values of the cost-effectiveness table.
Cost per configuration: dense only = dense CPU encoding time; BM25 only = bm25s build time;
hybrid = dense CPU encoding time + bm25s build time.

    python scripts/fig5_2_cost_vs_sacc.py                                    # -> figures/fig5_2_cost_vs_sacc.{png,pdf}
    python scripts/fig5_2_cost_vs_sacc.py --scores … --cost … --latency … --out_dir figures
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
NAME = "fig5_2_cost_vs_sacc"

# run key in scores.json -> (label, group, label offset in points)
CONFIGS = {
    "mxbai_dense": ("mxbai", "dense", (7, -4)),
    "medcpt_dense": ("MedCPT", "dense", (-7, -11)),
    "minilm_dense": ("MiniLM", "dense", (7, -4)),
    "bm25s": ("BM25", "lexical", (7, -4)),
    "mxbai_bm25s": ("mxbai + BM25", "hybrid", (-7, 5)),
    "medcpt_bm25s": ("MedCPT + BM25", "hybrid", (-6, 6)),
    "minilm_bm25s": ("MiniLM + BM25 (Ours)", "ours", (-8, 6)),
}

# run key -> (dense encoder in cost.json or None, uses bm25s)
PARTS = {
    "mxbai_dense": ("mxbai", False),
    "medcpt_dense": ("medcpt", False),
    "minilm_dense": ("minilm", False),
    "bm25s": (None, True),
    "mxbai_bm25s": ("mxbai", True),
    "medcpt_bm25s": ("medcpt", True),
    "minilm_bm25s": ("minilm", True),
}

# group -> (legend label, marker, colour, size)
STYLES = {
    "dense": ("Dense only", "o", "#3a6ea5", 55),
    "lexical": ("Lexical only", "s", "#7f7f7f", 55),
    "hybrid": ("Hybrid", "^", "#f28e2b", 65),
    "ours": ("Hybrid (Ours)", "*", "#d62728", 220),
}


def read_json(path, what):
    if not os.path.exists(path):
        sys.exit(
            f"{what} file not found: {path}\n(set KG2RAG_ROOT to the checkout holding the thesis run, or pass --{what})"
        )
    return json.load(open(path))


def load_sacc(path):
    qual = read_json(path, "scores").get("quality")
    if not isinstance(qual, dict):
        sys.exit(f"{path}: no 'quality' block")
    missing = [f"{CONFIGS[r][0]} ({r})" for r in CONFIGS if r not in qual or "s" not in qual[r]]
    if missing:
        sys.exit(f"{path}: SAcc missing for: {', '.join(missing)}")
    return {r: qual[r]["s"] for r in CONFIGS}


def load_cost(cost_path, latency_path):
    emb = read_json(cost_path, "cost").get("embedders", {})
    encs = sorted({e for e, _ in PARTS.values() if e})
    missing = [e for e in encs if "enc_cpu_corpus_min_extrap" not in emb.get(e, {})]
    if missing:
        sys.exit(f"{cost_path}: CPU corpus encoding time missing for: {', '.join(missing)}")
    build = read_json(latency_path, "latency").get("bm25s_build", {})
    if "total_s" not in build:
        sys.exit(f"{latency_path}: no bm25s_build.total_s")
    dense_min = {e: emb[e]["enc_cpu_corpus_min_extrap"] for e in encs}
    bm25s_min = build["total_s"] / 60
    cost = {r: (dense_min[e] if e else 0.0) + (bm25s_min if lex else 0.0) for r, (e, lex) in PARTS.items()}
    return cost, dense_min, bm25s_min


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
        "--cost",
        default=f"{ROOT}/output/bioasq/embedders/answers/cost.json",
        help="cost.json with the dense corpus encoding times",
    )
    p.add_argument(
        "--latency",
        default=f"{ROOT}/output/bioasq/test_open_bm25s/latency.json",
        help="latency.json of the run (bm25s build time)",
    )
    p.add_argument(
        "--out_dir",
        default=os.path.join(HERE, "..", "figures"),
        help="folder for the PNG and PDF",
    )
    a = p.parse_args()

    out_dir = os.path.abspath(a.out_dir)
    inputs = {os.path.dirname(os.path.abspath(f)) for f in (a.scores, a.cost, a.latency)}
    if out_dir.startswith(os.path.join(ROOT, "output") + os.sep) or out_dir in inputs:
        sys.exit(f"refusing to write figures into a run output folder: {out_dir}")

    sacc = load_sacc(a.scores)
    cost, dense_min, bm25s_min = load_cost(a.cost, a.latency)
    v = {r: (cost[r], sacc[r]) for r in CONFIGS}
    for e, m in dense_min.items():
        print(f"{e:16s} CPU corpus encoding {m:.2f} min")
    print(f"{'bm25s':16s} build (tokenise + index) {bm25s_min * 60:.2f} s = {bm25s_min:.4f} min")
    for r in CONFIGS:
        print(f"{CONFIGS[r][0]:20s} cost {v[r][0]:8.3f} min  strict SAcc {v[r][1]:.4f}")
    ratio = cost["mxbai_dense"] / cost["minilm_bm25s"]
    print(f"mxbai / ours = {cost['mxbai_dense']:.3f} / {cost['minilm_bm25s']:.3f} = {ratio:.2f}")
    print(f"(scores: {os.path.abspath(a.scores)}; cost: {os.path.abspath(a.cost)}; latency: {os.path.abspath(a.latency)})")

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

    # mxbai dense only -> ours, curved below the points
    ax.annotate(
        "",
        xy=v["minilm_bm25s"],
        xytext=v["mxbai_dense"],
        arrowprops=dict(
            arrowstyle="->",
            linestyle="--",
            color="grey",
            lw=0.8,
            connectionstyle="arc3,rad=-0.3",
            shrinkA=6,
            shrinkB=10,
        ),
        zorder=2,
    )
    mid_x = (cost["mxbai_dense"] * cost["minilm_bm25s"]) ** 0.5  # midpoint on the log axis
    ax.annotate(
        f"{ratio:.0f}× less CPU encoding time",
        (mid_x, min(sacc["mxbai_dense"], sacc["minilm_bm25s"])),
        textcoords="offset points",
        xytext=(0, -16),
        fontsize=8.5,
        color="dimgrey",
        ha="center",
        va="top",
    )
    ax.legend(loc="upper left", fontsize=9, frameon=False)

    ax.set_xscale("log")
    ax.set_xlabel("Corpus encoding time on CPU (min, log scale)")
    ax.set_ylabel("Answer accuracy (strict SAcc)")
    ax.set_title("Computational Cost vs Answer Accuracy")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(min(cost.values()) / 2.5, max(cost.values()) * 4)
    ax.set_ylim(0.46, 0.52)
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        path = os.path.join(out_dir, f"{NAME}.{ext}")
        fig.savefig(path, **kw)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
