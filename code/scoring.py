import json

import numpy as np
from scipy.stats import spearmanr

import evaluate as E
from embedders import ENC_NAME
from retrievers import CONFIGS as CFG, NAME, NUM, RUNS
from stats import mcnemar, tost

PROPOSED = "minilm_bm25s"
ENCODERS = ("mxbai", "medcpt", "minilm")
DENSE = tuple(f"{e}_dense" for e in ENCODERS)
TIMED = ("bm25s", "mxbai_dense", "medcpt_dense", "minilm_dense", "minilm_bm25s")

QUALITY_COLS = ["SAcc", "LAcc", "ROUGE-2 F1", "Hit@5", "Hit@10", "MRR@10"]
QH = " | ".join(QUALITY_COLS)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def label(r):
    return f"{NUM[r]}. {NAME[r]}"


def short_name(r):
    return "BM25" if r == "bm25s" else ENC_NAME[CFG[r][0]]


def md_header(cols):
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def qc(x):
    return f"{x['s']:.3f} | {x['l']:.3f} | {x['r']:.3f} | {x['h5']:.3f} | {x['h10']:.3f} | {x['mrr']:.3f}"


def rank_marks(values, higher_better=True, decimals=3):
    shown = {k: round(v, decimals) for k, v in values.items()}
    distinct = sorted(set(shown.values()), reverse=higher_better)
    best = distinct[0]
    second = distinct[1] if len(distinct) > 1 else None
    return {
        k: "best" if v == best else "second" if v == second else ""
        for k, v in shown.items()
    }


def styled(text, mark):
    if mark == "best":
        return f"**{text}**"
    if mark == "second":
        return f"<u>{text}</u>"
    return text


def retrieval_hits(seed_list, answer_bearing, pos):
    top10 = [pos[cid] for cid, _ in seed_list][:10]
    hits = [i in answer_bearing for i in top10]
    first = next((k for k, hit in enumerate(hits, 1) if hit), None)
    return {
        "h5": int(any(hits[:5])),
        "h10": int(any(hits)),
        "mrr": 1.0 / first if first else 0.0,
    }


def score_runs(run_dir, questions, labels, corpus_ids, runs=RUNS):
    gold = {str(q["id"]): q for q in questions}
    qids = list(gold)
    seeds = json.load(open(f"{run_dir}/seeds.json"))["seeds"]
    pos = {cid: i for i, cid in enumerate(corpus_ids)}

    R = {}
    for r in runs:
        answers = json.load(open(f"{run_dir}/{r}_h0.json"))["answer"]
        if set(answers) != set(qids):
            raise SystemExit(f"{r}: the answers do not cover the questions")
        R[r] = {}
        for q in qids:
            entities, justification = E.parse_response(answers[q])
            strict, lenient, _ = E.factoid_scores(entities, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            R[r][q] = {"s": strict, "l": lenient, "r": E.rouge2(ideal, justification)}

    common = [q for q in qids if all(R[r][q]["r"] is not None for r in runs)]
    lab = [q for q in qids if labels[q]["containment_ab"]]

    qual = {}
    for r in runs:
        hits = [
            retrieval_hits(seeds[r][q], set(labels[q]["containment_ab"]), pos)
            for q in lab
        ]
        qual[r] = {
            "s": mean([R[r][q]["s"] for q in qids]),
            "l": mean([R[r][q]["l"] for q in qids]),
            "r": mean([R[r][q]["r"] for q in common]),
            **{k: mean([h[k] for h in hits]) for k in ("h5", "h10", "mrr")},
        }
    return {"R": R, "qual": qual, "qids": qids, "common": common, "lab": lab}


def table_lines(sc, LAT, TIM, COST, warmup=5):
    qual = sc["qual"]
    CE = COST["embedders"]
    bm25_min = LAT["bm25s_build"]["total_s"] / 60
    bm25_mb = LAT["bm25s_index_mb"]

    # Table 5.1
    L = [
        "### Table 5.1 — Effect of dense encoder size on seed retrieval and answer accuracy",
        "",
    ]
    L += md_header(
        [
            "Dense encoder",
            "Params ↓",
            "Corpus encoding (CPU) ↓",
            "Hit@10 ↑",
            "MRR@10 ↑",
            "SAcc ↑",
            "LAcc ↑",
        ]
    )
    for r in DENSE:
        e, x = CFG[r][0], qual[r]
        L.append(
            f"| {ENC_NAME[e]} | {CE[e]['params_m']:.1f} M | {CE[e]['enc_cpu_corpus_min_extrap']:.0f} min | "
            f"{x['h10']:.3f} | {x['mrr']:.3f} | {x['s']:.3f} | {x['l']:.3f} |"
        )

    # Figure 5.1
    runs = list(qual)
    rho, p = spearmanr([qual[r]["h10"] for r in runs], [qual[r]["s"] for r in runs])
    L += ["", "### Figure 5.1 — Hit@10 vs SAcc", ""]
    L += md_header(["Configuration", "Hit@10", "SAcc"])
    L += [f"| {label(r)} | {qual[r]['h10']:.3f} | {qual[r]['s']:.3f} |" for r in runs]
    L += ["", f"Spearman ρ = {rho:.3f}, p = {p:.3f}"]

    # Table 5.2
    L += ["", "### Table 5.2 — Dense only vs dense + BM25", ""]
    L += md_header(["Encoder", "Seed retrieval", *QUALITY_COLS])
    for e in ENCODERS:
        L.append(f"| {ENC_NAME[e]} | dense only | {qc(qual[e + '_dense'])} |")
        L.append(f"| | + BM25 (RRF) | {qc(qual[e + '_bm25s'])} |")

    L += [""] + cost_table_lines(qual, CE, LAT, bm25_min, bm25_mb)
    L += [""] + ablation_lines(qual)
    return L


def cost_table_lines(qual, CE, LAT, bm25_min, bm25_mb):
    groups = [
        ("Baselines with lexical-only retrieval", ["bm25s"]),
        ("Baselines with dense-only retrieval", list(DENSE)),
        ("Proposed hybrid retrieval", [PROPOSED]),
    ]
    ranked = list(DENSE) + [PROPOSED]

    def enc(r):
        return CFG[r][0]

    params = {r: CE[enc(r)]["params_m"] for r in ranked}
    index = {r: CE[enc(r)]["index_mb"] + (bm25_mb if CFG[r][1] else 0) for r in ranked}
    cpu_min = {r: CE[enc(r)]["enc_cpu_corpus_min_extrap"] for r in ranked}
    latency = {r: LAT["arms_ms"][r] for r in ranked}

    marks = {
        "s": rank_marks({r: qual[r]["s"] for r in ranked}),
        "l": rank_marks({r: qual[r]["l"] for r in ranked}),
        "r": rank_marks({r: qual[r]["r"] for r in ranked}),
        "h10": rank_marks({r: qual[r]["h10"] for r in ranked}),
        "mrr": rank_marks({r: qual[r]["mrr"] for r in ranked}),
        "params": rank_marks(params, higher_better=False, decimals=1),
        "index": rank_marks(index, higher_better=False, decimals=0),
        "enc": rank_marks(cpu_min, higher_better=False, decimals=0),
        "lat": rank_marks(latency, higher_better=False, decimals=1),
    }

    def cells(r):
        if r == "bm25s":
            quality = [f"{qual[r][k]:.3f}" for k in ("s", "l", "r", "h10", "mrr")]
            return quality + [
                "-",
                f"{bm25_mb:.0f} MB",
                f"- / {bm25_min:.2f} min",
                f"{LAT['arms_ms'][r]:.1f} ms",
            ]
        e = enc(r)
        star = "*" if CFG[r][1] else ""
        quality = [
            styled(f"{qual[r][k]:.3f}", marks[k][r])
            for k in ("s", "l", "r", "h10", "mrr")
        ]
        return quality + [
            styled(f"{params[r]:.1f} M", marks["params"][r]),
            styled(f"{index[r]:.0f} MB", marks["index"][r]),
            styled(
                f"{CE[e]['enc_cuda_corpus_min_extrap']:.1f} / {cpu_min[r]:.0f} min{star}",
                marks["enc"][r],
            ),
            styled(f"{latency[r]:.1f} ms", marks["lat"][r]),
        ]

    cols = [
        "Seed retrieval",
        "SAcc ↑",
        "LAcc ↑",
        "ROUGE-2 F1 ↑",
        "Hit@10 ↑",
        "MRR@10 ↑",
        "Params ↓",
        "Index size ↓",
        "Corpus encoding (GPU / CPU) ↓",
        "Query latency ↓",
    ]
    L = ["### Table 5.3 — Proposed hybrid seed retrieval vs baselines", ""]
    L += md_header(cols)
    for title, rows in groups:
        L.append(f"| *{title}* |" + " |" * (len(cols) - 1))
        for r in rows:
            name = (
                f"**{ENC_NAME['minilm']} + BM25 (Ours)**"
                if r == PROPOSED
                else short_name(r)
            )
            L.append(f"| {name} | " + " | ".join(cells(r)) + " |")
    L += ["", f"\\* plus {bm25_min:.2f} min to build the BM25 index on CPU"]
    return L


def ablation_lines(qual):
    rows = [
        ("MiniLM + BM25 (full)", PROPOSED),
        ("w/o BM25 (MiniLM dense only)", "minilm_dense"),
        ("w/o dense encoder (BM25 only)", "bm25s"),
    ]
    full = qual[PROPOSED]
    L = ["### Table 5.4 — Ablation study", ""]
    L += md_header(
        [
            "Variant",
            "SAcc",
            "Δ SAcc",
            "LAcc",
            "ROUGE-2 F1",
            "Hit@10",
            "Δ Hit@10",
            "MRR@10",
        ]
    )
    for name, r in rows:
        x = qual[r]
        d_s = "—" if r == PROPOSED else f"{x['s'] - full['s']:+.3f}"
        d_h = "—" if r == PROPOSED else f"{x['h10'] - full['h10']:+.3f}"
        L.append(
            f"| {name} | {x['s']:.3f} | {d_s} | {x['l']:.3f} | {x['r']:.3f} | {x['h10']:.3f} | {d_h} | {x['mrr']:.3f} |"
        )
    return L


def strict_scores(sc):
    s = {r: {q: sc["R"][r][q]["s"] for q in sc["qids"]} for r in sc["R"]}
    for r, scores in s.items():
        if set(scores.values()) - {0, 1}:
            raise ValueError(f"{r}: strict SAcc is not 0/1, so McNemar does not apply")
    return s


def stats_lines(sc, margin=0.02):  # thesis Table 5.5: TOST margin +-0.02 (0.03 = reference)
    s = strict_scores(sc)

    def row(ref, with_tost):
        b, c, p_mc = mcnemar(s[PROPOSED], s[ref])
        dm, _, (lo, hi), p_lo, p_hi = tost(s[PROPOSED], s[ref], margin)
        mc = f"{p_mc:.3f}" + ("*" if p_mc < 0.05 else "")
        if with_tost:
            p_t = max(p_lo, p_hi)
            tt = ("<0.001" if p_t < 0.001 else f"{p_t:.3f}") + (
                "≈" if p_t < 0.05 else ""
            )
        else:
            tt = "—"
        return f"| vs {short_name(ref)} | {dm:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {b} / {c} | {mc} | {tt} |"

    table = [
        "### Table 5.5 — Statistical comparison of the proposed hybrid seed retrieval with baselines",
        "",
    ]
    table += md_header(
        ["Ours vs baseline", "Δ SAcc", "90% CI", "b / c", "p McNemar", "p TOST"]
    )
    table.append("| *Comparison with single-channel baselines* | | | | | |")
    table += [row(r, with_tost=False) for r in ("minilm_dense", "bm25s")]
    table.append(
        f"| *Equivalence with larger dense encoders (margin ±{margin:.2f})* | | | | | |"
    )
    table += [row(r, with_tost=True) for r in ("mxbai_dense", "medcpt_dense")]
    return table, []


def block_in(block, text):
    lines, b = text.split("\n"), list(block)
    return any(lines[i : i + len(b)] == b for i in range(len(lines) - len(b) + 1))
