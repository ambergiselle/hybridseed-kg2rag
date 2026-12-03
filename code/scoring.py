"""Scores, the Chapter 5 tables and the statistics of an open-retrieval test run (CPU only).

Inputs in the run folder: <run>_h0.json (answers of each configuration), seeds.json (seeds and shared pools),
latency.json and timing.json (cost study); plus the questions, the test labels and cost.json (corpus.py paths).

Metrics: strict SAcc and LAcc over all questions; ROUGE-2 F1 over the questions where every configuration has a
justification; Hit@5 / Hit@10 / MRR@10 of the top-10 seeds over the questions with >= 1 containment answer-bearing
passage. Statistics on strict SAcc: McNemar (exact, two-sided) and TOST (+-3 points); see stats.py.
"""

import json

import numpy as np

import evaluate as E
from embedders import ENC_NAME
from retrievers import CONFIGS as CFG, NAME, NUM, RUNS
from stats import mcnemar, tost

TIMED = ("bm25s", "mxbai_dense", "medcpt_dense", "minilm_dense", "minilm_bm25s")  # configurations 1, 2, 4, 6, 7
QH = "SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10"


def score_runs(run_dir, questions, labels, corpus_ids, runs=RUNS):
    """Per-question scores and the quality columns of every configuration."""
    gold = {str(q["id"]): q for q in questions}
    qids = list(gold)
    seeds = json.load(open(f"{run_dir}/seeds.json"))["seeds"]
    pos = {c: i for i, c in enumerate(corpus_ids)}
    R = {}
    for r in runs:
        ans = json.load(open(f"{run_dir}/{r}_h0.json"))["answer"]
        if set(ans) != set(qids):
            raise SystemExit(f"{r}: the answers do not cover the questions")
        o = {}
        for q in qids:
            ents, just = E.parse_response(ans[q])
            s_, l_, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            o[q] = dict(s=s_, l=l_, r=E.rouge2(E.ideal_answer_text(gold[q].get("ideal_answer")), just))
        R[r] = o
    common = [q for q in qids if all(R[r][q]["r"] is not None for r in runs)]
    lab = [q for q in qids if labels[q]["containment_ab"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")

    def ret(r, q):
        lst, ab = [pos[c] for c, _ in seeds[r][q]], set(labels[q]["containment_ab"])
        return dict(h5=int(any(i in ab for i in lst[:5])), h10=int(any(i in ab for i in lst[:10])),
                    mrr=next((1.0 / k for k, i in enumerate(lst[:10], 1) if i in ab), 0.0))
    qual = {r: dict(s=mean([R[r][q]["s"] for q in qids]), l=mean([R[r][q]["l"] for q in qids]), r=mean([R[r][q]["r"] for q in common]),
                    **{k: mean([ret(r, q)[k] for q in lab]) for k in ("h5", "h10", "mrr")}) for r in runs}
    return dict(R=R, qual=qual, qids=qids, common=common, lab=lab)


def qc(x):
    return f"{x['s']:.3f} | {x['l']:.3f} | {x['r']:.3f} | {x['h5']:.3f} | {x['h10']:.3f} | {x['mrr']:.3f}"


def table_lines(sc, LAT, TIM, COST, warmup=5):
    """Metrics line, Tables 5.1, 5.2 and 5.3 with the cost note, as in the report."""
    qual, N = sc["qual"], len(sc["qids"])
    CE = COST["embedders"]
    bm_min = LAT["bm25s_build"]["total_s"] / 60
    params = lambda e: "0 (no learned parameters)" if e is None else f"{CE[e]['params_m']:.1f} M"
    index = lambda e, lex: " + ".join(([f"dense {CE[e]['index_mb']:.0f} MB"] if e else []) + ([f"BM25 (bm25s) {LAT['bm25s_index_mb']:.0f} MB"] if lex else []))

    def encoding(e, lex):
        bm = f"BM25 index {bm_min:.2f} min (CPU)"
        if not e:
            return f"n/a / {bm}"
        dense = f"{CE[e]['enc_cuda_corpus_min_extrap']:.1f} min / {CE[e]['enc_cpu_corpus_min_extrap']:.0f} min"
        return dense + (f"; + {bm}" if lex else "")
    L = [f"Metrics: strict SAcc and LAcc over all {N:,} questions (n = {N}); ROUGE-2 F1 (justification vs the first ideal answer) over the "
         f"**n = {len(sc['common'])}** questions where all 7 runs have a justification; Hit@5 / Hit@10 / MRR@10 of the top-10 seeds (passage level) over "
         f"the **n = {len(sc['lab'])}** questions with ≥ 1 containment answer-bearing passage (test_open's `labels_test.json`).", "",
         "### Table 5.1 — main comparison (open retrieval, test, KG2RAG mode, one shared 7-configuration pool)", "",
         f"| Configuration | {QH} | Params | Index size | Corpus encoding (GPU / CPU) | Query latency (CPU) | End-to-end time / question |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in TIMED:
        e, lex = CFG[r]
        L.append(f"| {NUM[r]}. {NAME[r]} | {qc(qual[r])} | {params(e)} | {index(e, lex)} | {encoding(e, lex)} | {LAT['arms_ms'][r]:.1f} ms | "
                 f"{TIM['timing'][r]['mean_s']:.2f} s |")
    L += ["", f"Cost columns: Params, dense index size (46,242-passage open corpus, float32 N × d × 4) and dense corpus encoding time reused from "
          f"the earlier cost measurement as in test_open7 (`output/bioasq/embedders/answers/cost.json`, commit {COST['meta']['commit']}; GPU = "
          f"{COST['meta']['gpu']}; **CPU encoding time extrapolated** from a 200-passage sample; MedCPT parameters = query + article encoders). "
          f"BM25 (bm25s) index = sparse score matrix (data + indices + indptr); its build time (corpus tokenisation + indexing, CPU, mean of 3) "
          f"was measured in this run (`latency.json`): {LAT['bm25s_build']['mean']['tokenise_s']:.1f} s + {LAT['bm25s_build']['mean']['index_s']:.1f} s. "
          f"Query latency = mean per query, batch size 1, CPU, {LAT['meta']['n_queries']} questions, {LAT['meta']['torch_threads']} torch threads: "
          "query encoding + dense search + top-10, and for BM25 tokenisation + bm25s scoring (+ RRF) + top-10. End-to-end = timing study, mean over "
          f"{TIM['timing'][TIMED[0]]['n']} questions one at a time after {warmup} warm-up (`timing.json`): live corpus retrieval (query encoding on the GPU), "
          "shared pool, KG expansion, GraphFilter + reranker, one vLLM call; one configuration's models loaded at a time.", "",
          "### Table 5.2 — dense encoders (dense only)", "",
          f"| Encoder | Params | {QH} |", "|---|---|---|---|---|---|---|---|"]
    for r in ("mxbai_dense", "medcpt_dense", "minilm_dense"):
        L.append(f"| {NUM[r]}. {NAME[r]} | {params(CFG[r][0])} | {qc(qual[r])} |")
    L += ["", "### Table 5.3 — dense only vs + BM25 (bm25s) RRF, per encoder", "",
          f"| Encoder | Retrieval | {QH} |", "|---|---|---|---|---|---|---|---|"]
    for e in ("mxbai", "medcpt", "minilm"):
        L.append(f"| {ENC_NAME[e]} | {NUM[e + '_dense']}. dense only | {qc(qual[e + '_dense'])} |")
        L.append(f"| | {NUM[e + '_bm25s']}. + BM25 (bm25s) RRF | {qc(qual[e + '_bm25s'])} |")
    return L


def stats_lines(sc):
    """The pre-declared comparisons (primary, secondary, exploratory) and the post-hoc ones, as in the stats file."""
    R, qual = sc["R"], sc["qual"]
    s = {r: {q: R[r][q]["s"] for q in sc["qids"]} for r in R}
    TH = ["| Comparison | Δ strict SAcc (points) | arm-only / reference-only | McNemar p |", "|---|---|---|---|"]

    def mrow(arm, ref):
        ao, ro, p = mcnemar(s[arm], s[ref])
        return f"| {NUM[arm]}. {NAME[arm]} vs {NUM[ref]}. {NAME[ref]} | {100 * (qual[arm]['s'] - qual[ref]['s']):+.1f} | {ao} / {ro} | {p:.4f} |"
    dm, se, ci, p_lo, p_hi = tost(s["minilm_bm25s"], s["mxbai_dense"])
    L = ["### Primary: 7. MiniLM + BM25 (bm25s) RRF vs 2. mxbai dense only", "",
         "TOST equivalence, margin ±3 points strict SAcc (paired per-question differences, two one-sided paired t-tests, α = 0.05):", "",
         f"- mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points",
         f"- p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; TOST p = {max(p_lo, p_hi):.4f} → "
         f"{'equivalent within ±3 points' if max(p_lo, p_hi) < 0.05 else 'equivalence NOT shown within ±3 points'}", "", *TH,
         mrow("minilm_bm25s", "mxbai_dense"), "",
         "### Secondary: 7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only", "", *TH, mrow("minilm_bm25s", "minilm_dense"), "",
         "### Exploratory (not corrected for multiplicity)", "", *TH,
         mrow("minilm_bm25s", "bm25s"), mrow("mxbai_bm25s", "mxbai_dense"), mrow("medcpt_bm25s", "medcpt_dense")]
    P = ["| Comparison | Δ strict SAcc (points) | reference correct only / 7 correct only | McNemar p |", "|---|---|---|---|"]
    tl = []
    for ref in ("mxbai_bm25s", "medcpt_bm25s"):
        ao, ro, p = mcnemar(s["minilm_bm25s"], s[ref])
        dpt = 100 * (np.mean(list(s["minilm_bm25s"].values())) - np.mean(list(s[ref].values())))
        P.append(f"| 7. MiniLM + BM25 (bm25s) RRF vs {NUM[ref]}. {NAME[ref]} | {dpt:+.1f} | {ro} / {ao} | {p:.4f} |")
        dm, se, ci, p_lo, p_hi = tost(s["minilm_bm25s"], s[ref])
        tl.append(f"- **7 vs {NUM[ref]}** ({NAME[ref]}): mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI "
                  f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points; p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; "
                  f"TOST p = {max(p_lo, p_hi):.4f} → "
                  f"{'equivalent within ±3 points' if max(p_lo, p_hi) < 0.05 else 'equivalence NOT shown within ±3 points'}")
    P += ["", "TOST equivalence, margin ±3 points strict SAcc:", "", *tl]
    return L, P


def block_in(block, text):
    """True if the lines of `block` occur as consecutive lines of `text`."""
    lines, b = text.split("\n"), [l for l in block]
    return any(lines[i:i + len(b)] == b for i in range(len(lines) - len(b) + 1))
