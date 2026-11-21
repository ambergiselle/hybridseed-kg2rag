"""Secondary "normalised SAcc" next to the strict evaluate.py SAcc (evaluate.py is not changed).

Normalised SAcc = evaluate.py's SAcc (parse_response, normalize, "the top-1 entity contains a gold
synonym") with ONLY two fixed rules added:
  (1) hyphens become spaces before matching (in gold and prediction; runs of whitespace are then
      collapsed to one space so that "x - linked" and "x-linked" both become "x linked");
  (2) a gold answer of the form "X (ABC)" (trailing parenthetical) also accepts "X" or "ABC".
No other containment, no fuzzy matching, no LLM.
A question scores 1 if strict SAcc OR the two rules match, so normalised SAcc is never below strict
(rule (1) on its own can break a strict match, e.g. "csf-1r" vs gold "CSF1R"). --rules_only scores the
rules alone, as in the first report (output/bioasq/normsacc/report.md).

Run from code/ (analysis only, no GPU):
    python tools/normalised_sacc.py --out ../output/bioasq/normsacc/report_or_strict.md
    python tools/normalised_sacc.py --rules_only --out ../output/bioasq/normsacc/report.md   # first report
Re-scores every Setting B dev run (strict and normalised SAcc), McNemar exact tests vs dense seeding with
Holm correction, and checks the review labels in output/bioasq/qwen/strict_match_labels.json.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
from scipy.stats import binomtest  # noqa: E402

import evaluate as E  # noqa: E402

B = "../output/bioasq"
RUNS = {  # (mode, method, reader) -> path; Setting B dev only
    ("KG2RAG", "dense", "Llama"): f"{B}/thesis2/dev_kg_dense_hardB_entsib.json",
    ("KG2RAG", "BM25", "Llama"): f"{B}/thesis2/dev_kg_bm25_hardB_entsib.json",
    ("KG2RAG", "RRF", "Llama"): f"{B}/thesis2/dev_kg_rrf_hardB_entsib.json",
    ("KG2RAG", "fuse_rerank", "Llama"): f"{B}/fuserank/dev_hardB_fuserank_kg.json",
    ("KG2RAG", "DAT-select", "Llama"): f"{B}/datselect/dev_hardB_datselect_kg.json",
    ("KG2RAG", "dense", "Qwen"): f"{B}/qwen/dev_qwen27_hardB_dense_kg.json",
    ("Plain RAG", "dense", "Llama"): f"{B}/thesis2/dev_plain_dense_hardB.json",
    ("Plain RAG", "BM25", "Llama"): f"{B}/thesis2/dev_plain_bm25_hardB.json",
    ("Plain RAG", "RRF", "Llama"): f"{B}/thesis2/dev_plain_rrf_hardB.json",
    ("Plain RAG", "fuse_rerank", "Llama"): f"{B}/fuserank/dev_hardB_fuserank_plain.json",
    ("Plain RAG", "DAT-select", "Llama"): f"{B}/datselect/dev_hardB_datselect_plain.json",
    ("Plain RAG", "dense", "Qwen"): f"{B}/qwen/dev_qwen27_hardB_dense_plain.json",
}
PAREN = re.compile(r"^(.*\S)\s*\(([^()]*\S[^()]*)\)\s*$")


def norm2(s):
    """Rule (1): hyphens -> spaces, then evaluate.normalize, then collapse whitespace."""
    return re.sub(r"\s+", " ", E.normalize(s.replace("-", " ")))


def gold_variants(gold_groups):
    """All gold synonyms, plus X and ABC for every gold of the form 'X (ABC)' (rule 2)."""
    out = set()
    for a in (a for g in gold_groups for a in (g if isinstance(g, list) else [g])):
        out.add(a)
        m = PAREN.match(a.strip())
        if m:
            out.update([m.group(1), m.group(2)])
    return {g for g in map(norm2, out) if g}


def sacc_rules(pred_entities, gold_groups):
    gold = gold_variants(gold_groups)
    return int(bool(pred_entities) and any(g in norm2(pred_entities[0]) for g in gold))


def sacc_normalised(pred_entities, gold_groups, rules_only=False):
    r = sacc_rules(pred_entities, gold_groups)
    return r if rules_only else int(r or sacc_strict(pred_entities, gold_groups))


def sacc_strict(pred_entities, gold_groups):
    return E.factoid_scores(pred_entities, gold_groups)[0]


def mcnemar(a, b, qids):
    ao = sum(a[q] and not b[q] for q in qids)
    bo = sum(b[q] and not a[q] for q in qids)
    return ao, bo, (binomtest(min(ao, bo), ao + bo, 0.5).pvalue if ao + bo else 1.0)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=f"{B}/normsacc/report_or_strict.md")
    p.add_argument("--rules_only", action="store_true",
                   help="score the two rules alone (no OR with strict), as in the first report")
    p.add_argument("--labels", default=f"{B}/qwen/strict_match_labels.json")
    p.add_argument("--review", default=f"{B}/qwen/strict_match_review.md")
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    gold = {str(q["id"]): q for q in json.load(open("../data/bioasq/dev_200.json"))}
    qids = list(gold)
    ents = {k: {q: E.parse_response(json.load(open(v))["answer"][q])[0] for q in qids}
            for k, v in RUNS.items()}
    S = {k: {q: sacc_strict(ents[k][q], gold[q]["exact_answer"]) for q in qids} for k in RUNS}
    N = {k: {q: sacc_normalised(ents[k][q], gold[q]["exact_answer"], a.rules_only) for q in qids} for k in RUNS}
    L = ["# Strict vs normalised SAcc, all Setting B dev runs", "",
         "Strict SAcc = evaluate.py (unchanged). Normalised SAcc (secondary) = the same rule with only (1) hyphens "
         "-> spaces before matching (whitespace then collapsed) and (2) a gold \"X (ABC)\" (trailing parenthetical) "
         "also accepting \"X\" or \"ABC\" (`code/tools/normalised_sacc.py`). No other containment, no LLM. "
         + ("Scored on the two rules alone (`--rules_only`), so it can fall below strict. " if a.rules_only else
            "A question counts as correct if strict SAcc OR the two rules match, so normalised >= strict. ")
         + "Setting B dev, 200 questions, KG2RAG = KG-64 entity+siblings.", ""]

    # 1. review labels vs suggested categories
    labels = json.load(open(a.labels))
    rows = [l for l in open(a.review).read().split("## Review table")[1].split("\n## ")[0].splitlines()
            if l.startswith("| ") and not l.startswith("| qid")]
    sugg = {}
    for l in rows:
        c = [x.strip() for x in l.split("|")]
        m = re.match(r"Llama: (\w)(?: \(([^)]*)\))?; Qwen3\.8: (\w)(?: \(([^)]*)\))?", c[7])
        sugg[c[1]] = {"Llama": (m.group(1), m.group(2) or ""), "Qwen": (m.group(3), m.group(4) or "")}
    assert set(sugg) == set(labels), "label qids differ from the review table"
    dense = {"Llama": ("KG2RAG", "dense", "Llama"), "Qwen": ("KG2RAG", "dense", "Qwen")}
    L += ["## 1. Review labels vs suggested categories", "",
          f"20 reviewed questions x 2 readers = {2 * len(labels)} labels (Y = correct; N and M = not correct, M counted "
          "as not correct). Category = the string-rule suggestion from `strict_match_review.md`.", "",
          "| Suggested category | Labels | Y | N | M | Y share | Normalised SAcc = 1 | ... of which labelled Y |",
          "|---|---|---|---|---|---|---|---|"]
    items = [(q, r, sugg[q][r], labels[q][r.lower()]) for q in labels for r in ("Llama", "Qwen")]
    for c, name in (("a", "(a) light normalisation"), ("b", "(b) prediction inside longer gold"),
                    ("c", "(c) synonym / abbreviation"), ("d", "(d) none")):
        it = [x for x in items if x[2][0] == c]
        if not it:
            continue
        y = sum(x[3] == "Y" for x in it)
        nn = [x for x in it if N[dense[x[1]]][x[0]]]
        L.append(f"| {name} | {len(it)} | {y} | {sum(x[3] == 'N' for x in it)} | {sum(x[3] == 'M' for x in it)} | "
                 f"{y / len(it):.0%} | {len(nn)} | {sum(x[3] == 'Y' for x in nn)} |")
    L += ["", "Per item:", "", "| qid | Reader | Suggested | Label | Strict | Normalised | Top-1 | Gold |", "|---|---|---|---|---|---|---|---|"]
    for q, r, (c, why), lab in items:
        ga = " ; ".join(" / ".join(x) if isinstance(x, list) else x for x in gold[q]["exact_answer"])
        top = ents[dense[r]][q][0] if ents[dense[r]][q] else ""
        L.append(f"| {q} | {r} | {c}{f' ({why})' if why else ''} | {lab} | {S[dense[r]][q]} | {N[dense[r]][q]} | "
                 f"{top.replace('|', '/')} | {ga.replace('|', '/')[:120]} |")
    tp = sum(N[dense[r]][q] and lab == "Y" for q, r, _, lab in items)
    fp = sum(N[dense[r]][q] and lab != "Y" for q, r, _, lab in items)
    fn = sum((not N[dense[r]][q]) and lab == "Y" for q, r, _, lab in items)
    L += ["", f"On the 40 labelled items (all strict SAcc = 0): normalised SAcc accepts {tp + fp}, of which {tp} are "
          f"labelled Y and {fp} not; it misses {fn} of the {tp + fn} items labelled Y.", ""]

    # 2. re-scoring
    L += ["## 2. Strict and normalised SAcc per run", "",
          "| Mode | Seeding | Reader | Strict SAcc | Normalised SAcc | Δ (pts) | strict 1 → norm 0 | Run |",
          "|---|---|---|---|---|---|---|---|"]
    for k, path in RUNS.items():
        s, n = sum(S[k].values()), sum(N[k].values())
        lost = sum(S[k][q] and not N[k][q] for q in qids)
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {s / 200:.3f} | {n / 200:.3f} | {(n - s) / 2:+.1f} | {lost} | `{path}` |")

    # 3. McNemar vs dense
    tests = []
    for k in RUNS:
        if k[1] == "dense" and k[2] == "Llama":
            continue
        ref = (k[0], "dense", "Llama")
        for metric, M in (("strict", S), ("normalised", N)):
            ao, bo, pv = mcnemar(M[k], M[ref], qids)
            tests.append(dict(mode=k[0], meth=f"{k[1]} ({k[2]})", metric=metric, ao=ao, bo=bo, p=pv,
                              d=(sum(M[k].values()) - sum(M[ref].values())) / 2))
    for metric in ("strict", "normalised"):
        idx = [i for i, t in enumerate(tests) if t["metric"] == metric]
        for i, h in zip(idx, holm([tests[i]["p"] for i in idx])):
            tests[i]["holm"] = h
    n_fam = len(tests) // 2
    L += ["", "## 3. McNemar exact tests vs dense seeding (Llama reader, same mode)", "",
          f"A = method, B = dense (Llama). The Qwen rows compare the Qwen reader with the Llama reader on the same "
          f"dense contexts. Holm over the {n_fam} tests of each metric separately.", "",
          "| Mode | Method (reader) | Metric | A only | B only | Δ (pts) | p (exact) | p (Holm) |",
          "|---|---|---|---|---|---|---|---|"]
    for t in sorted(tests, key=lambda t: (t["mode"] != "KG2RAG", t["meth"], t["metric"] != "strict")):
        L.append(f"| {t['mode']} | {t['meth']} | {t['metric']} | {t['ao']} | {t['bo']} | {t['d']:+.1f} | "
                 f"{t['p']:.3f}{' *' if t['p'] < 0.05 else ''} | {t['holm']:.3f} |")

    # 4. what the rules changed
    flips = {}
    for k in RUNS:
        for q in qids:
            if N[k][q] != S[k][q]:
                top = ents[k][q][0] if ents[k][q] else ""
                flips.setdefault((q, top, S[k][q], N[k][q]), []).append(f"{'KG' if k[0] == 'KG2RAG' else 'plain'}/{k[1]}/{k[2]}")
    L += ["", "## 4. Every answer whose score changed (unique question + top-1 answer)", "",
          ("Rule (1) is applied to gold and prediction alike, so a prediction whose hyphen splits a gold written "
           "without one (e.g. \"csf-1r\" vs gold \"CSF1R\") can go from 1 to 0; such rows show `1 → 0`."
           if a.rules_only else "Normalised = strict OR the rules, so every change is 0 → 1."), "",
          "| qid | Top-1 | Gold | strict → normalised | Runs |", "|---|---|---|---|---|"]
    for (q, top, s, n), rs in sorted(flips.items()):
        ga = " ; ".join(" / ".join(x) if isinstance(x, list) else x for x in gold[q]["exact_answer"])
        L.append(f"| {q} | {top.replace('|', '/')} | {ga.replace('|', '/')[:120]} | {s} → {n} | {', '.join(rs)} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
