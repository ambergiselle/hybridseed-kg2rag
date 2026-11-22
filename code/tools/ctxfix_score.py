"""Score the context-window fix (fix/context-window) on Setting B dev, KG2RAG mode, PYTHONHASHSEED 0. CPU, read-only on
inputs; appends results to output/bioasq/lexical/answers/ctxfix_dev.md (written before the runs). From code/:
    CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 python tools/ctxfix_score.py
Pre-fix = q1splade_full/B_kg_{dense,q1s}_h0.json (ffc9daa); post-fix = ctxfix/B_kg_{dense,q1s}_h0.json (this branch).
Splits = "prompt repack oversize" lines in the post-fix run logs (the fix raises on a split, so a run with one fails).
Metrics as everywhere else: strict SAcc / LAcc / ROUGE-2 = evaluate.py, normalised SAcc = normalised_sacc.py; seed
Hit@5/10, MRR@10 = seeds.json (seeds unchanged by the fix; checked via seed_docs). Paired ROUGE-2 = both runs of a
comparison over the questions where both have a justification (rouge_paired.py rule). Tests: McNemar exact (strict,
normalised, LAcc, Hit@5, Hit@10), Wilcoxon (paired ROUGE-2, MRR@10); Holm over these 7 (dense vs Q1s, post-fix).
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402

M = "/media/gsk/disk4t/amber/projects/KG2RAG"
A = f"{M}/output/bioasq/lexical/answers"
PRE, POST = f"{A}/q1splade_full", f"{A}/ctxfix"
REP = f"{A}/ctxfix_dev.md"
LOGS = f"{M}/output/logs"
ARMS = ("dense", "q1s")
NM = {"dense": "dense", "q1s": "dense+Q1-SPLADE RRF"}


def main():
    from scipy.stats import binomtest, wilcoxon
    from normalised_sacc import sacc_normalised
    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/ctxfix_score.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    rep = open(REP).read()
    if "## Results" in rep:
        sys.exit("results already present; refusing")
    out = f"{POST}/ctxfix_perq.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    dev = json.load(open("../data/bioasq/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    S = json.load(open(f"{PRE}/seeds.json"))["seed_metrics"]
    F = {(w, arm): json.load(open(f"{d}/B_kg_{arm}_h0.json")) for w, d in (("pre", PRE), ("post", POST)) for arm in ARMS}
    for k, f in F.items():
        if f["meta"]["pythonhashseed"] != 0:
            sys.exit(f"{k}: not PYTHONHASHSEED 0")
    seeds_same = {arm: sum(F[("pre", arm)]["seed_docs"][q] == F[("post", arm)]["seed_docs"][q] for q in qids) for arm in ARMS}
    splits_post = {arm: open(f"{LOGS}/ctxfix_dev.B_kg_{arm}_h0.bs8.log", errors="replace").read().count("prompt repack oversize") for arm in ARMS}
    splits_pre = {arm: open(f"{LOGS}/q1splade_full_dev.B_kg_{arm}_h0.bs8.log", errors="replace").read().count("prompt repack oversize") for arm in ARMS}
    TR = {arm: json.load(open(f"{A}/pipeline_audit/audit_trace_B_{arm}.json"))[f"B_{arm}"] for arm in ARMS}
    presplit = {arm: [q for q in qids if TR[arm][q]["n_calls"] > 1] for arm in ARMS}

    def per_q(pred):
        o = {}
        for q in qids:
            ents, just = E.parse_response(pred["answer"][q])
            s, l, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            r = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            o[q] = dict(s=s, n=sacc_normalised(ents, gold[q]["exact_answer"]), l=l, r=r)
        return o
    R = {k: per_q(f) for k, f in F.items()}
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    ab = [q for q in qids if "hit" in S["dense"][q]]
    ret = {arm: {"h5": {q: S[arm][q]["hit"]["5"] for q in ab}, "h10": {q: S[arm][q]["hit"]["10"] for q in ab},
                 "rr": {q: S[arm][q]["rr"] for q in ab}} for arm in ARMS}
    retm = {arm: {k: mean(list(v.values())) for k, v in ret[arm].items()} for arm in ARMS}

    def paired(a, b):  # paired ROUGE-2 means of two per-q dicts
        both = [q for q in qids if a[q]["r"] is not None and b[q]["r"] is not None]
        return mean([a[q]["r"] for q in both]), mean([b[q]["r"] for q in both]), both

    def mcn(d, m):
        ao = sum(m[q] and not d[q] for q in d)
        do = sum(d[q] and not m[q] for q in d)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)

    L = ["## Results", "",
         f"Scoring: `code/tools/ctxfix_score.py` at commit `{commit}` (branch fix/context-window). Seeds unchanged by the fix: "
         f"post-fix seed docs = pre-fix {seeds_same['dense']}/200 (dense), {seeds_same['q1s']}/200 (Q1s).", "",
         "### Prompt splits", "",
         "| Arm | splits pre-fix (run log) | splits post-fix (run log) |", "|---|---|---|"]
    for arm in ARMS:
        L.append(f"| {NM[arm]} | {splits_pre[arm]} | {splits_post[arm]} |")
    L += ["", "### Per arm, pre-fix vs post-fix", "",
          "Paired ROUGE-2 here = pre and post of the same arm over the questions where both have a justification.", "",
          "| Arm | run | seed Hit@5 | seed Hit@10 | seed MRR@10 | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2 (skip rule, n) | ROUGE-2 paired pre/post (n) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    CH = {}
    for arm in ARMS:
        pa, pb, both = paired(R[("pre", arm)], R[("post", arm)])
        for w, pr in (("pre", pa), ("post", pb)):
            x = R[(w, arm)]
            rs = [x[q]["r"] for q in qids if x[q]["r"] is not None]
            L.append(f"| {NM[arm]} | {w}-fix | {retm[arm]['h5']:.3f} | {retm[arm]['h10']:.3f} | {retm[arm]['rr']:.3f} | "
                     f"{mean([x[q]['s'] for q in qids]):.3f} | {mean([x[q]['n'] for q in qids]):.3f} | {mean([x[q]['l'] for q in qids]):.3f} | "
                     f"{mean(rs):.3f} ({len(rs)}) | {pr:.3f} ({len(both)}) |")
        changed = [q for q in qids if F[("pre", arm)]["answer"][q] != F[("post", arm)]["answer"][q]]
        sp_changed = [q for q in qids if F[("pre", arm)]["sp"][q] != F[("post", arm)]["sp"][q]]
        fl = {k: [(q, R[("pre", arm)][q][k], R[("post", arm)][q][k]) for q in qids if R[("pre", arm)][q][k] != R[("post", arm)][q][k]] for k in "snl"}
        CH[arm] = dict(changed=changed, sp_changed=sp_changed, flips=fl, presplit=presplit[arm])
    L += ["", "| Arm | answers changed | …of them pre-fix split questions | …other questions | final contexts (sp) changed | strict SAcc flips 0→1 / 1→0 | normalised 0→1 / 1→0 | LAcc 0→1 / 1→0 |",
          "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        c = CH[arm]
        f = lambda k: f"{sum(b > a for _, a, b in c['flips'][k])} / {sum(b < a for _, a, b in c['flips'][k])}"
        L.append(f"| {NM[arm]} | {len(c['changed'])} | {sum(q in c['presplit'] for q in c['changed'])} of {len(c['presplit'])} | "
                 f"{sum(q not in c['presplit'] for q in c['changed'])} | {len(c['sp_changed'])} | {f('s')} | {f('n')} | {f('l')} |")
    L += ["", "Changed questions (pre-fix split marked *): " + "; ".join(
        f"{NM[arm]}: " + (", ".join(f"{q}{'*' if q in CH[arm]['presplit'] else ''} (strict {R[('pre', arm)][q]['s']}→{R[('post', arm)][q]['s']}, "
                                    f"LAcc {R[('pre', arm)][q]['l']}→{R[('post', arm)][q]['l']})" for q in CH[arm]["changed"]) or "none")
        for arm in ARMS) + ".", ""]

    # dense vs Q1s, post-fix
    d, m = R[("post", "dense")], R[("post", "q1s")]
    T = []
    for key, lab in (("s", "strict SAcc"), ("n", "normalised SAcc"), ("l", "LAcc")):
        ao, do, p = mcn({q: d[q][key] for q in qids}, {q: m[q][key] for q in qids})
        T.append(dict(lab=lab, d=100 * (mean([m[q][key] for q in qids]) - mean([d[q][key] for q in qids])), ao=ao, do=do, test="McNemar exact (200 q)", p=p))
    pd_, pm_, both = paired(d, m)
    diff = [m[q]["r"] - d[q]["r"] for q in both]
    T.append(dict(lab="ROUGE-2 F1 (paired)", d=100 * (pm_ - pd_), ao=sum(x > 0 for x in diff), do=sum(x < 0 for x in diff),
                  test=f"Wilcoxon ({len(both)} pairs)", p=float(wilcoxon(diff).pvalue) if any(diff) else 1.0))
    for key, lab in (("h5", "seed Hit@5"), ("h10", "seed Hit@10")):
        ao, do, p = mcn(ret["dense"][key], ret["q1s"][key])
        T.append(dict(lab=lab, d=100 * (retm["q1s"][key] - retm["dense"][key]), ao=ao, do=do, test=f"McNemar exact ({len(ab)} q)", p=p))
    rd = [ret["q1s"]["rr"][q] - ret["dense"]["rr"][q] for q in ab]
    T.append(dict(lab="seed MRR@10", d=100 * (retm["q1s"]["rr"] - retm["dense"]["rr"]), ao=sum(x > 0 for x in rd), do=sum(x < 0 for x in rd),
                  test=f"Wilcoxon ({sum(x != 0 for x in rd)} non-zero of {len(ab)})", p=float(wilcoxon(rd).pvalue)))
    order = sorted(range(len(T)), key=lambda i: T[i]["p"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(T) - rank) * T[i]["p"]))
        T[i]["holm"] = run
    L += ["### dense+Q1-SPLADE RRF vs dense, post-fix (Setting B, KG2RAG, PYTHONHASHSEED 0)", "",
          f"Paired ROUGE-2: dense {pd_:.3f} vs Q1s {pm_:.3f} over the {len(both)} questions where both have a justification. "
          "Holm over these 7 tests.", "",
          "| Metric | Δ (points) | arm-only / dense-only | test | p | Holm p (7 tests) |", "|---|---|---|---|---|---|"]
    for t in T:
        L.append(f"| {t['lab']} | {t['d']:+.1f} | {t['ao']} / {t['do']} | {t['test']} | {t['p']:.3f} | {t['holm']:.3f} |")
    pre_d, pre_m = R[("pre", "dense")], R[("pre", "q1s")]
    ao0, do0, p0 = mcn({q: pre_d[q]["s"] for q in qids}, {q: pre_m[q]["s"] for q in qids})
    L += ["", f"Pre-fix for reference (q1splade_full_dev.md): strict SAcc {mean([pre_m[q]['s'] for q in qids]):.3f} vs "
          f"{mean([pre_d[q]['s'] for q in qids]):.3f}, {ao0} / {do0}, McNemar p = {p0:.3f}.", ""]
    json.dump(dict(meta=dict(commit=commit, seeds_same=seeds_same, splits_pre=splits_pre, splits_post=splits_post),
                   perq={f"{w}_{arm}": R[(w, arm)] for w, arm in R}, changes=CH, tests=T), open(out, "x"))
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
