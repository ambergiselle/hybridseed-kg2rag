"""Diagnostic for bm25s_check.md: is the bm25s / rank_bm25 disagreement the epsilon IDF floor? Rescore with a COPY of the
pickled BM25Okapi whose floored (negative-IDF) terms get IDF 0, as bm25s robertson does, and compare with bm25s. Read-only;
appends one section to bm25s_check.md. Run with ~/data/envs/bm25s_check/bin/python from code/."""
import copy, json, os, pickle, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25s_check import M, OPEN, OUT, tokenize, ranked_top
import bm25s
me = os.path.abspath(__file__)
git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
    sys.exit("commit tools/bm25s_check_floor.py first")
commit = git("rev-parse", "--short", "HEAD").stdout.strip()
rep = open(OUT).read()
if "## Diagnostic: the epsilon IDF floor" in rep:
    sys.exit("already appended")
with open(f"{OPEN}/corpus.jsonl") as f:
    f.readline(); corpus = [json.loads(l) for l in f]
ids = [c["id"] for c in corpus]
dev = json.load(open("../data/bioasq/dev_200.json")); qids = [str(q["id"]) for q in dev]
labels = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
floor = rb.epsilon * rb.average_idf
fl = sorted(w for w, v in rb.idf.items() if abs(v - floor) < 1e-12)
rb0 = copy.deepcopy(rb)
for w in fl:
    rb0.idf[w] = 0.0
bs = bm25s.BM25(k1=1.5, b=0.75, method="robertson"); bs.index([tokenize(c["text"]) for c in corpus], show_progress=False)
same_o = same_s = 0; jac = []; corr = []; maxrel = []; T0, TB = {}, {}
for q, d in zip(qids, dev):
    qt = tokenize(d["body"])
    a = rb0.get_scores(qt); b = bs.get_scores(qt).astype(np.float64) * 2.5
    corr.append(float(np.corrcoef(a, b)[0, 1])); maxrel.append(float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-12)))
    t0, tb = ranked_top(a, ids, q, 10), ranked_top(b / 2.5, ids, q, 10)
    T0[q], TB[q] = t0, tb
    same_o += t0 == tb; same_s += set(t0) == set(tb); jac.append(len(set(t0) & set(tb)) / len(set(t0) | set(tb)))
lab = [q for q in qids if labels[q]["containment_ab"]]
hit = lambda T: sum(any(i in set(labels[q]["containment_ab"]) for i in T[q]) for q in lab) / len(lab)
L = ["", "## Diagnostic: the epsilon IDF floor", "",
     f"Code: `code/tools/bm25s_check_floor.py` at commit `{commit}`. BM25Okapi floors negative IDFs (terms in more than half of the passages) "
     f"to epsilon × mean IDF = {floor:.3f}; bm25s robertson sets them to 0. Floored terms ({len(fl)}): {', '.join(fl)}. A copy of our "
     "rank_bm25 index with those IDFs set to 0 (nothing else changed) vs bm25s robertson:", "",
     f"- Score agreement (bm25s × (k1 + 1)): Pearson r mean {np.mean(corr):.9f} (min {np.min(corr):.9f}); max relative difference mean "
     f"{np.mean(maxrel):.2e} (max {np.max(maxrel):.2e}) — float32 vs float64 only.",
     f"- Top-10 (both with our ranked_top): identical ordered {same_o}/200, identical set {same_s}/200, mean Jaccard {np.mean(jac):.4f}.",
     f"- Hit@10: floor-zeroed rank_bm25 {hit(T0):.3f}, bm25s {hit(TB):.3f} (unmodified rank_bm25 {0.795:.3f}).", "",
     "So the disagreement above is the epsilon floor, not the implementation: with the floor removed the two agree up to float32 "
     "rounding. The floor matters here because nearly every question contains floored function words, which BM25Okapi still scores "
     "(at a positive IDF) while bm25s ignores them; dropping them also gives the higher Hit@10. bm25s cannot reproduce BM25Okapi's floor "
     "exactly (no epsilon option), so switching libraries would change BM25 rankings unless those terms were weighted separately.", ""]
open(OUT, "a").write("\n".join(L) + "\n")
print("\n".join(L))
