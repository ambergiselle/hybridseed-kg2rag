"""Score a set of final KG2RAG runs (CPU, no LLM): strict SAcc, LAcc, ROUGE-2 F1, seed Hit@5 / Hit@10 / MRR@10.

From code/:
    python tools/score_final.py --setting open --run_dir ../output/bioasq/test_open7 --split test
    python tools/score_final.py --setting B    --run_dir ../output/bioasq/test_final --split test
    python tools/score_final.py --setting B    --run_dir ../output/bioasq/dev_final/B --split dev
Add --check SCORES.json to compare with a saved scores.json ("quality") of test_open7 / test_final (exact equality).

Answer quality (evaluate.py): strict SAcc and LAcc over all questions; ROUGE-2 F1 of the justification vs the ideal
answer over the questions where every run has a justification. Seed retrieval over the run's seeds.json
(seeds[run][qid] = [[id, score], ...], the top-10 seeds the answer run used):
  Setting B  doc-level: answer-bearing docs (evaluate.answer_bearing_docs), seed docs by first appearance;
             questions with >= 1 answer-bearing doc.
  open       passage-level: containment answer-bearing labels of the open corpus (labels_*.json, indices into
             corpus.jsonl); questions with >= 1 such passage.
Answer files: <run_dir>/<run>_h0.json (or as given by --runs).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402

M = os.environ.get("KG2RAG_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
RUNS = ("mxbai_dense", "mxbai_bm25", "medcpt_dense", "medcpt_bm25", "minilm_dense", "minilm_bm25", "minilm_bm25s")  # table order
NAME = {"mxbai_dense": "mxbai dense only", "mxbai_bm25": "mxbai+BM25 RRF", "medcpt_dense": "MedCPT dense only",
        "medcpt_bm25": "MedCPT+BM25 RRF", "minilm_dense": "MiniLM dense only", "minilm_bm25": "MiniLM+BM25 (rank_bm25) RRF",
        "minilm_bm25s": "MiniLM+BM25 (bm25s) RRF"}
mean = lambda xs: sum(xs) / len(xs)
doc_list = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))


def answer_scores(answers, gold):
    """Per question: s = strict SAcc, l = LAcc, r = ROUGE-2 F1 (None without a justification or ideal answer)."""
    o = {}
    for q in gold:
        ents, just = E.parse_response(answers[q])
        s_, l_, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
        ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
        o[q] = dict(s=s_, l=l_, r=E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None)
    return o


def seed_metrics_B(seeds, gold):
    """Doc-level answer-bearing Hit@5 / Hit@10 / MRR (over the top-10 seed docs), as test_final's seeds stage."""
    abd = {q: E.answer_bearing_docs(gold[q]) for q in gold}
    out = {}
    for q in gold:
        if not abd[q]:
            continue
        ids = [c for c, _ in seeds[q]]
        out[q] = dict(h5=E.hit_rate_at_k(doc_list(ids[:5]), abd[q], 5), h10=E.hit_rate_at_k(doc_list(ids[:10]), abd[q], 10),
                      mrr=E.retrieval_mrr(doc_list(ids), abd[q]))
    return out


def seed_metrics_open(seeds, labels, pos):
    """Passage-level containment answer-bearing Hit@5 / Hit@10 / MRR@10, as test_open7's score stage."""
    out = {}
    for q, v in labels.items():
        ab = set(v["containment_ab"])
        if not ab or q not in seeds:
            continue
        lst = [pos[c] for c, _ in seeds[q]]
        out[q] = dict(h5=int(any(i in ab for i in lst[:5])), h10=int(any(i in ab for i in lst[:10])),
                      mrr=next((1.0 / k for k, i in enumerate(lst[:10], 1) if i in ab), 0.0))
    return out


def quality(per_answer, per_seed, runs):
    qids = list(next(iter(per_answer.values())))
    common = [q for q in qids if all(per_answer[r][q]["r"] is not None for r in runs)]
    qual = {r: dict(s=mean([per_answer[r][q]["s"] for q in qids]), l=mean([per_answer[r][q]["l"] for q in qids]),
                    r=mean([per_answer[r][q]["r"] for q in common]),
                    **{k: mean([m[k] for m in per_seed[r].values()]) for k in ("h5", "h10", "mrr")}) for r in runs}
    return qual, len(common), len(next(iter(per_seed.values())))


def score(setting, run_dir, split, runs=RUNS, seeds_path=None, labels_path=None, corpus_path=None):
    gold = {str(q["id"]): q for q in json.load(open(f"{M}/data/bioasq/{'test_1400' if split == 'test' else 'dev_200'}.json"))}
    S = json.load(open(seeds_path or f"{run_dir}/seeds.json"))["seeds"]
    per_answer, per_seed = {}, {}
    if setting == "open":
        with open(corpus_path or f"{M}/output/bioasq/open/corpus.jsonl") as f:
            f.readline()
            pos = {json.loads(l)["id"]: i for i, l in enumerate(f)}
        lp = labels_path or (f"{M}/output/bioasq/test_open/labels_test.json" if split == "test" else f"{M}/output/bioasq/open/labels_dev.json")
        labels = json.load(open(lp))["labels"]
    for r in runs:
        pred = json.load(open(f"{run_dir}/{r}_h0.json"))
        if set(pred["answer"]) != set(gold):
            sys.exit(f"{r}: question set differs from {split}")
        per_answer[r] = answer_scores(pred["answer"], gold)
        per_seed[r] = seed_metrics_open(S[r], labels, pos) if setting == "open" else seed_metrics_B(S[r], gold)
    return quality(per_answer, per_seed, runs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", choices=("open", "B"), required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--runs", nargs="+", default=list(RUNS))
    p.add_argument("--seeds", help="seeds.json (default <run_dir>/seeds.json)")
    p.add_argument("--labels", help="open labels JSON (default: test_open/labels_test.json or open/labels_dev.json)")
    p.add_argument("--check", help="saved scores.json to compare with (exact equality of every cell)")
    a = p.parse_args()
    qual, n_common, n_ab = score(a.setting, a.run_dir, a.split, a.runs, a.seeds, a.labels)
    print(f"| Run | Strict SAcc | LAcc | ROUGE-2 F1 (n = {n_common}) | Hit@5 | Hit@10 | MRR@10 (n = {n_ab}) |")
    print("|---|---|---|---|---|---|---|")
    for r in a.runs:
        x = qual[r]
        print(f"| {NAME[r]} | {x['s']:.3f} | {x['l']:.3f} | {x['r']:.3f} | {x['h5']:.3f} | {x['h10']:.3f} | {x['mrr']:.3f} |")
    if a.check:
        ref = json.load(open(a.check))
        diff = [(r, k, qual[r][k], ref["quality"][r][k]) for r in a.runs for k in ("s", "l", "r", "h5", "h10", "mrr")
                if qual[r][k] != ref["quality"][r][k]]
        same_n = ref.get("n_rouge_common") == n_common
        print(f"\ncheck vs {a.check}: {6 * len(a.runs) - len(diff)}/{6 * len(a.runs)} cells exactly equal; "
              f"ROUGE common n {n_common} vs {ref.get('n_rouge_common')} ({'same' if same_n else 'DIFFERENT'})")
        for d in diff:
            print("  DIFF", d)
        if diff or not same_n:
            sys.exit(1)


if __name__ == "__main__":
    main()
