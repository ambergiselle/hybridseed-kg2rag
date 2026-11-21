"""Leak check for the open-retrieval answer-level dev run. Run from code/ (CPU, no LLM):
    python tools/open_leak_check.py --out_dir ../output/bioasq/lexical/answers [--append]

The open corpus (tools/open_step0.py) contains every gold snippet TEXT of dev_200 and test_1400 as passages.
This check does NOT read test_1400.json: a corpus passage is
  - rag-mini       : source == "ragmini" (incl. rag-mini rows equal to a gold snippet)
  - dev gold       : source == "gold" and MD5(stripped text) equals a dev_200 gold snippet
  - non-dev gold   : source == "gold" and not a dev snippet (= a test gold snippet text, by construction)
Per arm it counts non-dev-gold passages among the 10 seed passages and among the final reader context
(`sp` of the answer file, when present), and whether any non-dev-gold passage contains the question's gold
exact answer (evaluate.normalize substring). Labels, Q1 generations, the judge and all scoring use dev only.
With --append, appends "## Leak check" to open_answer_dev.md (once).
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import evaluate as E  # noqa: E402

ARMS = ("dense", "rrf_S1", "S1", "dat_S1", "rrf_Q1s", "rrf_Q1b")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../output/bioasq/lexical/answers")
    p.add_argument("--open_dir", default="../output/bioasq/open")
    p.add_argument("--append", action="store_true")
    a = p.parse_args()
    md5 = lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()
    dev = json.load(open("../data/bioasq/dev_200.json"))
    gold = {str(q["id"]): q for q in dev}
    dev_h = {md5(s["text"].strip()) for q in dev for s in q["snippets"]}
    src = {}
    with open(f"{a.open_dir}/corpus.jsonl") as f:
        f.readline()
        for line in f:
            c = json.loads(line)
            src[c["id"]] = ("ragmini" if c["source"] == "ragmini" else "dev_gold" if md5(c["text"]) in dev_h else "nondev_gold", c["text"])
    n_cls = {k: sum(v[0] == k for v in src.values()) for k in ("ragmini", "dev_gold", "nondev_gold")}
    seeds = json.load(open(f"{a.out_dir}/open_seeds_dev.json"))["seeds"]
    rows = []
    for arm in ARMS:
        pid = lambda nid: nid.split("##")[1]
        s_nd = [sum(src[pid(i)][0] == "nondev_gold" for i, _ in seeds[arm][q]) for q in gold]
        s_ans = sum(any(src[pid(i)][0] == "nondev_gold" and any(
            E.normalize(x) and E.normalize(x) in E.normalize(src[pid(i)][1])
            for g in gold[q]["exact_answer"] for x in (g if isinstance(g, list) else [g])) for i, _ in seeds[arm][q]) for q in gold)
        ctx = None
        ap = f"{a.out_dir}/{arm}.json"
        if os.path.exists(ap):
            sp_ = json.load(open(ap))["sp"]
            c_nd = [sum(src[x[1]][0] == "nondev_gold" for x in sp_[q]) for q in gold]
            ctx = (sum(c_nd) / sum(len(sp_[q]) for q in gold), sum(v > 0 for v in c_nd))
        rows.append((arm, sum(s_nd) / (10 * len(gold)), sum(v > 0 for v in s_nd), s_ans, ctx))
    L = ["## Leak check", "",
         "Test set not read. The open corpus holds the gold snippet texts of dev and test as passages "
         f"(corpus: {n_cls['ragmini']} rag-mini, {n_cls['dev_gold']} dev gold, {n_cls['nondev_gold']} non-dev gold = test snippet texts). "
         "No test labels, answers or questions are used anywhere; labels, Q1, the judge and scoring use dev_200 only. "
         "Below: how much of each arm's input is non-dev gold text.", "",
         "| Arm | Seed passages that are non-dev gold | Questions with ≥ 1 such seed | …of which one contains the dev gold answer | Reader-context passages non-dev gold | Questions with ≥ 1 in context |",
         "|---|---|---|---|---|---|"]
    for arm, frac, nq, nans, ctx in rows:
        L.append(f"| {arm} | {100 * frac:.1f}% | {nq}/200 | {nans} | " + (f"{100 * ctx[0]:.1f}% | {ctx[1]}/200 |" if ctx else "n/a | n/a |"))
    L.append("")
    print("\n".join(L))
    if a.append:
        md = f"{a.out_dir}/open_answer_dev.md"
        if "## Leak check" in open(md).read():
            sys.exit("leak check already in the report")
        with open(md, "a") as f:
            f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
