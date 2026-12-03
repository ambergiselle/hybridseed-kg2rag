"""Build the open corpus and the passage labels (CPU, a few minutes).

    cd code && python preprocess/build_open_corpus.py [--out_dir ../output/bioasq/open]

Needs data/bioasq/dev_200.json and test_1400.json (preprocess/make_splits.py) and the rag-mini-bioasq corpus, which
`datasets` downloads into the Hugging Face cache. Writes into --out_dir:
  corpus.jsonl       46,242 passages (rules in corpus.py); first line {"stats": ...}
  labels_dev.json    strict / containment / same-article labels of the 200 dev questions (+ answer-bearing subsets)
  labels_test.json   the same for the 1,400 test questions (Hit@k and MRR@10 use containment_ab)
Existing files are never overwritten. Next: preprocess/encode_corpus.py (GPU) for the dense embeddings.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import corpus as C  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=C.OPEN)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    paths = {k: f"{a.out_dir}/{k}" for k in ("corpus.jsonl", "labels_dev.json", "labels_test.json")}
    for k, v in paths.items():
        if os.path.exists(v):
            sys.exit(f"{v} exists; refusing to overwrite")
    from datasets import load_dataset

    dev, test = C.load_questions("dev"), C.load_questions("test")
    rows = load_dataset(C.RAGMINI, "text-corpus")["passages"]
    corpus, stats = C.build_corpus(dev + test, rows)  # gold snippets of dev first, then test
    C.write_corpus(corpus, stats, paths["corpus.jsonl"])
    print("corpus:", stats)
    for split, qs in (("dev", dev), ("test", test)):
        labels, short = C.build_labels(qs, corpus)
        n_ab = sum(bool(v["containment_ab"]) for v in labels.values())
        with open(paths[f"labels_{split}.json"], "x") as f:
            json.dump(dict(meta=dict(n_containment_ab=n_ab, short=short), labels=labels), f)
        print(f"labels {split}: {n_ab}/{len(qs)} questions with >= 1 containment answer-bearing passage")


if __name__ == "__main__":
    main()
