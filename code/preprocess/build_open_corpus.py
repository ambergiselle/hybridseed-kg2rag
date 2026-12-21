"""Build the open corpus and the passage labels

    cd code && python preprocess/build_open_corpus.py [--out_dir ../output/bioasq/open]

Inputs: data/bioasq/dev_200.json and test_1400.json (preprocess/make_splits.py) and the rag-mini-bioasq text corpus
at Hub revision corpus.RAGMINI_REVISION: data/ragmini_bioasq/passages.parquet if present, otherwise the Hub
(--ragmini local|hub forces one source).
Outputs:

Writes into --out_dir:
  corpus.jsonl       46,242 passages (rules in corpus.py)
  labels_dev.json    strict / containment / same-article labels of the 200 dev questions (+ answer-bearing subsets)
  labels_test.json   the same for the 1,400 test questions (Hit@k and MRR@10 use containment_ab)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import corpus as C  # noqa: E402


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out_dir", default=C.OPEN)
    p.add_argument("--ragmini", choices=("auto", "local", "hub"), default="auto",
                   help="rag-mini-bioasq source (auto: the local parquet file if present, else the Hub)")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    paths = {
        k: f"{a.out_dir}/{k}"
        for k in ("corpus.jsonl", "labels_dev.json", "labels_test.json")
    }
    for k, v in paths.items():
        if os.path.exists(v):
            sys.exit(f"{v} exists; refusing to overwrite")

    # Load inputs
    dev, test = C.load_questions("dev"), C.load_questions("test")
    rows = C.ragmini_passages(a.ragmini)
    print(f"rag-mini-bioasq: {len(rows)} rows ({a.ragmini}: {C.RAGMINI_LOCAL if a.ragmini != 'hub' and C.RAGMINI_LOCAL else 'Hub ' + C.RAGMINI_REVISION})")

    # Build corpus
    corpus, stats = C.build_corpus(
        dev + test, rows
    )  # gold snippets of dev first, then test
    C.write_corpus(corpus, stats, paths["corpus.jsonl"])
    print("corpus:", stats)

    # Build labels
    for split, qs in (("dev", dev), ("test", test)):
        labels, short = C.build_labels(qs, corpus)
        n_ab = sum(bool(v["containment_ab"]) for v in labels.values())
        with open(paths[f"labels_{split}.json"], "x") as f:
            json.dump(
                dict(meta=dict(n_containment_ab=n_ab, short=short), labels=labels), f
            )
        print(
            f"labels {split}: {n_ab}/{len(qs)} questions with >= 1 containment answer-bearing passage"
        )


if __name__ == "__main__":
    main()
