"""Encode the open corpus with the three dense encoders (GPU; about 7 min mxbai, 2 min MedCPT, under 1 min MiniLM).

    cd code && python preprocess/encode_corpus.py [--encoders mxbai medcpt minilm] [--out_dir DIR]

Reads output/bioasq/open/corpus.jsonl (preprocess/build_open_corpus.py). Writes float32 matrices (one row per corpus
passage, in corpus order) to the paths in corpus.EMB_FILES, or to <out_dir>/open_<encoder>.npy with --out_dir.
Batch sizes are those of the thesis run (embedders.PASSAGE_BATCH). Existing files are never overwritten.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import corpus as C  # noqa: E402
from embedders import encoder  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoders", nargs="+", default=["mxbai", "medcpt", "minilm"], choices=["mxbai", "medcpt", "minilm"])
    p.add_argument("--out_dir", default=None)
    a = p.parse_args()
    texts = [c["text"] for c in C.load_corpus()]
    for e in a.encoders:
        out = f"{a.out_dir}/open_{e}.npy" if a.out_dir else C.EMB_FILES[e]
        if os.path.exists(out):
            print(f"{out} exists; skipped")
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        t0 = time.time()
        P = encoder(e, "cuda", articles=True).p(texts)
        with open(out, "xb") as f:
            np.save(f, P.astype(np.float32))
        print(f"{e}: {P.shape} in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
