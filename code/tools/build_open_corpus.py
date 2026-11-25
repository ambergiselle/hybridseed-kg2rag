"""Build the open-retrieval corpus and its caches (once, before tools/test_open7.py and tools/dev_final.py). From code/:
    python tools/build_open_corpus.py [--root DIR] [--device cuda]

Writes, skipping every file that already exists (nothing is overwritten):
  output/bioasq/open/corpus.jsonl          46,242 passages (open_corpus.build_corpus; the gold snippet texts of dev and test
                                           are passages, test_1400.json is read for its snippet texts only)
  output/bioasq/open/labels_dev.json       strict / containment / same-article labels of the dev questions (build_labels)
  output/bioasq/open/corpus_emb.npy        mxbai passage embeddings (the pipeline's HuggingFaceEmbedding, batch 16)
  output/bioasq/open/bm25.pkl              rank_bm25 BM25Okapi over retrievers.tokenize
  output/bioasq/embedders/cache/open_{minilm,medcpt}.npy   MiniLM / MedCPT passage embeddings (embedders.encoder)
The test labels (output/bioasq/test_open/labels_test.json) are built by tools/test_open.py with the same build_labels rule.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
from open_corpus import build_corpus, build_labels, load_corpus  # noqa: E402
from retrievers import tokenize  # noqa: E402

DENSE = "mixedbread-ai/mxbai-embed-large-v1"


def stage(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.environ.get("KG2RAG_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))))
    p.add_argument("--device", default="cuda")
    p.add_argument("--embed_batch_size", type=int, default=16)
    a = p.parse_args()
    D, O, C = f"{a.root}/data/bioasq", f"{a.root}/output/bioasq/open", f"{a.root}/output/bioasq/embedders/cache"
    os.makedirs(O, exist_ok=True)
    os.makedirs(C, exist_ok=True)
    dev = json.load(open(f"{D}/dev_200.json"))

    if os.path.exists(f"{O}/corpus.jsonl"):
        corpus, cstats = load_corpus(f"{O}/corpus.jsonl")
    else:
        test_snips = [{"snippets": [{"text": s["text"], "document": s["document"]} for s in q["snippets"]]}
                      for q in json.load(open(f"{D}/test_1400.json"))]  # gold snippet texts only
        corpus, cstats = build_corpus(dev, test_snips, f"{O}/corpus.jsonl")
    stage(f"corpus: {cstats}")
    texts = [c["text"] for c in corpus]

    if not os.path.exists(f"{O}/labels_dev.json"):
        labels, short = build_labels(dev, corpus)
        json.dump({"labels": labels, "short": short}, open(f"{O}/labels_dev.json", "x"))
        stage("wrote labels_dev.json")
    if not os.path.exists(f"{O}/bm25.pkl"):
        from rank_bm25 import BM25Okapi
        pickle.dump(BM25Okapi([tokenize(t) for t in texts]), open(f"{O}/bm25.pkl", "xb"))
        stage("wrote bm25.pkl")
    if not os.path.exists(f"{O}/corpus_emb.npy"):
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        embed = HuggingFaceEmbedding(model_name=DENSE, device=a.device)  # as kg_rag_distractor.init_models
        embed.embed_batch_size = a.embed_batch_size
        np.save(f"{O}/corpus_emb.npy", np.asarray(embed.get_text_embedding_batch(texts, show_progress=True), dtype=np.float32))
        stage("wrote corpus_emb.npy")
    from embedders import encoder
    for e in ("minilm", "medcpt"):
        path = f"{C}/open_{e}.npy"
        if not os.path.exists(path):
            t0 = time.time()
            np.save(path, encoder(e, a.device).p(texts))
            stage(f"{e}: encoded the open corpus in {time.time() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    main()
