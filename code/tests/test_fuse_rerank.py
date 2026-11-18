"""Unit tests for the fuse_rerank seed retriever.

Run from code/:  python -m pytest tests/test_fuse_rerank.py -q
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pytest
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import TextNode

from retrievers import (
    RETRIEVER_CHOICES,
    FuseRerankRetriever,
    HybridAlphaRetriever,
    build_retriever,
    tie_break_key,
)

QID = "toyq"
# 8 chunks; c0 is listed twice to check de-duplication
IDS = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c0"]
DENSE = {"c0": 0.9, "c1": 0.8, "c2": 0.7, "c3": 0.1, "c4": 0.2, "c5": 0.3, "c6": 0.05, "c7": 0.0}
BM25 = {"c0": 0.0, "c1": 1.0, "c2": 0.0, "c3": 5.0, "c4": 4.0, "c5": 0.0, "c6": 0.0, "c7": 0.0}
# reranker likes c6 most, but c6 is in neither top-3, so it must never be a seed
RERANK = {"c0": -2.0, "c1": 1.5, "c2": -7.0, "c3": 3.0, "c4": 1.5, "c5": 0.0, "c6": 9.0, "c7": -1.0}


class FakeReranker:
    def __init__(self, table):
        self.table, self.calls = table, []

    def compute_score(self, pairs, normalize=False):
        self.calls.append([t for _, t in pairs])
        self.normalize = normalize
        out = [self.table[t.split()[0]] for _, t in pairs]
        if normalize:  # FlagReranker normalize=True: sigmoid of the logit
            out = [1 / (1 + math.exp(-x)) for x in out]
        return out[0] if len(out) == 1 else out


def toy(cls, top_k=3, **kw):
    Settings.embed_model = MockEmbedding(embed_dim=8)
    chunks = [TextNode(id_=i, text=f"{i} text") for i in IDS]
    r = cls(VectorStoreIndex(chunks), chunks, top_k, qid=QID, **kw)
    r.dense_scores = lambda q: [DENSE[n.id_] for n in r.doc_chunks]
    r.bm25_scores = lambda q: [BM25[n.id_] for n in r.doc_chunks]
    return r


def sig(x):
    return 1 / (1 + math.exp(-x))


def ids(nodes):
    return [n.node.id_ for n in nodes]


def test_registered():
    assert "fuse_rerank" in RETRIEVER_CHOICES
    with pytest.raises(ValueError):
        build_retriever("fuse_rerank", None, [], 3, qid=QID)  # no reranker


def test_candidates_are_union_of_dense_and_bm25_topk():
    fr = toy(FuseRerankRetriever, reranker=FakeReranker(RERANK))
    dense = ids(toy(HybridAlphaRetriever, alpha=1.0).retrieve("q"))
    bm25 = ids(toy(HybridAlphaRetriever, alpha=0.0).retrieve("q"))
    assert dense == ["c0", "c1", "c2"] and bm25 == ["c3", "c4", "c1"]
    assert [n.id_ for n in fr.candidates("q")] == ["c0", "c1", "c2", "c3", "c4"]


def test_seeds_are_reranked_union_with_md5_tie_break():
    rr = FakeReranker(RERANK)
    seeds = toy(FuseRerankRetriever, reranker=rr).retrieve("q")
    assert len(rr.calls) == 1 and sorted(rr.calls[0]) == [f"c{i} text" for i in range(5)]
    assert "c6" not in ids(seeds)  # best reranker score but not a candidate
    # c3 (3.0) first; c1 and c4 tie at 1.5 -> MD5(qid + chunk_id) order
    tied = sorted(["c1", "c4"], key=lambda c: tie_break_key(QID, c))
    assert ids(seeds) == ["c3"] + tied
    assert rr.normalize is True
    assert [n.score for n in seeds] == pytest.approx([sig(3.0), sig(1.5), sig(1.5)])  # sigmoid scores


def test_single_candidate_float_score():
    one = {k: v for k, v in RERANK.items()}
    fr = toy(FuseRerankRetriever, top_k=1, reranker=FakeReranker(one))
    fr.bm25_scores = lambda q: [DENSE[n.id_] for n in fr.doc_chunks]  # same top-1 as dense
    seeds = fr.retrieve("q")
    assert ids(seeds) == ["c0"] and seeds[0].score == pytest.approx(sig(-2.0))
