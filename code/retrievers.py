"""Seed retrieval for KG2RAG: picks the top-10 seed passages for each question.

7 configurations, each ranking the whole corpus:
    1. BM25 only                  5. MedCPT + BM25 (RRF)
    2. mxbai dense only           6. MiniLM dense only
    3. mxbai + BM25 (RRF)         7. MiniLM + BM25 (RRF)  <- proposed
    4. MedCPT dense only

- Dense: question embedding vs cached corpus embeddings.
- BM25: bm25s with k1 = 1.5, b = 0.75.
- RRF: 1/(60 + dense rank) + 1/(60 + BM25 rank).
- Ties are broken with an MD5 hash, so results don't depend on corpus order.
- All 7 configurations share one candidate pool per question (union of their top-20),
  so the KG steps see the same candidates and only the seeds differ.
"""

import hashlib
import re
from typing import List

import numpy as np

RRF_K = 60
TOP_K = 10
DEPTH = 20

# Configurations Evaluated
CONFIGS = {
    "bm25s": (None, True),
    "mxbai_dense": ("mxbai", False),
    "mxbai_bm25s": ("mxbai", True),
    "medcpt_dense": ("medcpt", False),
    "medcpt_bm25s": ("medcpt", True),
    "minilm_dense": ("minilm", False),
    "minilm_bm25s": ("minilm", True),
}

RUNS = tuple(CONFIGS)
NUM = {r: i + 1 for i, r in enumerate(RUNS)}
NAME = {
    "bm25s": "BM25 only (bm25s)",
    "mxbai_dense": "mxbai dense only",
    "mxbai_bm25s": "mxbai + BM25 (bm25s) RRF",
    "medcpt_dense": "MedCPT dense only",
    "medcpt_bm25s": "MedCPT + BM25 (bm25s) RRF",
    "minilm_dense": "MiniLM dense only",
    "minilm_bm25s": "MiniLM + BM25 (bm25s) RRF",
}
PROPOSED = "minilm_bm25s"
POOL_ORDER = (
    "minilm_dense",
    "mxbai_dense",
    "medcpt_dense",
    "minilm_bm25s",
    "bm25s",
    "mxbai_bm25s",
    "medcpt_bm25s",
)


def is_rrf(run):
    e, lex = CONFIGS[run]
    return e is not None and lex


# Building Blocks
def tokenize(text: str) -> List[str]:
    """Lower-cased word tokens, used for BM25 indexing and querying."""
    return re.findall(r"\w+", text.lower())


class BM25sScorer:
    """bm25s, method "robertson", k1 = 1.5, b = 0.75, over ``tokenize`` tokens (float32 scores). Terms that occur in
    more than half of the documents get IDF 0; query tokens outside the vocabulary score 0."""

    def __init__(self, corpus_tokens, k1: float = 1.5, b: float = 0.75):
        import bm25s

        self.n = len(corpus_tokens)
        self.model = bm25s.BM25(k1=k1, b=b, method="robertson")
        self.model.index(corpus_tokens, show_progress=False)

    def scores(self, query_tokens) -> np.ndarray:
        """One score per indexed document"""
        known = [w for w in query_tokens if w in self.model.vocab_dict]
        return (
            np.asarray(self.model.get_scores(known), dtype=np.float64)
            if known
            else np.zeros(self.n)
        )

    def index_mb(self) -> float:
        """Size of the sparse score matrix (data + indices + indptr) in MB."""
        sc = self.model.scores
        return (
            sum(np.asarray(sc[k]).nbytes for k in ("data", "indices", "indptr")) / 2**20
        )


def minrank(s) -> np.ndarray:
    """1-based competition ("min") ranks, highest score -> rank 1; tied scores share the smallest rank of their group:
    [5, 0, 0, 0] -> [1, 2, 2, 2]."""
    s = np.asarray(s)
    return 1 + len(s) - np.searchsorted(np.sort(s), s, side="right")


def rrf(dense, lexical, k: int = RRF_K) -> np.ndarray:
    """Reciprocal Rank Fusion of two score vectors over the same documents."""
    return 1.0 / (k + minrank(dense)) + 1.0 / (k + minrank(lexical))


def tie_break_key(qid, chunk_id: str) -> str:
    """Deterministic per-question tie-breaker, independent of corpus order and gold status."""
    return hashlib.md5(f"{qid}{chunk_id}".encode("utf-8")).hexdigest()


def ranked_top(scores, ids, qid, depth) -> List[int]:
    """Indices of the top-`depth` documents by (-score, tie_break_key); exact at the cut."""
    scores = np.asarray(scores)
    if len(scores) > depth:
        thr = np.partition(scores, -depth)[-depth]
        cand = np.nonzero(scores >= thr)[0]
    else:
        cand = np.arange(len(scores))
    cand = sorted(cand, key=lambda i: (-scores[i], tie_break_key(qid, ids[i])))
    return [int(i) for i in cand[:depth]]


def min_max_normalize(scores) -> List[float]:
    scores = list(scores)
    if not scores:
        return scores
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


# 7 Configurations
def config_scores(dense, lexical, runs=RUNS):
    """Per configuration the corpus score vector: dense scores, bm25s scores, or their RRF.
    dense: {encoder: score vector}; lexical: bm25s score vector (or None if no configuration needs it)."""
    out = {}
    for r in runs:
        e, lex = CONFIGS[r]
        out[r] = (
            dense[e] if not lex else lexical if e is None else rrf(dense[e], lexical)
        )
    return out


def seeds_and_pool(qid, scores, ids, runs=RUNS, pool_order=POOL_ORDER):
    """For one question: the shared pool (corpus ids, in ``pool_order``) and each configuration's top-10 seeds as
    [[corpus id, seed score], ...]. ``scores`` = config_scores(...) for this question; ``runs`` must cover ``pool_order``."""
    tops = {r: ranked_top(scores[r], ids, qid, DEPTH) for r in runs}
    pool = []
    for r in pool_order:
        pool += [i for i in tops[r] if i not in pool]
    seeds = {}
    for r in runs:
        sc = scores[r]
        if is_rrf(r):
            seeds[r] = [[ids[i], float(sc[i])] for i in tops[r][:TOP_K]]
        else:  # dense only and BM25 only: min-max over the shared pool
            mm = dict(zip(pool, min_max_normalize([float(sc[i]) for i in pool])))
            seeds[r] = [[ids[i], float(mm[i])] for i in tops[r][:TOP_K]]
    return [ids[i] for i in pool], seeds, tops


# Pipeline's seed retriever
def dedup_chunks(doc_chunks):
    """Drop repeated chunk IDs (same doc + same snippet text), keeping the first occurrence."""
    seen, unique = set(), []
    for node in doc_chunks:
        if node.id_ not in seen:
            seen.add(node.id_)
            unique.append(node)
    return unique


def seed_nodes(doc_chunks, items):
    """The seeds as llama_index nodes: items = [[node id 'doc_key##chunk_key', score], ...] over the pool's chunks."""
    from llama_index.core.schema import NodeWithScore

    by = {n.id_: n for n in dedup_chunks(doc_chunks)}
    return [NodeWithScore(node=by[i], score=float(s)) for i, s in items]
