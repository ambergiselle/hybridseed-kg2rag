"""Seed-chunk retrievers for the KG2RAG pipeline.

KG2RAG first retrieves a small set of *seed chunks*, then expands and filters
them using the knowledge graph. This module only covers that first stage, so
retrieval variants can be swapped without touching the KG expansion/filter code.

Available retrievers (select with ``--retriever``):

    dense   Dense embedding similarity only (original KG2RAG behaviour); seed score =
            min-max normalised similarity over the pool.
    bm25    Lexical BM25 only (rank_bm25 BM25Okapi, or bm25s with ``lexical="bm25s"``).
    rrf     Reciprocal Rank Fusion of the dense and BM25 rankings, k = 60
            (proposed method -- see ``RRFRetriever``).

``dense`` and ``bm25`` are ``HybridAlphaRetriever`` with alpha = 1.0 and alpha = 0.0
(min-max normalised linear fusion of the two signals).
"""

import hashlib
import re
from typing import List

from llama_index.core.retrievers import BaseRetriever, VectorIndexRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from rank_bm25 import BM25Okapi

RETRIEVER_CHOICES = ("dense", "bm25", "rrf")
LEXICAL_CHOICES = ("rank_bm25", "bm25s")  # lexical scorer; "rank_bm25" (BM25Okapi) is the default and unchanged


class BM25sScorer:
    """Optional lexical scorer (``lexical="bm25s"``): bm25s, method "robertson", k1 = 1.5, b = 0.75, over the same
    ``tokenize`` tokens as BM25Okapi. Robertson IDF and tf normalisation as BM25Okapi, but terms in more than half of
    the indexed documents get IDF 0 (BM25Okapi: epsilon x mean IDF) and there is no (k1 + 1) factor; float32 scores.
    ``get_scores`` returns one score per indexed document (query tokens outside the vocabulary score 0, as in BM25Okapi)."""

    def __init__(self, corpus_tokens, k1: float = 1.5, b: float = 0.75):
        import bm25s

        self.n = len(corpus_tokens)
        self.model = bm25s.BM25(k1=k1, b=b, method="robertson")
        self.model.index(corpus_tokens, show_progress=False)

    def get_scores(self, query_tokens):
        known = [t for t in query_tokens if t in self.model.vocab_dict]
        if not known:
            return [0.0] * self.n
        return [float(x) for x in self.model.get_scores(known)]


def tokenize(text: str) -> List[str]:
    """Lower-cased word tokens, used for BM25 indexing and querying."""
    return re.findall(r"\w+", text.lower())


def min_max_normalize(scores) -> List[float]:
    scores = list(scores)
    if not scores:
        return scores
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def scores_to_ranks(scores) -> List[int]:
    """1-based "min" (competition) ranks, highest score -> rank 1.

    Tied scores share the smallest rank of their group, so the result never
    depends on pool position: [5, 0, 0, 0] -> [1, 2, 2, 2].
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranks = [0] * len(scores)
    for pos, i in enumerate(order):
        if pos > 0 and scores[i] == scores[order[pos - 1]]:
            ranks[i] = ranks[order[pos - 1]]
        else:
            ranks[i] = pos + 1
    return ranks


def tie_break_key(qid, chunk_id: str) -> str:
    """Deterministic per-question tie-breaker, independent of pool order and gold status."""
    return hashlib.md5(f"{qid}{chunk_id}".encode("utf-8")).hexdigest()


def dedup_chunks(doc_chunks: List[TextNode]) -> List[TextNode]:
    """Drop repeated chunk IDs (same doc + same snippet text), keeping the first occurrence."""
    seen, unique = set(), []
    for node in doc_chunks:
        if node.id_ not in seen:
            seen.add(node.id_)
            unique.append(node)
    return unique


class _DenseAndBM25Base(BaseRetriever):
    """Holds a dense retriever and a BM25 index over the same candidate chunks.

    The pool is de-duplicated by chunk ID here (retrieval step only), so every
    retriever ranks the same set of unique chunks. ``qid`` seeds the tie-breaker.
    """

    def __init__(self, index, doc_chunks: List[TextNode], top_k: int, qid="", lexical: str = "rank_bm25"):
        self.doc_chunks = dedup_chunks(doc_chunks)
        self.top_k = top_k
        self.qid = qid
        # Score every candidate so both signals cover the full pool.
        self.dense_retriever = VectorIndexRetriever(
            index=index, similarity_top_k=len(self.doc_chunks)
        )
        if lexical == "rank_bm25":
            self.bm25 = BM25Okapi([tokenize(node.text) for node in self.doc_chunks])
        elif lexical == "bm25s":
            self.bm25 = BM25sScorer([tokenize(node.text) for node in self.doc_chunks])
        else:
            raise ValueError(f"Unknown lexical scorer: {lexical}. Choose from {LEXICAL_CHOICES}.")
        super().__init__()

    def dense_scores(self, query_str: str) -> List[float]:
        """Dense similarity for each chunk, aligned with ``self.doc_chunks``."""
        dense_nodes = self.dense_retriever.retrieve(query_str)
        by_id = {n.node.id_: n.score for n in dense_nodes}
        return [by_id.get(node.id_, 0.0) for node in self.doc_chunks]

    def bm25_scores(self, query_str: str) -> List[float]:
        """BM25 score for each chunk, aligned with ``self.doc_chunks``."""
        return list(self.bm25.get_scores(tokenize(query_str)))

    def _top_k(self, fused_scores: List[float]) -> List[NodeWithScore]:
        """Highest score first; equal scores ordered by ``tie_break_key``, never by pool position."""
        ranked = sorted(
            range(len(fused_scores)),
            key=lambda i: (
                -fused_scores[i],
                tie_break_key(self.qid, self.doc_chunks[i].id_),
            ),
        )
        return [
            NodeWithScore(node=self.doc_chunks[i], score=fused_scores[i])
            for i in ranked[: self.top_k]
        ]


class HybridAlphaRetriever(_DenseAndBM25Base):
    """score = alpha * minmax(dense) + (1 - alpha) * minmax(bm25)."""

    def __init__(self, index, doc_chunks, top_k, alpha: float, qid="", lexical: str = "rank_bm25"):
        super().__init__(index, doc_chunks, top_k, qid=qid, lexical=lexical)
        self.alpha = alpha

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        q = query_bundle.query_str
        dense = min_max_normalize(self.dense_scores(q))
        bm25 = min_max_normalize(self.bm25_scores(q))
        fused = [self.alpha * d + (1 - self.alpha) * s for d, s in zip(dense, bm25)]
        return self._top_k(fused)


class RRFRetriever(_DenseAndBM25Base):
    """Static hybrid retrieval via Reciprocal Rank Fusion (proposed method).

    For each chunk d, with rank_r(d) its 1-based rank under retriever r:

        RRF(d) = sum over r in {dense, bm25} of 1 / (k + rank_r(d))

    ``k`` is the smoothing constant (60 in Cormack et al., 2009). Ranks are "min" ranks
    (``scores_to_ranks``), so tied scores share a rank.
    """

    def __init__(self, index, doc_chunks, top_k, k: int = 60, qid="", lexical: str = "rank_bm25"):
        super().__init__(index, doc_chunks, top_k, qid=qid, lexical=lexical)
        self.k = k

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        q = query_bundle.query_str
        dense_ranks = scores_to_ranks(self.dense_scores(q))
        bm25_ranks = scores_to_ranks(self.bm25_scores(q))
        rrf = [
            1.0 / (self.k + rd) + 1.0 / (self.k + rb)
            for rd, rb in zip(dense_ranks, bm25_ranks)
        ]
        return self._top_k(rrf)


def build_retriever(
    name: str,
    index,
    doc_chunks,
    top_k: int,
    *,
    qid,
    rrf_k: int = 60,
    lexical: str = "rank_bm25",
) -> BaseRetriever:
    """``qid`` (the question ID) seeds the deterministic tie-breaker in every top-k."""
    if name == "dense":
        return HybridAlphaRetriever(index, doc_chunks, top_k, alpha=1.0, qid=qid)
    if name == "bm25":
        return HybridAlphaRetriever(index, doc_chunks, top_k, alpha=0.0, qid=qid, lexical=lexical)
    if name == "rrf":
        return RRFRetriever(index, doc_chunks, top_k, k=rrf_k, qid=qid, lexical=lexical)
    raise ValueError(f"Unknown retriever: {name}. Choose from {RETRIEVER_CHOICES}.")
