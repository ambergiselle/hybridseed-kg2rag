"""Unit tests for the seed-retrieval rules (retrievers.py).

Run from code/:  python -m pytest tests -q
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retrievers import (POOL_ORDER, RUNS, BM25sScorer, config_scores, minrank, ranked_top, rrf, seeds_and_pool,  # noqa: E402
                        tie_break_key, tokenize)


def test_minrank_is_competition_rank():
    assert minrank([5, 0, 0, 0]).tolist() == [1, 2, 2, 2]
    assert minrank([0.1, 0.9, 0.5, 0.9]).tolist() == [4, 1, 3, 1]


def test_rrf_k60():
    d, lx = np.array([3.0, 2.0, 1.0]), np.array([0.0, 1.0, 2.0])
    assert np.allclose(rrf(d, lx), [1 / 61 + 1 / 63, 1 / 62 + 1 / 62, 1 / 63 + 1 / 61])


def test_ranked_top_breaks_ties_by_md5_not_position():
    ids = ["a", "b", "c", "d"]
    s = np.array([1.0, 1.0, 1.0, 0.5])
    top = ranked_top(s, ids, "q1", 3)
    assert top == sorted(range(3), key=lambda i: tie_break_key("q1", ids[i]))
    rev = ranked_top(s[[2, 1, 0, 3]], [ids[i] for i in (2, 1, 0, 3)], "q1", 3)  # reordered corpus: same documents
    assert [["c", "b", "a", "d"][i] for i in rev] == [ids[i] for i in top]


def test_bm25s_unknown_tokens_score_zero():
    bs = BM25sScorer([tokenize("brca1 breast cancer"), tokenize("tp53 apoptosis"), tokenize("cftr chloride")])
    assert bs.scores(tokenize("zzz unknown")).tolist() == [0.0, 0.0, 0.0]
    s = bs.scores(tokenize("BRCA1 cancer"))
    assert s[0] > 0 and s[1] == 0 and s[2] == 0


def test_seeds_and_pool_rules():
    rng = np.random.RandomState(0)
    n = 60
    ids = [f"p{i}" for i in range(n)]
    dense = {e: rng.rand(n) for e in ("mxbai", "medcpt", "minilm")}
    lex = rng.rand(n)
    pool, seeds, tops = seeds_and_pool("q", config_scores(dense, lex), ids)
    assert len(pool) == len(set(pool)) and set(pool) == {ids[i] for r in RUNS for i in tops[r]}
    assert pool[:20] == [ids[i] for i in tops[POOL_ORDER[0]]]  # pool order starts with MiniLM dense
    rrf_sc = rrf(dense["minilm"], lex)
    assert seeds["minilm_bm25s"] == [[ids[i], float(rrf_sc[i])] for i in tops["minilm_bm25s"][:10]]  # RRF: the RRF sum
    sc = {ids[i]: float(dense["minilm"][i]) for i in range(n)}
    lo, hi = min(sc[c] for c in pool), max(sc[c] for c in pool)
    assert [c for c, _ in seeds["minilm_dense"]] == [ids[i] for i in tops["minilm_dense"][:10]]
    assert all(abs(s - (sc[c] - lo) / (hi - lo)) < 1e-12 for c, s in seeds["minilm_dense"])  # dense: min-max over the pool
