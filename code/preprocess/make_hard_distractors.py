"""Setting B: mine 15 hard distractors per BioASQ question from rag-mini-bioasq.

Query = question body. Two independent rankers over the whole (non-empty) corpus:
BM25 (the pipeline's tokenizer) and BAAI/bge-base-en-v1.5 (cosine, bge query
instruction) -- deliberately not the pipeline's mxbai model. Per question:
    MD5(qid) even -> 8 from BM25 + 7 from bge;  odd -> 7 from BM25 + 8 from bge.
BM25 picks are taken first; bge picks skip passages BM25 already took. If a list
runs out, the shortfall is filled from the next-ranked passages of the other list.
Ties are broken by MD5(qid + passage_id).

Leakage filter, applied to every candidate before selection (first match is
recorded as the reason):
    doc     passage is from the same PubMed doc as a gold snippet
    snippet passage contains a gold snippet's normalised text, or more than 50%
            of a gold snippet's (unique) tokens
    answer  passage contains an exact-answer string or synonym
            (normalised, matched on word boundaries)

Output has the same format as distractors_15.json: {qid: [passage_id, ...]}.
Run from code/preprocess/:
    python make_hard_distractors.py --out ../../data/bioasq/distractors_hard15.json
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # code/
from pools import gold_pmids, skip_empty_passages  # noqa: E402
from retrievers import tokenize  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "bioasq")
BGE = "BAAI/bge-base-en-v1.5"
BGE_QUERY = "Represent this sentence for searching relevant passages: "
N, DEPTH = 15, 2000  # distractors per question; ranked candidates kept per list


def md5(s):
    return hashlib.md5(str(s).encode("utf-8")).hexdigest()


def norm(s):
    """Lower-case, drop punctuation (as evaluate.normalize), collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def answer_strings(q):
    return {norm(a) for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g])} - {""}


def ranked(scores, qid, pids, depth=DEPTH):
    """Top `depth` passage indices by (-score, MD5(qid + passage_id))."""
    k = min(depth + 50, len(scores))  # slack so boundary ties are ordered by the key
    top = np.argpartition(-scores, k - 1)[:k]
    return sorted(top, key=lambda i: (-scores[i], md5(f"{qid}{pids[i]}")))[:depth]


class Leakage:
    def __init__(self, q):
        self.pmids = gold_pmids(q)
        self.snip_norm = [norm(s["text"]) for s in q["snippets"]]
        self.snip_tok = [set(tokenize(s["text"])) for s in q["snippets"]]
        self.ans = [re.compile(rf"(?<!\w){re.escape(a)}(?!\w)") for a in answer_strings(q)]

    def reasons(self, pid, text_norm, toks):
        """All filters a passage fails, in order doc, snippet, answer."""
        out = []
        if pid in self.pmids:
            out.append("doc")
        if any(s and s in text_norm for s in self.snip_norm) or any(
            st and len(st & toks) / len(st) > 0.5 for st in self.snip_tok
        ):
            out.append("snippet")
        if any(p.search(text_norm) for p in self.ans):
            out.append("answer")
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=[f"{DATA}/dev_200.json", f"{DATA}/test_1400.json"])
    p.add_argument("--reference", default=f"{DATA}/distractors_15.json",
                   help="existing distractor file: same question ids and key order")
    p.add_argument("--out", default=f"{DATA}/distractors_hard15.json")
    p.add_argument("--sources_out", help="optional JSON with the source list of each pick")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")

    from datasets import load_dataset
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    questions = {str(q["id"]): q for f in a.splits for q in json.load(open(f))}
    ref = json.load(open(a.reference))
    assert set(ref) == set(questions), "question ids differ from the reference distractor file"

    corpus = [r for r in load_dataset("rag-datasets/rag-mini-bioasq", "text-corpus")["passages"]
              if skip_empty_passages(r["passage"])]  # same corpus filter as pools.py
    pids = [r["id"] for r in corpus]
    texts = [r["passage"] for r in corpus]
    toks = [tokenize(t) for t in texts]
    tokset = [set(t) for t in toks]
    tnorm = [norm(t) for t in texts]
    print(f"corpus: {len(pids)} non-empty passages")

    bm25 = BM25Okapi(toks)
    model = SentenceTransformer(BGE, device=a.device)
    model.max_seq_length = 512
    P = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True,
                     convert_to_numpy=True)

    qids = list(ref)  # keep the reference key order
    Q = model.encode([BGE_QUERY + questions[q]["body"] for q in qids], batch_size=128,
                     normalize_embeddings=True, convert_to_numpy=True)

    out, sources = {}, {}
    first = Counter()  # removed candidates, by first failing filter (among those examined)
    anyf = Counter()   # removed candidates, every failing filter counted
    examined = removed = dedup = fills = 0
    split = Counter()
    for qi, qid in enumerate(qids):
        q = questions[qid]
        leak = Leakage(q)
        lists = {
            "bm25": ranked(np.asarray(bm25.get_scores(tokenize(q["body"]))), qid, pids),
            "bge": ranked(P @ Q[qi], qid, pids),
        }
        quota = {"bm25": 8, "bge": 7} if int(md5(qid), 16) % 2 == 0 else {"bm25": 7, "bge": 8}
        pos = {"bm25": 0, "bge": 0}
        cache = {}

        def next_valid(name, taken):
            nonlocal examined, removed, dedup
            lst = lists[name]
            while pos[name] < len(lst):
                i = lst[pos[name]]
                pos[name] += 1
                if i in taken:
                    dedup += 1
                    continue
                if i not in cache:
                    examined += 1
                    r = leak.reasons(pids[i], tnorm[i], tokset[i])
                    cache[i] = r
                    if r:
                        removed += 1
                        first[r[0]] += 1
                        anyf.update(r)
                if not cache[i]:
                    return i
            return None

        picks, src = [], []
        taken = set()
        for name in ("bm25", "bge"):
            other = "bge" if name == "bm25" else "bm25"
            for _ in range(quota[name]):
                i = next_valid(name, taken)
                s = name
                if i is None:  # list exhausted: fill from the other list
                    i, s = next_valid(other, taken), other
                    fills += 1
                assert i is not None, f"{qid}: both lists exhausted"
                taken.add(i)
                picks.append(pids[i])
                src.append(s)
                split[s] += 1
        assert len(set(picks)) == N
        out[qid] = picks
        sources[qid] = src

    with open(a.out, "w") as f:
        json.dump(out, f)
    if a.sources_out:
        with open(a.sources_out, "w") as f:
            json.dump(sources, f)

    tot = sum(split.values())
    print(f"saved {len(out)} questions x {N} to {a.out}")
    print(f"split: bm25 {split['bm25']} ({split['bm25'] / tot:.1%}), bge {split['bge']} ({split['bge'] / tot:.1%}); "
          f"fills from the other list: {fills}; bge candidates skipped as already taken by BM25: {dedup}")
    print(f"candidates examined: {examined}, removed by the leakage filter: {removed} ({removed / max(examined, 1):.1%})")
    print("removed, by first failing filter: " + ", ".join(f"{k} {first[k]}" for k in ("doc", "snippet", "answer")))
    print("failing each filter (a candidate can fail several): " + ", ".join(f"{k} {anyf[k]}" for k in ("doc", "snippet", "answer")))


if __name__ == "__main__":
    main()
