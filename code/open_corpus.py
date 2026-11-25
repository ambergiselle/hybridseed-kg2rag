"""Open retrieval: the shared corpus, its passage labels, corpus-level ranking and KG-64 lookup.

Corpus = rag-mini-bioasq passages kept by pools.skip_empty_passages + every gold snippet of dev_200.json and
test_1400.json, de-duplicated by MD5 of the stripped text (a gold snippet equal to a rag-mini passage keeps the
rag-mini entry). IDs: ragmini_<pmid> or gold_<md5[:12]>. Built once by tools/build_open_corpus.py into
output/bioasq/open/ (corpus.jsonl, labels_dev.json, corpus_emb.npy, bm25.pkl).

Labels per question (cumulative): strict (the question's own gold snippets) c containment (+ passages that
contain a gold snippet verbatim after whitespace normalisation) c same_article; "*_ab" = the answer-bearing
subset (passage text contains an exact-answer string). The final tables use containment_ab.

Ranking: ranked_top orders by (-score, retrievers.tie_break_key(qid, passage id)), exact at the cut; RRF uses
minrank (= retrievers.scores_to_ranks, vectorised) with k = 60.

KG-64 lookup: a corpus passage maps to a pipeline node (doc_key, chunk_key) with node_of; lookup finds its
extraction record in one KG folder (KGFolder), trying the raw-snippet keys of gold passages first (raw_keys).
"""

import bisect
import hashlib
import json
import os
import re

import numpy as np

from pools import doc_key_from_url, gold_pmids, skip_empty_passages
from retrievers import tie_break_key

md5 = lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()
ws = lambda s: re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------------ corpus and labels
def build_corpus(dev, test, path):
    from datasets import load_dataset
    rows = load_dataset("rag-datasets/rag-mini-bioasq", "text-corpus")["passages"]
    n_raw = len(rows)
    corpus, by_md5 = [], {}
    for r in rows:
        if not skip_empty_passages(r["passage"]):
            continue
        t = r["passage"].strip()
        h = md5(t)
        if h in by_md5:
            continue
        by_md5[h] = len(corpus)
        corpus.append(dict(id=f"ragmini_{r['id']}", text=t, source="ragmini", pmid=int(r["id"])))
    n_rm = len(corpus)
    stats = dict(ragmini_rows=n_raw, ragmini_kept=n_rm, gold_snippets=0, gold_unique=0, gold_in_ragmini=0,
                 gold_added=0)
    gold_hashes = set()
    for q in dev + test:
        for s in q["snippets"]:
            stats["gold_snippets"] += 1
            t = s["text"].strip()
            h = md5(t)
            if h in gold_hashes:
                continue
            gold_hashes.add(h)
            stats["gold_unique"] += 1
            if h in by_md5:
                if corpus[by_md5[h]]["source"] == "ragmini":
                    stats["gold_in_ragmini"] += 1
                continue
            by_md5[h] = len(corpus)
            last = s["document"].rstrip("/").split("/")[-1]
            corpus.append(dict(id=f"gold_{h[:12]}", text=t, source="gold", pmid=int(last) if last.isdigit() else None))
            stats["gold_added"] += 1
    stats["corpus"] = len(corpus)
    with open(path, "w") as f:
        f.write(json.dumps({"stats": stats}) + "\n")
        for p in corpus:
            f.write(json.dumps(p) + "\n")
    return corpus, stats


def load_corpus(path):
    with open(path) as f:
        stats = json.loads(f.readline())["stats"]
        return [json.loads(l) for l in f], stats


def build_labels(dev, corpus):
    by_md5 = {md5(p["text"]): i for i, p in enumerate(corpus)}
    sep = "\x00"
    big = sep.join(ws(p["text"]) for p in corpus)
    starts, pos = [], 0
    for p in corpus:
        starts.append(pos)
        pos += len(ws(p["text"])) + 1
    pmid_idx = {}
    for i, p in enumerate(corpus):
        if p["source"] == "ragmini":
            pmid_idx.setdefault(p["pmid"], []).append(i)
    labels, short = {}, {"snippets_lt40": 0, "containment_from_lt40_only": 0}
    for q in dev:
        qid = str(q["id"])
        strict = {by_md5[md5(s["text"].strip())] for s in q["snippets"]}
        cont, short_hits, long_hits = set(strict), set(), set()
        for s in q["snippets"]:
            needle = ws(s["text"])
            if not needle:
                continue
            hits = set()
            j = big.find(needle)
            while j != -1:  # needle has no separator, so a match lies inside one passage
                hits.add(bisect.bisect_right(starts, j) - 1)
                j = big.find(needle, j + 1)
            if len(needle) < 40:
                short["snippets_lt40"] += 1
                short_hits |= hits
            else:
                long_hits |= hits
            cont |= hits
        short["containment_from_lt40_only"] += len(short_hits - long_hits - strict)
        same = set(cont)
        for pm in gold_pmids(q):
            same.update(pmid_idx.get(pm, []))
        answers = [a.lower() for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g])]
        ab = lambda S: sorted(i for i in S if any(a in corpus[i]["text"].lower() for a in answers))
        labels[qid] = {"strict": sorted(strict), "containment": sorted(cont), "same_article": sorted(same),
                       "strict_ab": ab(strict), "containment_ab": ab(cont), "same_article_ab": ab(same)}
    return labels, short


# ------------------------------------------------------------------ corpus-level ranking
def ranked_top(scores, ids, qid, depth):
    """Indices of the top-`depth` by (-score, tie_break_key); exact at the cut (all ties kept)."""
    scores = np.asarray(scores)
    if len(scores) > depth:
        thr = np.partition(scores, -depth)[-depth]
        cand = np.nonzero(scores >= thr)[0]
    else:
        cand = np.arange(len(scores))
    cand = sorted(cand, key=lambda i: (-scores[i], tie_break_key(qid, ids[i])))
    return [int(i) for i in cand[:depth]]


def minrank(s):
    """retrievers.scores_to_ranks (1 + number of strictly higher scores), vectorised."""
    s = np.asarray(s)
    return 1 + len(s) - np.searchsorted(np.sort(s), s, side="right")


# ------------------------------------------------------------------ KG-64 lookup for corpus passages
def md5_12(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()[:12]


def node_of(c):
    if c["source"] == "ragmini" or c.get("pmid") is None:
        return c["id"], c["id"]
    return doc_key_from_url(f"http://www.ncbi.nlm.nih.gov/pubmed/{c['pmid']}"), c["id"]


class KGFolder:
    def __init__(self, d):
        self.d, self.cache = d, {}

    def get(self, doc_key):
        if doc_key not in self.cache:
            p = f"{self.d}/{doc_key}.json"
            self.cache[doc_key] = json.load(open(p)) if os.path.exists(p) else {}
        return self.cache[doc_key]


def lookup(c, dk, folder, raw):
    """(record key, triplets) for corpus passage c in a KG folder, or None if it has no extraction record."""
    kg = folder.get(dk)
    keys = [c["id"]] if c["source"] == "ragmini" else sorted(raw.get(c["id"][5:], ())) + [c["id"][5:]]
    for k in keys:
        if k in kg:
            return k, kg[k]
    return None


def raw_keys(dev):
    raw = {}
    for q in dev:
        for s in q["snippets"]:
            raw.setdefault(md5_12(s["text"].strip()), set()).add(md5_12(s["text"]))
    return raw
