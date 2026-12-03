"""Paths, questions, the open corpus, passage labels and the KG-64 store.

Repository root: the environment variable KG2RAG_ROOT, else this checkout. data/, model/ and output/ live there.

Open corpus (46,242 passages) = the rag-mini-bioasq passages (Hugging Face ``rag-datasets/rag-mini-bioasq``,
``text-corpus``) that are not empty / "nan" / under 5 words, plus every gold snippet of dev_200.json and test_1400.json,
de-duplicated by the MD5 of the stripped text (a gold snippet equal to a rag-mini passage keeps the rag-mini entry).
IDs: ragmini_<pmid> or gold_<md5[:12]>. File: corpus.jsonl, first line {"stats": ...}, then one passage per line.

Labels per question (cumulative: strict c containment c same-article), and an answer-bearing ("_ab") version of each =
the relevant passages that contain an exact answer (lower-cased substring). Hit@k and MRR@10 use containment_ab:
  strict        corpus passages that are one of the question's gold snippets (MD5 match)
  containment   + passages that contain a gold snippet verbatim after whitespace normalisation
  same_article  + rag-mini passages whose PubMed ID is a gold snippet's

KG-64 store: one JSON file per document, {chunk_key: [[h, r, t], ...]}, in one or more folders under data/bioasq/kgs/,
read in order (the first folder with a record for a passage wins). Node id of a passage = "doc_key##chunk_key":
rag-mini passages use their corpus id for both; gold snippets use the PubMed URL key and the corpus id.
"""

import bisect
import hashlib
import json
import os
import re

ROOT = os.path.abspath(os.environ.get("KG2RAG_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = f"{ROOT}/data/bioasq"
KGD = f"{DATA}/kgs"
MODEL = f"{ROOT}/model"
OUT = f"{ROOT}/output/bioasq"
OPEN = f"{OUT}/open"
QUESTIONS = {"dev": f"{DATA}/dev_200.json", "test": f"{DATA}/test_1400.json"}

# Where the thesis run's corpus files live (written once by preprocess/build_open_corpus.py and encode_corpus.py).
CORPUS = f"{OPEN}/corpus.jsonl"
EMB_FILES = {"mxbai": f"{OPEN}/corpus_emb.npy", "minilm": f"{OUT}/embedders/cache/open_minilm.npy",
             "medcpt": f"{OUT}/embedders/cache/open_medcpt.npy"}
# labels_test.json: build_open_corpus.py writes it next to the corpus; the thesis run read the copy in test_open/.
LABELS = {"dev": f"{OPEN}/labels_dev.json",
          "test": next((p for p in (f"{OPEN}/labels_test.json", f"{OUT}/test_open/labels_test.json") if os.path.exists(p)),
                       f"{OPEN}/labels_test.json")}
COST = f"{OUT}/embedders/answers/cost.json"  # params, index size, corpus encoding time (run_test.py --stage cost)
RERANKER = f"{MODEL}/bge-reranker-large"
# KG-64 folders in lookup order; the thesis run read the first five and wrote the last one.
KG_DIRS = [f"{KGD}/{d}" for d in ("extract_subkgs_hard", "extract_subkgs", "extract_subkgs_open", "extract_subkgs_open2",
                                  "extract_subkgs_open_test", "extract_subkgs_open_bm25s")]
RAGMINI = "rag-datasets/rag-mini-bioasq"

md5 = lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()
ws = lambda s: re.sub(r"\s+", " ", s).strip()


def md5_12(t):
    return md5(t)[:12]


def load_questions(split):
    with open(QUESTIONS[split]) as f:
        return json.load(f)


def doc_key_from_url(url):
    return url.replace("/", "_").replace(":", "_")


def gold_pmids(question):
    """The PubMed IDs of a question's gold snippets."""
    ids = set()
    for s in question["snippets"]:
        last = s["document"].rstrip("/").split("/")[-1]
        if last.isdigit():
            ids.add(int(last))
    return ids


def keep_passage(text, min_words=5):
    """False for empty / whitespace / "nan" passages and passages under min_words words."""
    t = (text or "").strip()
    return t != "" and t.lower() != "nan" and len(t.split()) >= min_words


def load_ragmini():
    """{pmid: raw passage text} of rag-mini-bioasq (from the Hugging Face cache)."""
    from datasets import load_dataset

    return {row["id"]: row["passage"] for row in load_dataset(RAGMINI, "text-corpus")["passages"]}


# ------------------------------------------------------------------ open corpus
def build_corpus(questions, ragmini_rows):
    """The open corpus from rag-mini rows ([{"id", "passage"}], in dataset order) and the gold snippets of `questions`
    (dev first, then test). Returns (passages, stats)."""
    corpus, by_md5 = [], {}
    for r in ragmini_rows:
        if not keep_passage(r["passage"]):
            continue
        t = r["passage"].strip()
        h = md5(t)
        if h in by_md5:
            continue
        by_md5[h] = len(corpus)
        corpus.append(dict(id=f"ragmini_{r['id']}", text=t, source="ragmini", pmid=int(r["id"])))
    stats = dict(ragmini_rows=len(ragmini_rows), ragmini_kept=len(corpus), gold_snippets=0, gold_unique=0, gold_in_ragmini=0,
                 gold_added=0)
    gold_hashes = set()
    for q in questions:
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
    return corpus, stats


def write_corpus(corpus, stats, path):
    with open(path, "x") as f:
        f.write(json.dumps({"stats": stats}) + "\n")
        for p in corpus:
            f.write(json.dumps(p) + "\n")


def load_corpus(path=CORPUS):
    with open(path) as f:
        f.readline()  # {"stats": ...}
        return [json.loads(l) for l in f]


def build_labels(questions, corpus):
    """Per question the strict / containment / same-article passage indices and their answer-bearing subsets."""
    by_md5 = {md5(p["text"]): i for i, p in enumerate(corpus)}
    big = "\x00".join(ws(p["text"]) for p in corpus)
    starts, pos = [], 0
    for p in corpus:
        starts.append(pos)
        pos += len(ws(p["text"])) + 1
    pmid_idx = {}
    for i, p in enumerate(corpus):
        if p["source"] == "ragmini":
            pmid_idx.setdefault(p["pmid"], []).append(i)
    labels, short = {}, {"snippets_lt40": 0, "containment_from_lt40_only": 0}
    for q in questions:
        strict = {by_md5[md5(s["text"].strip())] for s in q["snippets"]}
        cont, short_hits, long_hits = set(strict), set(), set()
        for s in q["snippets"]:
            needle = ws(s["text"])
            if not needle:
                continue
            hits = set()
            j = big.find(needle)
            while j != -1:  # the needle has no separator, so a match lies inside one passage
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
        labels[str(q["id"])] = {"strict": sorted(strict), "containment": sorted(cont), "same_article": sorted(same),
                                "strict_ab": ab(strict), "containment_ab": ab(cont), "same_article_ab": ab(same)}
    return labels, short


def load_labels(split, path=None):
    with open(path or LABELS[split]) as f:
        return json.load(f)["labels"]


# ------------------------------------------------------------------ KG-64 store
def node_of(c):
    """(doc_key, chunk_key) of a corpus passage in the pipeline and the KG store."""
    if c["source"] == "ragmini" or c.get("pmid") is None:
        return c["id"], c["id"]
    return doc_key_from_url(f"http://www.ncbi.nlm.nih.gov/pubmed/{c['pmid']}"), c["id"]


def node_id(c):
    return "##".join(node_of(c))


class KGFolder:
    def __init__(self, d):
        self.d, self.cache = d, {}

    def get(self, doc_key):
        if doc_key not in self.cache:
            p = f"{self.d}/{doc_key}.json"
            self.cache[doc_key] = json.load(open(p)) if os.path.exists(p) else {}
        return self.cache[doc_key]


def raw_keys(questions):
    """md5_12(stripped snippet) -> md5_12 of the raw snippet text(s): older KG folders keyed gold snippets by the raw text."""
    raw = {}
    for q in questions:
        for s in q["snippets"]:
            raw.setdefault(md5_12(s["text"].strip()), set()).add(md5_12(s["text"]))
    return raw


def lookup(c, folder, raw):
    """(record key, triplets) of corpus passage c in one KG folder, or None if it has no extraction record."""
    kg = folder.get(node_of(c)[0])
    keys = [c["id"]] if c["source"] == "ragmini" else sorted(raw.get(c["id"][5:], ())) + [c["id"][5:]]
    for k in keys:
        if k in kg:
            return k, kg[k]
    return None


class KGStore:
    """KG-64 triplets of corpus passages from KG folders read in order (all read only)."""

    def __init__(self, dirs=KG_DIRS, questions=()):
        self.dirs = [d for d in dirs if os.path.isdir(d)]
        self.folders = [KGFolder(d) for d in self.dirs]
        self.raw = raw_keys(questions)

    def find(self, c):
        """(folder name, triplets) or None."""
        for d, fo in zip(self.dirs, self.folders):
            hit = lookup(c, fo, self.raw)
            if hit is not None:
                return os.path.basename(d), hit[1]
        return None

    def pool_kg(self, passages, extra=None):
        """{doc_key: {corpus id: triplets}} for the pool passages (the pipeline's KG); `extra` = {corpus id: triplets}
        for passages extracted on the fly. Returns (kg, ids without a record)."""
        kg, missing = {}, []
        for c in passages:
            hit = (None, extra[c["id"]]) if extra and c["id"] in extra else self.find(c)
            if hit is None:
                missing.append(c["id"])
                continue
            kg.setdefault(node_of(c)[0], {})[c["id"]] = hit[1]
        return kg, missing
