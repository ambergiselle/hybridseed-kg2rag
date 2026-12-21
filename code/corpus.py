"""Shared helpers: paths, questions, open corpus, labels and KG-64 lookup.

Open corpus:
- rag-mini-bioasq passages (no empty/short ones)
- all dev/test gold snippets, deduplicated by MD5.
Saved as corpus.jsonl (46,242 passages).

Labels:
- strict (gold snippets)
- containment (+ passages containing a snippet),
- same_article (+ same PubMed paper).
- "_ab" = only passages with the answer.

KG folders are checked in order, first match wins. Gold snippets from the same paper
share a doc_key, so they count as siblings in KG2RAG.
"""

import bisect
import hashlib
import json
import os
import re

ROOT = os.path.abspath(
    os.environ.get("KG2RAG_ROOT")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
DATA = f"{ROOT}/data/bioasq"
KGD = f"{DATA}/kgs"
MODEL = f"{ROOT}/model"
OUT = f"{ROOT}/output/bioasq"
OPEN = f"{OUT}/open"
QUESTIONS = {"dev": f"{DATA}/dev_200.json", "test": f"{DATA}/test_1400.json"}

# Where the thesis run's corpus files live (written once by preprocess/build_open_corpus.py and encode_corpus.py).
CORPUS = f"{OPEN}/corpus.jsonl"
EMB_FILES = {
    "mxbai": f"{OPEN}/corpus_emb.npy",
    "minilm": f"{OUT}/embedders/cache/open_minilm.npy",
    "medcpt": f"{OUT}/embedders/cache/open_medcpt.npy",
}
# labels_test.json: build_open_corpus.py writes it next to the corpus; the thesis run read the copy in test_open/.
LABELS = {
    "dev": f"{OPEN}/labels_dev.json",
    "test": next(
        (
            p
            for p in (f"{OPEN}/labels_test.json", f"{OUT}/test_open/labels_test.json")
            if os.path.exists(p)
        ),
        f"{OPEN}/labels_test.json",
    ),
}
COST = f"{OUT}/embedders/answers/cost.json"  # params, index size, corpus encoding time (run_test.py --stage cost)
RERANKER = f"{MODEL}/bge-reranker-large"
# KG-64 records. kg64.json (tracked in the repository) = the records of the KG_MERGE_DIRS folders (the six KG_DIRS and,
# last, the 5-question dev dry run's folder) merged by preprocess/merge_kg64.py, {doc_key: {record key: triplets}}, the
# first folder winning on duplicate keys; kg64_sources.json = {doc_key: {record key: source folder name}}. KGStore
# reads them by default (KG_SOURCES). The folders (one <doc_key>.json per doc, in lookup order; the thesis run read the
# first five and wrote the last one) are the fallback when kg64.json is absent. KGStore also takes a mix of folders
# and merged files, e.g. kg64.json plus a new folder written by run_test.py --stage kg.
KG_DIRS = [
    f"{KGD}/{d}"
    for d in (
        "extract_subkgs_hard",
        "extract_subkgs",
        "extract_subkgs_open",
        "extract_subkgs_open2",
        "extract_subkgs_open_test",
        "extract_subkgs_open_bm25s",
    )
]
KG_MERGE_DIRS = KG_DIRS + [f"{KGD}/extract_subkgs_open_bm25s_dev5"]
_REPO_KG64 = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "bioasq", "kgs", "kg64.json")
)
KG64 = next((p for p in (_REPO_KG64, f"{KGD}/kg64.json") if os.path.exists(p)), _REPO_KG64)
KG_SOURCES = [KG64] if os.path.exists(KG64) else KG_DIRS


def sources_path(kg_file):
    """The provenance file next to a merged KG file: kg64.json -> kg64_sources.json."""
    return kg_file[: -len(".json")] + "_sources.json"
RAGMINI = "rag-datasets/rag-mini-bioasq"
# The Hub revision the thesis corpus was built from, and a local copy of its text-corpus parquet file
# (byte-identical to data/passages.parquet/part.0.parquet at that revision; 40,221 rows; md5 below).
RAGMINI_REVISION = "224a87f64a5c3a720b5bc627cf760f543b2f1e79"
RAGMINI_LOCAL = next(
    (
        p
        for p in (
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "ragmini_bioasq", "passages.parquet"),
            f"{ROOT}/data/ragmini_bioasq/passages.parquet",
        )
        if os.path.exists(p)
    ),
    None,
)
RAGMINI_LOCAL_MD5 = "b17d1bc49854d915a035835162e9ea23"

# Helpers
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
    """PubMed IDs of a question's gold snippets."""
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


def ragmini_passages(source="auto"):
    """rag-mini-bioasq text-corpus rows ({"passage", "id"}, in dataset order) at RAGMINI_REVISION.

    source: "local" = data/ragmini_bioasq/passages.parquet, "hub" = load_dataset(..., revision=RAGMINI_REVISION),
    "auto" = the local file if it exists, otherwise the Hub."""
    from datasets import load_dataset

    if source == "auto":
        source = "local" if RAGMINI_LOCAL else "hub"
    if source == "local":
        if not RAGMINI_LOCAL:
            raise FileNotFoundError("data/ragmini_bioasq/passages.parquet not found")
        return load_dataset("parquet", data_files=RAGMINI_LOCAL, split="train")
    return load_dataset(RAGMINI, "text-corpus", revision=RAGMINI_REVISION)["passages"]


def load_ragmini():
    """{pmid: raw passage text} of rag-mini-bioasq."""
    return {row["id"]: row["passage"] for row in ragmini_passages()}


# Open Corpus
def build_corpus(questions, ragmini_rows):
    """The open corpus from rag-mini rows ([{"id", "passage"}], in dataset order) and the gold snippets of `questions` Returns (passages, stats)."""
    corpus, by_md5 = [], {}
    for r in ragmini_rows:
        if not keep_passage(r["passage"]):
            continue
        t = r["passage"].strip()
        h = md5(t)
        if h in by_md5:
            continue
        by_md5[h] = len(corpus)
        corpus.append(
            dict(id=f"ragmini_{r['id']}", text=t, source="ragmini", pmid=int(r["id"]))
        )
    stats = dict(
        ragmini_rows=len(ragmini_rows),
        ragmini_kept=len(corpus),
        gold_snippets=0,
        gold_unique=0,
        gold_in_ragmini=0,
        gold_added=0,
    )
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
            corpus.append(
                dict(
                    id=f"gold_{h[:12]}",
                    text=t,
                    source="gold",
                    pmid=int(last) if last.isdigit() else None,
                )
            )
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
            while (
                j != -1
            ):  # the needle has no separator, so a match lies inside one passage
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
        answers = [
            a.lower()
            for g in q["exact_answer"]
            for a in (g if isinstance(g, list) else [g])
        ]
        ab = lambda S: sorted(
            i for i in S if any(a in corpus[i]["text"].lower() for a in answers)
        )
        labels[str(q["id"])] = {
            "strict": sorted(strict),
            "containment": sorted(cont),
            "same_article": sorted(same),
            "strict_ab": ab(strict),
            "containment_ab": ab(cont),
            "same_article_ab": ab(same),
        }
    return labels, short


def load_labels(split, path=None):
    with open(path or LABELS[split]) as f:
        return json.load(f)["labels"]


# KG-64 lookup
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
    keys = (
        [c["id"]]
        if c["source"] == "ragmini"
        else sorted(raw.get(c["id"][5:], ())) + [c["id"][5:]]
    )
    for k in keys:
        if k in kg:
            return k, kg[k]
    return None


class KGFile:
    """A merged KG file ({doc_key: {record key: triplets}}, e.g. kg64.json), loaded once, with its provenance file
    (kg64_sources.json: the source folder of every record) if present."""

    def __init__(self, path):
        with open(path) as f:
            self.kg = json.load(f)
        sp = sources_path(path)
        self.sources = json.load(open(sp)) if os.path.exists(sp) else None
        self.name = os.path.basename(path)

    def get(self, doc_key):
        return self.kg.get(doc_key, {})

    def source(self, doc_key, key):
        """The folder a record came from (the file name if there is no provenance file)."""
        return self.sources[doc_key][key] if self.sources else self.name


class KGStore:
    """KG-64 triplets of corpus passages from KG sources read in order (all read only): merged .json files
    (kg64.json) and/or KG folders. Missing sources are skipped."""

    def __init__(self, dirs=None, questions=()):
        dirs = KG_SOURCES if dirs is None else dirs
        self.dirs = [d for d in dirs if os.path.isdir(d) or (d.endswith(".json") and os.path.isfile(d))]
        self.folders = [KGFolder(d) if os.path.isdir(d) else KGFile(d) for d in self.dirs]
        self.raw = raw_keys(questions)

    def status(self, c):
        """{"src": source folder, "doc_key", "key": record key, "n_trip"} of corpus passage c, or None."""
        for d, fo in zip(self.dirs, self.folders):
            hit = lookup(c, fo, self.raw)
            if hit is not None:
                doc_key = node_of(c)[0]
                src = fo.source(doc_key, hit[0]) if isinstance(fo, KGFile) else os.path.basename(d)
                return dict(src=src, doc_key=doc_key, key=hit[0], n_trip=len(hit[1])), hit[1]
        return None

    def find(self, c):
        """(source folder name, triplets) or None."""
        hit = self.status(c)
        return None if hit is None else (hit[0]["src"], hit[1])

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
