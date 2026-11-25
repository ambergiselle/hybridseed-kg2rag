"""Candidate pools: BioASQ gold snippets plus saved rag-mini-bioasq distractor passages, with the node keys
(doc_key, chunk_key) shared by the pipeline, KG extraction and the coverage check.
"""

import hashlib  # for MD5 hashing algorithm


def doc_key_from_url(url):
    return url.replace("/", "_").replace(":", "_")


def snippet_key(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def build_pool(sample, distractor_ids, passage_lookup):
    """Candidate pool for one question: (doc_key, chunk_key, text) for every gold
    snippet, then every distractor. The pipeline, KG extraction and coverage check
    all use this, so their keys always match."""
    native = [
        (doc_key_from_url(s["document"]), snippet_key(s["text"]), s["text"])
        for s in sample["snippets"]
    ]
    distractors = [
        (f"ragmini_{pid}", f"ragmini_{pid}", passage_lookup[pid])
        for pid in distractor_ids
    ]
    return native + distractors


def gold_pmids(question):
    """Get the gold PMIDs for a BioASQ question, from its snippets."""
    ids = set()
    for s in question["snippets"]:
        last = s["document"].rstrip("/").split("/")[-1]
        if last.isdigit():
            ids.add(int(last))
    return ids


def skip_empty_passages(text, min_words=5):
    """False if the passage is empty or contains only whitespace, True otherwise."""
    t = (text or "").strip()
    return t != "" and t.lower() != "nan" and len(t.split()) >= min_words
