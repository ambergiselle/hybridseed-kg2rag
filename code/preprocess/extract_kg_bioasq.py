"""Extract KG triplets for the BioASQ distractor setting (Thesis II version).

Reads the questions of one split plus the SAVED distractor file, so it extracts
exactly the passages the pipeline will use.

Output: one JSON per document in
data/bioasq/kgs/extract_subkgs/, mapping chunk_key -> [[h, r, t], ...].

Passages already processed (including ones with no triplets, saved as [])
are skipped, so the script is safe to stop and resume, and passages shared
between batches are only extracted once.

Run:
    python extract_kg_bioasq.py --split dev
    python extract_kg_bioasq.py --split test --start 0    --end 500
    python extract_kg_bioasq.py --split test --start 500  --end 1000
    python extract_kg_bioasq.py --split test --start 1000 --end 1400

Pilot following the original KG2RAG design (one LLM call per sentence, results
merged per passage under the same chunk_key, so kg_rag_distractor.py --kg_dir
reads it unchanged):
    python extract_kg_bioasq.py --split dev --per_sentence --max_tokens 256 \
        --out_dir ../../data/bioasq/kgs/extract_subkgs_sent
"""

import argparse
import json
import os
import re
import time
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import pysbd

    SPLITTER = "pysbd"
except ImportError:  # fall back to NLTK punkt
    import nltk

    SPLITTER = "nltk-punkt"

from datasets import load_dataset
from llama_index.llms.openai_like import OpenAILike

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)  # import from code/
from pools import build_pool
from tqdm import tqdm

DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "bioasq"
)


SEP = "-" * 20
PROMPT = (
    "Extract triplets informative from the text following the examples. Make sure the triplet texts are only directly from the given text! Complete directly and strictly following the instructions without any additional words, line break nor space!\n"
    f"{SEP}\nText: Aspirin is a nonsteroidal anti-inflammatory drug (NSAID) commonly used to reduce pain, fever, and inflammation by inhibiting cyclooxygenase enzymes.\nTriplets:<Aspirin##is a##NSAID>$$<Aspirin##inhibits##cyclooxygenase enzymes>$$<Aspirin##used to reduce##pain>$$<Aspirin##used to reduce##fever>$$<Aspirin##used to reduce##inflammation>$$\n"
    f"{SEP}\nText: Mutations in the BRCA1 gene are strongly associated with an increased risk of breast and ovarian cancer in affected individuals.\nTriplets:<BRCA1##associated with##breast cancer>$$<BRCA1##associated with##ovarian cancer>$$<BRCA1 mutations##increased risk of##breast cancer>$$\n"
    # Selective example: method/boilerplate sentences yield nothing
    f"{SEP}\nText: Patients were recruited from three centres. Baseline characteristics were similar between groups. Metformin reduced HbA1c levels compared with placebo.\nTriplets:<Metformin##reduced##HbA1c levels>$$\n"
    f"{SEP}\nText: {{ctx}}\nTriplets:"
)

# Whole-word negation/null filters. "No"/"no" but not "NO" (nitric oxide).
NO_RE = re.compile(r"\b[Nn]o\b")
NULL_RE = re.compile(r"\bnull\b", re.IGNORECASE)


def split_sentences(text):
    """Split a passage into sentences (pysbd, falling back to NLTK punkt)."""
    # rag-mini passages are hard-wrapped with '\n' mid-sentence; pysbd treats
    # those as boundaries, so collapse all whitespace first
    text = " ".join(text.split())
    if SPLITTER == "pysbd":
        sents = pysbd.Segmenter(language="en", clean=False).segment(text)
    else:
        sents = nltk.sent_tokenize(text)
    return [s.strip() for s in sents if s.strip()]


def extract_triplets(llm, ctx, max_chars=3000):
    """Extract triplets from a given context using the provided LLM."""
    ctx = ctx[:max_chars]  # Keep only first 3000 chars to avoid hitting max token limit

    resp = llm.complete(PROMPT.format(ctx=ctx))  # Send to vLLM for triplet extraction
    resp = resp.text

    triplets = set()
    for triplet_text in resp.split("$$"):
        triplet_text = triplet_text.strip()
        # Drop triplets that are too short, and truncated tails (cut off by max_tokens)
        if len(triplet_text) <= 6 or not triplet_text.endswith(">"):
            continue

        # To remove <> brackets and split by '##' to get h, r, t
        triplet_text = triplet_text[1:-1] if triplet_text.startswith("<") else triplet_text[:-1]
        tokens = triplet_text.split("##")

        # To ensure only valid triplets (h,r,t)
        if len(tokens) != 3:
            continue

        h, r, t = (tok.strip() for tok in tokens)

        # Drop triplets with 'no', 'unknown', 'null' or self loops
        if (
            NO_RE.search(h)
            or NO_RE.search(t)
            or ("unknown" in h.lower())
            or ("unknown" in t.lower())
            or NULL_RE.search(h)
            or NULL_RE.search(t)
            or (h == t)
        ):
            continue
        # Hallucination check (as in upstream KG2RAG): drop if neither r nor t is in the context
        if (r not in ctx) and (t not in ctx):
            continue
        triplets.add((h, r, t))

    return [[h, r, t] for (h, r, t) in triplets]


def extract_passage(llm, units):
    """Extract from each unit (whole passage, or its sentences) and merge, deduplicated.
    Returns (triplets, number of LLM calls)."""
    merged = {}
    for unit in units:
        for h, r, t in extract_triplets(llm, unit):
            merged[(h, r, t)] = None  # dict keeps first-seen order
    return [list(k) for k in merged], len(units)


def load_existing(out_dir, doc_key):
    """Load saved triplets for one document"""
    path = os.path.join(out_dir, f"{doc_key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--distractors", default=f"{DATA}/distractors_15.json")
    p.add_argument("--out_dir", default=f"{DATA}/kgs/extract_subkgs")
    p.add_argument(
        "--workers", type=int, default=8, help="parallel requests sent to vLLM"
    )
    p.add_argument(
        "--per_sentence",
        action="store_true",
        help="one LLM call per sentence (original KG2RAG), merged per passage",
    )
    p.add_argument("--max_tokens", type=int, default=64, help="LLM output token cap")
    p.add_argument(
        "--question_ids", default=None, help="comma-separated ids to restrict to (testing)"
    )

    a = p.parse_args()

    # 1. Load corresponding data
    if a.split == "dev":
        split_file = f"{DATA}/dev_200.json"
    else:
        split_file = f"{DATA}/test_1400.json"

    with open(split_file) as f:
        questions = json.load(f)[a.start : a.end]
    if a.question_ids:
        wanted = set(a.question_ids.split(","))
        questions = [q for q in questions if str(q["id"]) in wanted]
    with open(a.distractors) as f:
        distractors = json.load(f)

    corpus = load_dataset("rag-datasets/rag-mini-bioasq", "text-corpus")["passages"]
    passage_lookup = {row["id"]: row["passage"] for row in corpus}

    os.makedirs(a.out_dir, exist_ok=True)

    # 2. Collect every passage in this batch that still needs triplets
    todo, seen = [], set()

    for q in questions:
        for doc_key, chunk_key, text in build_pool(
            q, distractors[str(q["id"])], passage_lookup
        ):
            if (doc_key, chunk_key) in seen:
                continue
            seen.add((doc_key, chunk_key))
            if chunk_key not in load_existing(a.out_dir, doc_key):
                units = split_sentences(text) if a.per_sentence else [text]
                todo.append((doc_key, chunk_key, units))

    n_units = sum(len(u) for _, _, u in todo)
    print(
        f"{a.split} questions {a.start}-{a.start + len(questions)}:"
        f"{len(seen)} unique passages, {len(todo)} need extraction"
    )
    print(
        f"mode={'per_sentence (' + SPLITTER + ')' if a.per_sentence else 'per_passage'}"
        f" max_tokens={a.max_tokens} out_dir={a.out_dir}"
    )
    if todo:
        print(
            f"{n_units} LLM calls planned, "
            f"{n_units / len(todo):.2f} units/passage"
        )

    llm = OpenAILike(
        model="meta-llama/Llama-3.1-8B-Instruct",
        api_base="http://127.0.0.1:8000/v1",
        api_key="dummy",
        is_chat_model=True,
        request_timeout=120,
        temperature=0.0,
        max_tokens=a.max_tokens,
    )

    # 3. Send LLM requests in parallel to extract triplets [h,r,t]
    t0, done, empty, failed, calls = time.time(), 0, 0, 0, 0

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {
            pool.submit(extract_passage, llm, units): (doc_key, chunk_key)
            for doc_key, chunk_key, units in todo
        }
        for fut in tqdm(as_completed(futures), total=len(futures)):
            doc_key, chunk_key = futures[fut]
            try:
                triplets, n_calls = fut.result()
                calls += n_calls
            except Exception as e:  # noqa: BLE001 -- log and skip any failed passage; it is retried next run
                failed += 1
                print(f"Failed {doc_key}/{chunk_key}:{e}")
                continue
            if not triplets:
                empty += 1
            # Reached only if every unit's LLM call succeeded: any exception in
            # extract_passage skips the passage above, so it is re-extracted on
            # resume. Write via temp file + rename so a kill mid-write cannot
            # corrupt the doc file (which may hold other finished passages).
            existing = load_existing(a.out_dir, doc_key)
            existing[chunk_key] = triplets
            path = os.path.join(a.out_dir, f"{doc_key}.json")
            with open(path + ".tmp", "w") as f:
                json.dump(existing, f)
            os.replace(path + ".tmp", path)
            done += 1

    print(f"Extracted {done}, no triplets {empty}, failed {failed}, LLM calls {calls}")
    print(f"in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
