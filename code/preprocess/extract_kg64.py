"""KG-64 extraction: KG triplets of open-corpus passages with Llama-3.1-8B-Instruct (vLLM, 64 output tokens).

    cd code && python preprocess/extract_kg64.py --passages todo.json --kg_out ../data/bioasq/kgs/<new folder>

--passages: a JSON list of corpus ids (run_test.py --stage kg writes the pool passages that have no KG record yet).
Needs a vLLM server on port 8000 (see README). One call per passage; the prompt and the triplet filter are those of
the thesis run (extractor of commit ce5ca3b, unchanged here). Input text: the raw rag-mini-bioasq passage for rag-mini
passages, the (stripped) snippet text for gold snippets, as in the thesis run. Records are keyed as the pipeline reads
them (corpus.node_of / corpus.lookup): rag-mini passage -> file ragmini_<pmid>.json, key ragmini_<pmid>; gold snippet ->
file of its PubMed URL, key md5(text)[:12].

Records are written to a staging folder first (resumable: passages already staged, including ones with no triplets,
saved as [], are skipped), then installed in --kg_out as NEW files only: temp file + fsync, os.link to the final name
(fails if the file exists), so no existing KG file is ever changed. A passage that fails is logged and retried on the
next run; nothing is installed until every passage has a record.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from llama_index.llms.openai_like import OpenAILike

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # import from code/
import corpus as C  # noqa: E402

LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def extract_triplets(llm, ctx, max_chars=3000):
    """Extract triplets from a given context using the provided LLM."""
    ctx = ctx[:max_chars]  # Keep only first 3000 chars to avoid hitting max token limit

    query = f"Extract triplets informative from the text following the examples. Make sure the triplet texts are only directly from the given text! Complete directly and strictly following the instructions without any additional words, line break nor space!\n{'-' * 20}\nText: Aspirin is a nonsteroidal anti-inflammatory drug (NSAID) commonly used to reduce pain, fever, and inflammation by inhibiting cyclooxygenase enzymes.\nTriplets:<Aspirin##is a##NSAID>$$<Aspirin##inhibits##cyclooxygenase enzymes>$$<Aspirin##used to reduce##pain>$$<Aspirin##used to reduce##fever>$$<Aspirin##used to reduce##inflammation>$$\n{'-' * 20}\nText: Mutations in the BRCA1 gene are strongly associated with an increased risk of breast and ovarian cancer in affected individuals.\nTriplets:<BRCA1##associated with##breast cancer>$$<BRCA1##associated with##ovarian cancer>$$<BRCA1 mutations##increases risk of##breast cancer>$$\n{'-' * 20}\nText: {ctx}\nTriplets:"

    resp = llm.complete(query)  # Send to vLLM for triplet extraction
    resp = resp.text

    triplets = set()
    for triplet_text in resp.split("$$"):
        # Drop triplets that are too short
        if len(triplet_text) <= 6:
            continue

        # To remove <> brackets and split by '##' to get h, r, t
        triplet_text = triplet_text[1:-1]
        tokens = triplet_text.split("##")

        # To ensure only valid triplets (h,r,t)
        if len(tokens) != 3:
            continue

        h, r, t = (tok.strip() for tok in tokens)

        # Drop triplets with 'no', 'unknown', 'null' or self loops
        if (
            ("no " in h)
            or ("no " in t)
            or ("unknown" in h.lower())
            or ("unknown" in t.lower())
            or ("null" in h.lower())
            or ("null" in t.lower())
            or (h == t)
        ):
            continue
        # Hallucination checking: if neither h nor t are in the context, drop the triplet
        if (r not in ctx) and (t not in ctx):
            continue
        triplets.add((h, r, t))

    return [[h, r, t] for (h, r, t) in triplets]


def load_existing(out_dir, doc_key):
    """Load saved triplets for one document"""
    path = os.path.join(out_dir, f"{doc_key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def make_llm(api_base="http://127.0.0.1:8000/v1"):
    return OpenAILike(model=LLM_MODEL, api_base=api_base, api_key="dummy", is_chat_model=True, request_timeout=120,
                      temperature=0.0, max_tokens=64)


def record_key(c):
    """(file = doc key, record key) of a corpus passage in a KG folder."""
    return C.node_of(c)[0], (c["id"] if c["source"] == "ragmini" else C.md5_12(c["text"]))


def extract(passages, staging, llm, workers=8, ragmini=None, log=print):
    """Extract every passage without a staged record into `staging`. Returns (done, empty, failed)."""
    os.makedirs(staging, exist_ok=True)
    if ragmini is None and any(c["source"] == "ragmini" for c in passages):
        ragmini = C.load_ragmini()
    text = lambda c: ragmini[c["pmid"]] if c["source"] == "ragmini" else c["text"]
    todo = [c for c in passages if record_key(c)[1] not in load_existing(staging, record_key(c)[0])]
    log(f"{len(passages)} passages, {len(todo)} to extract -> {staging}")
    t0, done, empty, failed = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(extract_triplets, llm, text(c)): c for c in todo}
        for fut in as_completed(futs):
            c = futs[fut]
            doc_key, key = record_key(c)
            try:
                triplets = fut.result()
            except Exception as e:  # noqa: BLE001 -- log and skip; retried on the next run
                failed += 1
                log(f"Failed {doc_key}/{key}: {e}")
                continue
            empty += not triplets
            cur = load_existing(staging, doc_key)
            cur[key] = triplets
            tmp = f"{staging}/.{doc_key}.json.tmp"
            with open(tmp, "w") as f:
                json.dump(cur, f)
            os.replace(tmp, f"{staging}/{doc_key}.json")  # staging folder only
            done += 1
    log(f"Extracted {done}, no triplets {empty}, failed {failed} in {(time.time() - t0) / 60:.1f} min")
    return done, empty, failed


def install(passages, staging, kg_out):
    """Install the staged records of `passages` as new files in kg_out (never overwriting). Returns {file: n records}."""
    files, missing = {}, []
    for c in passages:
        doc_key, key = record_key(c)
        rec = load_existing(staging, doc_key)
        if key not in rec:
            missing.append(c["id"])
            continue
        files.setdefault(doc_key, {})[key] = rec[key]
    if missing:
        sys.exit(f"{len(missing)} passages have no staged record (first {missing[:5]}); not installing")
    os.makedirs(kg_out, exist_ok=True)
    clash = sorted(k for k in files if os.path.exists(f"{kg_out}/{k}.json"))
    if clash:
        sys.exit(f"{len(clash)} target files already exist in {kg_out} (first {clash[:5]}); not installing")
    for k, rec in sorted(files.items()):
        tmp, dst = f"{kg_out}/.{k}.json.tmp.{os.getpid()}", f"{kg_out}/{k}.json"
        with open(tmp, "x") as f:
            json.dump(rec, f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, dst)  # atomic, never replaces an existing file
        finally:
            os.unlink(tmp)
    return {k: len(v) for k, v in files.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--passages", required=True, help="JSON list of corpus ids")
    p.add_argument("--kg_out", required=True, help="new KG folder (files are only ever added)")
    p.add_argument("--staging", default=None, help="default: <kg_out>_staging")
    p.add_argument("--workers", type=int, default=8, help="parallel requests sent to vLLM")
    a = p.parse_args()
    by_id = {c["id"]: c for c in C.load_corpus()}
    passages = [by_id[i] for i in json.load(open(a.passages))]
    staging = a.staging or a.kg_out.rstrip("/") + "_staging"
    _, _, failed = extract(passages, staging, make_llm(), a.workers)
    if failed:
        sys.exit(f"{failed} passages failed; run again to retry them (nothing installed)")
    files = install(passages, staging, a.kg_out)
    print(f"installed {len(files)} new files ({sum(files.values())} records) in {a.kg_out}")


if __name__ == "__main__":
    main()
