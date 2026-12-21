"""Demo: the proposed method (MiniLM + BM25 (bm25s) RRF seeds -> KG2RAG) on one question.

Needs a vLLM server with Llama-3.1-8B-Instruct on port 8000 (README, "Setup"), the open corpus with its cached
embeddings, the KG-64 folders and model/bge-reranker-large.

    python scripts/demo.py --qid 6028183e1cb411341a0000f1          # a BioASQ question by id (dev or test): shows the gold answer
    python scripts/demo.py "Which gene is mutated in cystic fibrosis?"   # any question text

Prints the 10 seeds, the KG expansion, the graph-filtered context passed to the reader, and the answer.

The candidate pool is built exactly as in the thesis run: the union of the 7 configurations' top-20 over the corpus
(this loads the mxbai and MedCPT query encoders as well; --device cpu works without a GPU for the encoders and the
reranker, vLLM still needs one). Pool passages without a KG-64 record (a new question) are extracted on the fly with the
same extractor and kept in memory only; no KG file is written. Batch-of-one MedCPT query encoding can differ from the
thesis run's batches of 64 in the last float digits, so a pool can in rare cases differ by one passage.
"""

import argparse
import json
import os
import sys
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, os.path.join(HERE, "..", "code", "preprocess"))
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="?", help="question text (or use --qid)")
    p.add_argument("--qid", help="a BioASQ question id from dev_200.json or test_1400.json")
    p.add_argument("--device", default="cuda", help="device of the query encoders and the reranker")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--no_extract", action="store_true", help="do not extract missing KG records (they get no triplets)")
    p.add_argument("--width", type=int, default=110)
    a = p.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":  # the KG steps iterate over Python sets: re-run with a fixed hash seed
        os.execv(sys.executable, [sys.executable] + sys.argv)

    import corpus as C
    import pipeline as K
    from embedders import encode_queries
    from retrievers import NAME, PROPOSED, BM25sScorer, config_scores, seeds_and_pool, tokenize

    if not (a.question or a.qid):
        p.error("give a question text or --qid")
    gold = None
    if a.qid:
        for split in ("dev", "test"):
            gold = next((q for q in C.load_questions(split) if str(q["id"]) == a.qid), None)
            if gold:
                break
        if gold is None:
            sys.exit(f"{a.qid} is not in dev_200.json or test_1400.json")
    question, qid = (gold["body"], str(gold["id"])) if gold else (a.question, "demo")
    W = a.width
    say = lambda s="": print(textwrap.fill(s, W, subsequent_indent="    ") if s else "")
    short = lambda t, n=150: (t[:n] + "…") if len(t) > n else t
    t0 = time.time()

    print("=" * W)
    say(f"Question ({qid}): {question}")
    print("=" * W)

    # 1. seed retrieval over the open corpus (and the shared pool of the thesis run)
    corpus = C.load_corpus()
    ids = [c["id"] for c in corpus]
    by_id = {c["id"]: c for c in corpus}
    bs = BM25sScorer([tokenize(c["text"]) for c in corpus])
    Q = encode_queries([question], device=a.device)
    dense = {e: np.load(f) @ Q[e][0] for e, f in C.EMB_FILES.items()}
    pool, seeds, _ = seeds_and_pool(qid, config_scores(dense, bs.scores(tokenize(question))), ids)
    print(f"\n[1] Seeds: {NAME[PROPOSED]}, top-10 of {len(ids):,} passages (shared pool {len(pool)} passages)")
    for k, (cid, s) in enumerate(seeds[PROPOSED], 1):
        say(f"  {k:2d}. {cid:24s} RRF {s:.4f}  {short(by_id[cid]['text'])}")

    # 2. KG-64 records of the pool passages
    store = C.KGStore(C.KG_SOURCES, C.load_questions("dev") + C.load_questions("test"))
    passages = [by_id[c] for c in pool]
    extra = {}
    missing = [c for c in passages if store.find(c) is None]
    if missing and not a.no_extract:
        import extract_kg64 as X
        llm = X.make_llm(a.llm_api_base.replace("localhost", "127.0.0.1"))
        rag = C.load_ragmini() if any(c["source"] == "ragmini" for c in missing) else None
        for c in missing:
            extra[c["id"]] = X.extract_triplets(llm, rag[c["pmid"]] if c["source"] == "ragmini" else c["text"])
    for c in missing:
        extra.setdefault(c["id"], [])
    kg, _ = store.pool_kg(passages, extra)
    n_trip = sum(len(v) for d in kg.values() for v in d.values())
    print(f"\n[2] KG-64: {n_trip:,} triplets for the {len(pool)} pool passages "
          f"({len(missing)} extracted now)" if missing and not a.no_extract else
          f"\n[2] KG-64: {n_trip:,} triplets for the {len(pool)} pool passages")
    seed_triplets = [t for cid, _ in seeds[PROPOSED] for t in kg.get(C.node_of(by_id[cid])[0], {}).get(cid, [])][:6]
    for h, r, t in seed_triplets:
        say(f"      ({h}) -[{r}]-> ({t})")

    # 3-5. KG expansion, graph filter, ordering, overflow fallback, answer
    K.init_models(llm_api_base=a.llm_api_base)
    reranker = K.load_reranker(C.RERANKER, device=a.device)
    cands = [(*C.node_of(c), c["text"]) for c in passages]
    items = [[C.node_id(by_id[cid]), s] for cid, s in seeds[PROPOSED]]
    trace, log = {}, []
    answer, supporting, _ = K.answer_question(question, qid, cands, items, kg, reranker, tag="demo", sink=log, trace=trace)
    seed_ids = {i for i, _, _ in trace["seeds"]}
    added = [x for x in trace["kg_expansion"] if x[0] not in seed_ids]
    print(f"\n[3] KG expansion (entity+siblings): {len(trace['seeds'])} seeds + {len(added)} linked chunks")
    for i, s, t in added[:8]:
        say(f"    + {i.split('##')[-1]:24s} {s:.4f}  {short(t, 120)}")
    if len(added) > 8:
        print(f"    … {len(added) - 8} more")
    print(f"\n[4] Context after the graph filter (bge-reranker-large) and ordering: {len(trace['final'])} chunks"
          + (f"; overflow fallback dropped {len(log[0]['dropped'])}" if log else ""))
    for k, (i, s, t) in enumerate(trace["final"], 1):
        mark = "seed" if i in seed_ids else "KG"
        say(f"  {k:2d}. [{mark:4s}] {i.split('##')[-1]:24s} {short(t.strip())}")
    print(f"\n[5] Answer (Llama-3.1-8B-Instruct):")
    print(textwrap.indent(answer.strip() or "(no answer: reader error)", "    "))
    if gold:
        import evaluate as E
        ents, _ = E.parse_response(answer)
        s_, l_, _ = E.factoid_scores(ents, gold["exact_answer"])
        syn = ["; ".join(g if isinstance(g, list) else [g]) for g in gold["exact_answer"]]
        print(f"\n    Gold: {' | '.join(syn)}   strict {'correct' if s_ else 'wrong'}, lenient {'correct' if l_ else 'wrong'}")
    print(f"\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
