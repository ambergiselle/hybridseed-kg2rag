"""KG-expansion statistics on dev (no LLM; needs the embedding model on GPU).

Re-runs seed retrieval for dense/bm25/rrf (checked against the saved dev_plain_*.json
seed lists), then title / entity / entity+siblings expansion for both KG folders, and
reports chunks added, gold share of added chunks, and gold recall of the candidate set
before GraphFilter/rerank. Also counts chunk links GraphFilter's raw-string matching
misses compared with normalised entities. Prints Markdown. Run from code/:
    python tools/expansion_stats.py > /path/to/out.md
"""
import json, os, sys, statistics as st
from itertools import combinations
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # code/
import logging; logging.disable(logging.WARNING)
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from kg_rag_distractor import bioasq_candidates, build_chunks, read_kg, load_ragmini_corpus
from retrievers import build_retriever
from util.kg_post_processor import KGRetrievePostProcessor, normalize_entity

D = "../data/bioasq"; T = "../output/bioasq/thesis2"
RETR = ["dense", "bm25", "rrf"]; MODES = ["title", "entity", "entity+siblings"]
KGS = [("KG-64", f"{D}/kgs/extract_subkgs"), ("KG-sent", f"{D}/kgs/extract_subkgs_sent")]

Settings.embed_model = HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1", device="cuda")
dev = json.load(open(f"{D}/dev_200.json")); saved = json.load(open(f"{D}/distractors_15.json"))
lookup, all_ids = load_ragmini_corpus()
kgs = {name: read_kg(path) for name, path in KGS}
saved_seeds = {r: json.load(open(f"{T}/dev_plain_{r}.json"))["seed_docs"] for r in RETR}

def answers(q):
    return [a.lower() for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g])]

stats = {}      # (kg, r, mode) -> list of per-question dicts
seedrec = {}    # r -> list of (gold_seed_recall, ab_seed_recall)
links = {}      # (kg, r) -> [norm_pairs, raw_pairs, missed_pairs, q_with_missed]
mismatch = 0
for q in dev:
    qid = str(q["id"])
    cands = bioasq_candidates(q, lookup, all_ids, 15, saved=saved)
    text = {f"{d}##{c}": t for d, c, t in cands}
    gold = {cid for cid in text if not cid.startswith("ragmini_")}
    ans = answers(q)
    ab = {cid for cid in gold if any(a in text[cid].lower() for a in ans)}
    ents, doc_chunks, chunks_index, _ = build_chunks(cands, {})
    index = VectorStoreIndex(doc_chunks, show_progress=False)
    for r in RETR:
        seeds = build_retriever(r, index, doc_chunks, top_k=10, qid=q["id"]).retrieve(q["body"])
        seen, order = set(), []
        for n in seeds:
            dk = n.node.id_.split("##")[0]
            if dk not in seen: seen.add(dk); order.append(dk)
        mismatch += order != saved_seeds[r][qid]
        sid = {n.node.id_ for n in seeds}
        for kgname, _ in KGS:
            _, _, _, subkg = build_chunks(cands, kgs[kgname])
            for mode in MODES:
                pp = KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=subkg,
                                             chunks_index=chunks_index, expansion=mode)
                out = pp._postprocess_nodes(list(seeds))
                added = [n.node.id_ for n in out[len(seeds):]]
                cand = sid | set(added)
                stats.setdefault((kgname, r, mode), []).append(dict(
                    n_add=len(added), g_add=sum(c in gold for c in added), ab_add=sum(c in ab for c in added),
                    rec_seed=len(sid & gold) / len(gold), rec_cand=len(cand & gold) / len(gold),
                    ab_seed=(len(sid & ab) / len(ab)) if ab else None, ab_cand=(len(cand & ab) / len(ab)) if ab else None,
                    n_cand=len(cand)))
                if mode == "entity+siblings":
                    # GraphFilter links chunks through exact stripped strings; compare to normalised
                    raw, norm = {}, {}
                    for cid in cand:
                        d, c = cid.split("##")
                        trip = subkg.get(d, {}).get(c, [])
                        raw[cid] = {e.strip() for h, _, t in trip for e in (h, t)}
                        norm[cid] = {normalize_entity(e) for e in raw[cid]} - {""}
                    L = links.setdefault((kgname, r), [0, 0, 0, 0])
                    qm = 0
                    for a, b in combinations(sorted(cand), 2):
                        nl, rl = bool(norm[a] & norm[b]), bool(raw[a] & raw[b])
                        L[0] += nl; L[1] += rl; L[2] += nl and not rl; qm += nl and not rl
                    L[3] += qm > 0

mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
P = print
P(f"Seed doc lists re-derived vs saved dev_plain_*.json: {600 - mismatch}/600 identical.\n")
P("| KG | Retriever | Mode | Added / q (mean, median) | q with ≥1 added | Gold share of added | Answer-bearing share of added | Candidate set / q | Gold recall: seeds → cand | Answer-bearing recall: seeds → cand |")
P("|---|---|---|---|---|---|---|---|---|---|")
for kgname, _ in KGS:
    for r in RETR:
        for mode in MODES:
            xs = stats[(kgname, r, mode)]
            na = sum(x["n_add"] for x in xs)
            gs = sum(x["g_add"] for x in xs) / na if na else float("nan")
            abs_ = sum(x["ab_add"] for x in xs) / na if na else float("nan")
            abx = [x for x in xs if x["ab_seed"] is not None]
            P(f"| {kgname} | {r} | {mode} | {mean([x['n_add'] for x in xs]):.1f}, {st.median([x['n_add'] for x in xs]):g} | "
              f"{mean([x['n_add'] > 0 for x in xs]):.0%} | {gs:.1%} | {abs_:.1%} | {mean([x['n_cand'] for x in xs]):.1f} | "
              f"{mean([x['rec_seed'] for x in xs]):.3f} → {mean([x['rec_cand'] for x in xs]):.3f} | "
              f"{mean([x['ab_seed'] for x in abx]):.3f} → {mean([x['ab_cand'] for x in abx]):.3f} (n={len(abx)}) |")
P("\nGraphFilter raw-string links vs normalised links, over the entity+siblings candidate sets (chunk pairs sharing ≥1 entity):\n")
P("| KG | Retriever | Pairs linked (normalised) | Pairs linked (raw) | Missed by raw | Missed share | Questions with ≥1 missed pair |")
P("|---|---|---|---|---|---|---|")
for kgname, _ in KGS:
    for r in RETR:
        n, rw, m, qm = links[(kgname, r)]
        P(f"| {kgname} | {r} | {n:,} | {rw:,} | {m:,} | {m / n if n else 0:.1%} | {qm}/200 |")
