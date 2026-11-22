"""KG2RAG mode (KG-64 + entity+siblings), dense vs dense+Q1-SPLADE RRF, Setting B (reused seed-0 runs) and OPEN
retrieval (new), PYTHONHASHSEED 0. Dev only (dev_200.json; never reads test_1400.json). From code/ (vllm_test env):
    python tools/open_kg_dev.py --stage pool                 # GPU (mxbai + SPLADE), no vLLM
    [driver: preprocess/extract_kg_bioasq_kg64.py (ce5ca3b, unchanged) on the rag-mini passages to extract]
    python tools/open_kg_dev.py --stage extract_gold         # vLLM on :8000; non-dev (and any) gold passages
    python tools/open_kg_dev.py --stage coverage             # CPU; triplet coverage section, before answers
    PYTHONHASHSEED=0 python tools/open_kg_dev.py --stage answers --arm dense|q1s   # vLLM + bge-reranker-large
    python tools/open_kg_dev.py --stage score                # CPU

Pre-declared bar (top of kg_final_dev.md, written before anything was run):
    "Primary: dense+Q1-SPLADE RRF vs dense, strict SAcc, within each setting, KG2RAG mode, PYTHONHASHSEED 0.
    McNemar + Holm over the 2 settings x metrics."   (metrics = the 7 table columns -> 14 tests)

Open retrieval (corpus = output/bioasq/open/corpus.jsonl, 46,242 passages; ranking exactly as open_answer_dev's
  seeds stage: mxbai corpus_emb.npy, Q1-SPLADE = Splade8 on "question pseudo-passage" with the cached Q1, RRF k=60
  with min-ranks, ranked_top tie-break). Per question: dense top-20 and Q1s-RRF top-20 over the full corpus;
  shared pool = dense top-20 then the Q1s-RRF top-20 passages not already in it (same pool and order for both
  arms); seeds = the arm's own top-10 (checked = open_seeds_dev.json, i.e. open_answer_dev arms 1 / 5, 200/200).
  Seed scores as the pipeline retrievers give them: dense = min-max normalised cosine over the pool (HybridAlpha
  alpha 1.0 over the candidate pool); Q1s-RRF = the corpus-level RRF sum 1/(60+rank_dense)+1/(60+rank_Q1s).
  Node ids as in the open plain runs: rag-mini "ragmini_<id>##ragmini_<id>", gold
  "http___www.ncbi.nlm.nih.gov_pubmed_<pmid>##gold_<md5(text)[:12]>" (so same-PMID gold passages are siblings).
  The UNCHANGED kg_rag_distractor.predict / process_sample runs with get_candidates -> the pool and
  build_retriever -> a fixed retriever returning the seeds (with the scores above); everything after seed retrieval
  (KGRetrievePostProcessor entity+siblings, GraphFilter, NaivePostprocessor, synthesizer, reader) is the pipeline's.
KG-64 triplets per pool passage: data/bioasq/kgs/extract_subkgs_hard (read only; it contains extract_subkgs, shared
  chunks identical), gold looked up under the raw-text keys of dev_200 snippets and under md5(corpus text); passages
  with no record there are extracted into the NEW folder data/bioasq/kgs/extract_subkgs_open/: rag-mini passages by
  the byte-identical extractor (ce5ca3b) via a distractor-style file under ONE dev question (that question's own gold
  snippets are extracted too, as the extractor always does; they are a by-product, not used, and compared with the
  hard folder); gold passages by this tool's extract_gold stage, which calls the unchanged extract_triplets with the
  extractor's LLM settings (max_tokens 64, temperature 0, 8 workers) on the corpus text, chunk key md5(text)[:12].
Never overwrites: refuses existing pool / run / perq files and report sections.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402

M = "/media/gsk/disk4t/amber/projects/KG2RAG"
OPEN_KG = f"{M}/data/bioasq/kgs/extract_subkgs_open"
HARD_KG = f"{M}/data/bioasq/kgs/extract_subkgs_hard"
BASE_KG = f"{M}/data/bioasq/kgs/extract_subkgs"
ARMS = ("dense", "q1s")
DEPTH = 20
BAR = '"Primary: dense+Q1-SPLADE RRF vs dense, strict SAcc, within each setting, KG2RAG mode, PYTHONHASHSEED 0.'


def hashseed():
    return os.environ.get("PYTHONHASHSEED", "unset")


def stage(msg):
    print(f"[{time.strftime('%F %T')}] [PYTHONHASHSEED={hashseed()}] {msg}", flush=True)


def git_commit(here):
    git = lambda *c: subprocess.run(["git", *c], cwd=here, capture_output=True, text=True)
    me = os.path.abspath(__file__)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/open_kg_dev.py before producing results")
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def md5_12(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()[:12]


def doc_list(ids):
    return list(dict.fromkeys(i.split("##")[0] for i in ids))


def node_of(c):
    from pools import doc_key_from_url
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


# ------------------------------------------------------------------ stage: pool
def stage_pool(a, dev, commit):
    import scipy.sparse as sp
    from lexical_dev import minrank
    from lexical_phase2 import Splade8
    from open_step0 import get_embed, load_corpus, ranked_top
    from retrievers import min_max_normalize

    path = f"{a.run_dir}/pool.json"
    if os.path.exists(path):
        sys.exit(f"refusing to overwrite {path}")
    if BAR not in open(a.report).read():
        sys.exit(f"{a.report}: the pre-declared bar must be at the top")
    os.makedirs(a.run_dir, exist_ok=True)
    gen = json.load(open(f"{a.lex_dir}/q1_generations_dev.json"))["generations"]
    saved = json.load(open(f"{a.ans_dir}/open_seeds_dev.json"))["seeds"]
    osm = json.load(open(f"{a.q1s_dir}/seeds.json"))["open_seed_metrics"]
    corpus, _ = load_corpus(f"{a.open_dir}/corpus.jsonl")
    ids = [x["id"] for x in corpus]
    P = np.load(f"{a.open_dir}/corpus_emb.npy")
    S_open = sp.load_npz(f"{a.lex_dir}/splade_open_csr.npz")
    embed = get_embed("cuda")
    Q1s_q = Splade8().encode([f"{q['body']} {gen[str(q['id'])]}" for q in dev])
    stage("ranking the open corpus (dense, dense+Q1-SPLADE RRF) to depth 20")
    pools, seeds, chk = {}, {arm: {} for arm in ARMS}, {"dense": 0, "q1s": 0, "dense_osm": 0, "q1s_osm": 0}
    for j, q in enumerate(dev):
        qid = str(q["id"])
        dense = P @ np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        q1s = np.asarray((S_open @ Q1s_q[j].T).todense()).ravel()
        fuse = 1.0 / (60 + minrank(dense)) + 1.0 / (60 + minrank(q1s))
        D, Q = ranked_top(dense, ids, qid, DEPTH), ranked_top(fuse, ids, qid, DEPTH)
        pool = D + [i for i in Q if i not in set(D)]
        pools[qid] = pool
        dn = min_max_normalize([float(dense[i]) for i in pool])
        dsc = dict(zip(pool, dn))
        seeds["dense"][qid] = [[i, dsc[i]] for i in D[:10]]
        seeds["q1s"][qid] = [[i, float(fuse[i])] for i in Q[:10]]
        for arm, top, sk in (("dense", D, "dense"), ("q1s", Q, "rrf_Q1s")):
            chk[arm] += [ids[i] for i in top[:10]] == [x.split("##")[1] for x, _ in saved[sk][qid]]
            chk[arm + "_osm"] += [ids[i] for i in top[:10]] == osm[arm][qid]["top10"]
    stage(f"open top-10 = open_seeds_dev / seeds.json open lists: {chk}")
    if any(v != 200 for v in chk.values()):
        sys.exit("open top-10 lists do not reproduce; stopping")

    # KG-64 record per pool passage (hard folder, then base folder)
    raw = raw_keys(dev)
    hard, base = KGFolder(HARD_KG), KGFolder(BASE_KG)
    uniq = sorted(set().union(*map(set, pools.values())))
    devkeys = set(raw) | {k for v in raw.values() for k in v}
    status, todo_r, todo_g = {}, [], []
    for i in uniq:
        c = corpus[i]
        dk, ck = node_of(c)
        hit = lookup(c, dk, hard, raw)
        src = "hard"
        if hit is None:
            hit, src = lookup(c, dk, base, raw), "base"
        if hit is None:
            src = "todo"
            if c["source"] == "ragmini":
                todo_r.append(i)
            else:
                todo_g.append(dict(corpus_id=c["id"], doc_key=dk, chunk_key=md5_12(c["text"]), text=c["text"],
                                   dev_gold=c["id"][5:] in devkeys))
        status[ids[i]] = dict(src=src, doc_key=dk, key=hit[0] if hit else None, n_trip=len(hit[1]) if hit else None)
    if any(g["chunk_key"] != g["corpus_id"][5:] for g in todo_g):
        sys.exit("gold corpus id is not md5 of its text")
    # rag-mini texts: the extractor reads rag-mini-bioasq from HF; must equal the corpus text the runs use
    from kg_rag_distractor import load_ragmini_corpus
    lookup_hf, _ = load_ragmini_corpus()
    rid = lambda i: int(ids[i].split("_", 1)[1])
    text_mismatch = sum(lookup_hf[rid(i)].strip() != corpus[i]["text"] for i in todo_r)  # corpus.jsonl stores stripped text
    text_ws_only = sum(lookup_hf[rid(i)] != corpus[i]["text"] for i in todo_r) - text_mismatch
    kq = min(range(len(dev)), key=lambda j: (len(dev[j]["snippets"]), j))  # the extractor's carrier question
    dist = {str(dev[kq]["id"]): [rid(i) for i in todo_r]}
    meta = dict(commit=commit, depth=DEPTH, checks=chk, n_unique=len(uniq), mean_pool=float(np.mean([len(p) for p in pools.values()])),
                todo_ragmini=len(todo_r), todo_gold=len(todo_g), todo_gold_dev=sum(g["dev_gold"] for g in todo_g),
                ragmini_text_mismatch=text_mismatch, ragmini_text_ws_only=text_ws_only, carrier=dict(index=kq, qid=str(dev[kq]["id"]), n_snippets=len(dev[kq]["snippets"])),
                src_counts={s: sum(v["src"] == s for v in status.values()) for s in ("hard", "base", "todo")})
    stage(f"pool: {json.dumps(meta)}")
    if text_mismatch:
        sys.exit("rag-mini corpus text differs from the HF passage for passages to extract; stopping")
    json.dump(dist, open(f"{a.run_dir}/extract_ragmini_distractors.json", "x"))
    json.dump(todo_g, open(f"{a.run_dir}/extract_gold_todo.json", "x"))
    json.dump(dict(meta=meta, pools={q: [ids[i] for i in p] for q, p in pools.items()},
                   seeds={arm: {q: [[ids[i], s] for i, s in v] for q, v in seeds[arm].items()} for arm in ARMS},
                   status=status), open(path, "x"))
    stage(f"wrote {path}, extract_ragmini_distractors.json (carrier dev index {kq}), extract_gold_todo.json")


# ------------------------------------------------------------------ stage: extract_gold
def stage_extract_gold(a, dev, commit):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from llama_index.llms.openai_like import OpenAILike
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))
    from extract_kg_bioasq_kg64 import extract_triplets, load_existing  # unchanged (ce5ca3b)

    assert a.out_kg == OPEN_KG and os.path.isdir(OPEN_KG), "gold extraction only into the new open folder (created by the rag-mini step)"
    todo = [g for g in json.load(open(f"{a.run_dir}/extract_gold_todo.json"))
            if g["chunk_key"] not in load_existing(OPEN_KG, g["doc_key"])]
    stage(f"gold passages to extract: {len(todo)} (texts from corpus.jsonl)")
    llm = OpenAILike(model="meta-llama/Llama-3.1-8B-Instruct", api_base="http://127.0.0.1:8000/v1", api_key="dummy",
                     is_chat_model=True, request_timeout=120, temperature=0.0, max_tokens=64)
    t0, done, empty, failed = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(extract_triplets, llm, g["text"]): g for g in todo}
        for fut in as_completed(futs):
            g = futs[fut]
            try:
                trip = fut.result()
            except Exception as e:  # noqa: BLE001 -- as the extractor: log, skip, retried on the next run
                failed += 1
                stage(f"Failed {g['doc_key']}/{g['chunk_key']}: {e}")
                continue
            empty += not trip
            ex = load_existing(OPEN_KG, g["doc_key"])
            ex[g["chunk_key"]] = trip
            with open(f"{OPEN_KG}/{g['doc_key']}.json", "w") as f:
                json.dump(ex, f)
            done += 1
    stage(f"gold: extracted {done}, no triplets {empty}, failed {failed} in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ stage: coverage
def stage_coverage(a, dev, commit):
    from open_step0 import load_corpus
    P = json.load(open(f"{a.run_dir}/pool.json"))
    out = f"{a.run_dir}/open_kg.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    rep = open(a.report).read()
    if "## Open KG-64 triplet coverage" in rep:
        sys.exit("coverage section already present")
    corpus, _ = load_corpus(f"{a.open_dir}/corpus.jsonl")
    by_id = {c["id"]: c for c in corpus}
    raw = raw_keys(dev)
    new = KGFolder(OPEN_KG)
    st, missing = P["status"], []
    kg, src_new = {}, {"ragmini": [0, 0], "gold": [0, 0]}  # [n, empty]
    for cid, s in st.items():
        c = by_id[cid]
        if s["src"] == "todo":
            hit = lookup(c, s["doc_key"], new, raw)
            if hit is None:
                missing.append(cid)
                continue
            src_new[c["source"]][0] += 1
            src_new[c["source"]][1] += not hit[1]
            s.update(src="open", key=hit[0], n_trip=len(hit[1]))
            trip = hit[1]
        else:
            trip = KGFolder(HARD_KG if s["src"] == "hard" else BASE_KG).get(s["doc_key"])[s["key"]]
        kg.setdefault(s["doc_key"], {})[cid] = trip
    if missing:
        sys.exit(f"{len(missing)} pool passages still have no extraction record: {missing[:5]}")
    # by-product: the carrier question's gold snippets, extracted again by the rag-mini step
    from pools import build_pool
    car = dev[P["meta"]["carrier"]["index"]]
    hardk, same, n_bp = KGFolder(HARD_KG), 0, 0
    for dk, ck, _ in build_pool(car, [], {}):
        nk = new.get(dk)
        if ck in nk:
            n_bp += 1
            same += sorted(map(tuple, nk[ck])) == sorted(map(tuple, hardk.get(dk).get(ck, [["<absent>"] * 3])))
    qids = [str(q["id"]) for q in dev]
    seeds = P["seeds"]
    has = lambda cid: bool(st[cid]["n_trip"])
    before = lambda cid: st[cid]["src"] != "open" and bool(st[cid]["n_trip"])
    S = json.load(open(f"{a.q1s_dir}/seeds.json"))["seed_metrics"]
    mean = lambda xs: float(np.mean(xs))
    L = ["## Open KG-64 triplet coverage (before any answer run)", "",
         f"Code: `code/tools/open_kg_dev.py` at commit `{commit}`. Pool: {P['meta']['mean_pool']:.1f} passages / q "
         f"({P['meta']['n_unique']} unique over 200 q). Open top-10 of both arms = open_seeds_dev.json 200/200.", "",
         f"- Extraction records before: {P['meta']['src_counts']['hard']} from `extract_subkgs_hard`, {P['meta']['src_counts']['base']} only in `extract_subkgs`, "
         f"{P['meta']['src_counts']['todo']} with none.",
         f"- New in `extract_subkgs_open/`: rag-mini {src_new['ragmini'][0]} (extractor ce5ca3b, unchanged; {src_new['ragmini'][1]} with no triplets), "
         f"gold {src_new['gold'][0]} (extract_triplets wrapper, corpus text; {src_new['gold'][1]} with no triplets; "
         f"{P['meta']['todo_gold_dev']} of them dev gold, {P['meta']['todo_gold'] - P['meta']['todo_gold_dev']} non-dev gold).",
         f"- By-product: the extractor's carrier question (dev index {P['meta']['carrier']['index']}, {P['meta']['carrier']['n_snippets']} gold snippet(s)) "
         f"had its gold snippets extracted again into the new folder: {n_bp} chunk(s), identical to `extract_subkgs_hard` for {same}; not used "
         "(the hard-folder record takes precedence).",
         f"- rag-mini texts: the extractor reads the HF passage; it equals the corpus.jsonl text the runs use after stripping for all "
         f"{P['meta']['todo_ragmini']} extracted passages ({P['meta'].get('ragmini_text_ws_only', 0)} differ only by surrounding whitespace, which corpus.jsonl strips).",
         "- Every pool passage now has an extraction record (possibly empty).", "",
         "| Seeds | Setting B: seed chunks with triplets / 10 | open: seeds with triplets / 10, before → after extraction | open: q with all 10 seeds with triplets | open pool: passages with triplets / q, before → after |",
         "|---|---|---|---|---|"]
    cov = {}
    for arm, nm in (("dense", "dense"), ("q1s", "dense+Q1-SPLADE RRF")):
        sb = mean([S[arm][q]["kg_seeds"] for q in qids])
        bf = mean([sum(before(c) for c, _ in seeds[arm][q]) for q in qids])
        af = mean([sum(has(c) for c, _ in seeds[arm][q]) for q in qids])
        full = sum(all(has(c) for c, _ in seeds[arm][q]) for q in qids)
        pb = mean([sum(before(c) for c in P["pools"][q]) for q in qids])
        pa = mean([sum(has(c) for c in P["pools"][q]) for q in qids])
        cov[arm] = dict(setting_b=sb, open_before=bf, open_after=af, full=full, pool_before=pb, pool_after=pa)
        L.append(f"| {nm} | {sb:.2f} | {bf:.2f} → {af:.2f} | {full}/200 | {pb:.1f} → {pa:.1f} (of {P['meta']['mean_pool']:.1f}) |")
    L.append("")
    json.dump(dict(meta=dict(commit=commit, src_new=src_new, byproduct=dict(n=n_bp, identical=same), coverage=cov),
                   kg=kg, status=st), open(out, "x"))
    with open(a.report, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    stage("coverage: " + json.dumps(cov))
    print("\n".join(L))


# ------------------------------------------------------------------ stage: answers
def stage_answers(a, dev, commit):
    from types import SimpleNamespace
    from FlagEmbedding import FlagReranker
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore
    import kg_rag_distractor as K
    from open_step0 import load_corpus
    from retrievers import dedup_chunks

    hs = hashseed()
    if hs != "0":
        sys.exit("run with PYTHONHASHSEED=0 (KG2RAG context selection depends on it)")
    name = f"open_kg_{a.arm}_h{hs}"
    path = f"{a.run_dir}/{name}.json"
    if os.path.exists(path):
        stage(f"SKIP {name} (exists)")
        return
    if os.path.exists(path + ".partial"):
        sys.exit(f"{path}.partial exists from an earlier attempt; inspect it, then move it away")
    P = json.load(open(f"{a.run_dir}/pool.json"))
    G = json.load(open(f"{a.run_dir}/open_kg.json"))
    corpus, _ = load_corpus(f"{a.open_dir}/corpus.jsonl")
    by_id = {c["id"]: c for c in corpus}

    def nid(cid):
        dk, ck = node_of(by_id[cid])
        return f"{dk}##{ck}"
    cands = {q: [(*node_of(by_id[c]), by_id[c]["text"]) for c in p] for q, p in P["pools"].items()}
    seeds = {q: [(nid(c), s) for c, s in v] for q, v in P["seeds"][a.arm].items()}

    class FixedSeeds(BaseRetriever):
        """The arm's open top-10 (pool nodes, pipeline-style scores); the pipeline calls retrieve() as usual."""

        def __init__(self, doc_chunks, items):
            by = {n.id_: n for n in dedup_chunks(doc_chunks)}
            self.items = [(by[i], s) for i, s in items]
            super().__init__()

        def _retrieve(self, query_bundle):
            return [NodeWithScore(node=n, score=float(s)) for n, s in self.items]

    args = SimpleNamespace(llm_model=a.llm_model, llm_api_base=a.llm_api_base, llm_timeout=200, max_tokens=256,
                           embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cuda", retriever=f"open_{a.arm}", top_k=10,
                           alpha=0.5, rrf_k=60, use_tpt=False, no_kg=False, expansion="entity+siblings",
                           n_distractors=15, checkpoint_every=20, result_path=path, rerank_batch_size=a.rerank_bs)
    stage(f"START {name} open KG2RAG arm={a.arm} RERANK_BS={a.rerank_bs} -> {path}")
    K.init_models(args)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=a.rerank_bs)
    K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    K.build_retriever = lambda name_, index, doc_chunks, top_k, *, qid, **kw: FixedSeeds(doc_chunks, seeds[str(qid)])
    t0 = time.time()
    pred = K.predict(args, dev, G["kg"], reranker, None, None)
    pred["meta"] = dict(pythonhashseed=int(hs), arm=a.arm, commit=commit, rerank_bs=a.rerank_bs,
                        kg="extract_subkgs_hard (read only) + extract_subkgs_open", pool="dense top-20 U Q1s-RRF top-20")
    K.write_json(pred, path)
    same = sum(pred["seed_docs"][str(q["id"])] == doc_list([i for i, _ in seeds[str(q["id"])]]) for q in dev)
    empty = sum(not v for v in pred["answer"].values())
    info = dict(name=name, pythonhashseed=int(hs), commit=commit, rerank_bs=a.rerank_bs, seconds=round(time.time() - t0),
                seeds_match=same, empty=empty)
    json.dump(info, open(f"{a.run_dir}/{name}.info.json", "x"))
    stage(f"DONE {name}: {info}")
    if same != 200:
        sys.exit(3)


# ------------------------------------------------------------------ stage: score
def stage_score(a, dev, commit):
    from scipy.stats import binomtest, wilcoxon
    from normalised_sacc import sacc_normalised
    rep = open(a.report).read()
    if "## Open KG-64 triplet coverage" not in rep or "## Final table" in rep:
        sys.exit("coverage section must be present and results absent")
    out = f"{a.run_dir}/perq.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    S = json.load(open(f"{a.q1s_dir}/seeds.json"))
    SET = {"B": dict(title="Setting B (hard distractors)", sm=S["seed_metrics"],
                     files={"dense": f"{a.q1s_dir}/B_kg_dense_h0.json", "q1s": f"{a.q1s_dir}/B_kg_q1s_h0.json"}),
           "open": dict(title="Open retrieval", sm=S["open_seed_metrics"],
                        files={"dense": f"{a.run_dir}/open_kg_dense_h0.json", "q1s": f"{a.run_dir}/open_kg_q1s_h0.json"})}
    for s in SET.values():
        for f in s["files"].values():
            if json.load(open(f))["meta"]["pythonhashseed"] != 0:
                sys.exit(f"{f}: not PYTHONHASHSEED 0")

    def per_q(path):
        pred = json.load(open(path))["answer"]
        o = {}
        for q in qids:
            ents, just = E.parse_response(pred[q])
            s_, l_, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            r = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            o[q] = dict(s=s_, n=sacc_normalised(ents, gold[q]["exact_answer"]), l=l_, r=r, empty=not pred[q])
        return o

    def mcn(d, m):
        ao = sum(m[q] and not d[q] for q in d)
        do = sum(d[q] and not m[q] for q in d)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)

    mean = lambda xs: sum(xs) / len(xs)
    R, T, rows = {}, [], {}
    for sk, s in SET.items():
        ab = [q for q in qids if "hit" in s["sm"]["dense"][q]]
        ret = {arm: {"h5": {q: s["sm"][arm][q]["hit"]["5"] for q in ab}, "h10": {q: s["sm"][arm][q]["hit"]["10"] for q in ab},
                     "rr": {q: s["sm"][arm][q]["rr"] for q in ab}} for arm in ARMS}
        R[sk] = {arm: per_q(s["files"][arm]) for arm in ARMS}
        resp = {arm: {k: mean([R[sk][arm][q][k] for q in qids if R[sk][arm][q][k] is not None]) for k in "snlr"} for arm in ARMS}
        retm = {arm: {k: mean(list(ret[arm][k].values())) for k in ("h5", "h10", "rr")} for arm in ARMS}
        rows[sk] = dict(n_ab=len(ab), resp=resp, retm=retm,
                        empty={arm: sum(R[sk][arm][q]["empty"] for q in qids) for arm in ARMS})
        for key, lab in (("h5", "seed Hit@5"), ("h10", "seed Hit@10")):
            ao, do, pv = mcn(ret["dense"][key], ret["q1s"][key])
            T.append(dict(set=sk, lab=lab, d=100 * (retm["q1s"][key] - retm["dense"][key]), ao=ao, do=do, test=f"McNemar exact ({len(ab)} q)", p=pv))
        rd = [ret["q1s"]["rr"][q] - ret["dense"]["rr"][q] for q in ab]
        T.append(dict(set=sk, lab="seed MRR@10", d=100 * (retm["q1s"]["rr"] - retm["dense"]["rr"]), ao=sum(x > 0 for x in rd),
                      do=sum(x < 0 for x in rd), test=f"Wilcoxon ({sum(x != 0 for x in rd)} non-zero of {len(ab)})",
                      p=float(wilcoxon(rd).pvalue) if any(rd) else 1.0))
        for key, lab in (("s", "strict SAcc"), ("n", "normalised SAcc"), ("l", "LAcc")):
            ao, do, pv = mcn({q: R[sk]["dense"][q][key] for q in qids}, {q: R[sk]["q1s"][q][key] for q in qids})
            T.append(dict(set=sk, lab=lab, d=100 * (resp["q1s"][key] - resp["dense"][key]), ao=ao, do=do, test="McNemar exact (200 q)", p=pv))
        both = [q for q in qids if R[sk]["dense"][q]["r"] is not None and R[sk]["q1s"][q]["r"] is not None]
        diff = [R[sk]["q1s"][q]["r"] - R[sk]["dense"][q]["r"] for q in both]
        T.append(dict(set=sk, lab="ROUGE-2 F1", d=100 * (resp["q1s"]["r"] - resp["dense"]["r"]), ao=sum(x > 0 for x in diff),
                      do=sum(x < 0 for x in diff), test=f"Wilcoxon ({len(both)} pairs)", p=float(wilcoxon(diff).pvalue) if any(diff) else 1.0))
    order = sorted(range(len(T)), key=lambda i: T[i]["p"])
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(T) - rank) * T[i]["p"]))
        T[i]["holm"] = run_max
    # Setting B rows must equal the earlier final table (q1splade_full_dev.md, 96c4f01)
    expB = {"dense": (0.855, 0.931, 0.717, 0.475, 0.510, 0.590, 0.223), "q1s": (0.897, 0.945, 0.791, 0.480, 0.510, 0.615, 0.219)}
    gotB = {arm: tuple(round(x, 3) for x in (*[rows["B"]["retm"][arm][k] for k in ("h5", "h10", "rr")], *[rows["B"]["resp"][arm][k] for k in "snlr"])) for arm in ARMS}
    okB = gotB == expB
    info = {arm: json.load(open(f"{a.run_dir}/open_kg_{arm}_h0.info.json")) for arm in ARMS}
    cov = json.load(open(f"{a.run_dir}/open_kg.json"))["meta"]["coverage"]

    NM = {("B", "dense"): "1 Setting B, dense (`B_kg_dense_h0`, reused)", ("B", "q1s"): "2 Setting B, dense+Q1-SPLADE RRF (`B_kg_q1s_h0`, reused)",
          ("open", "dense"): "3 Open, dense (`open_kg_dense_h0`)", ("open", "q1s"): "4 Open, dense+Q1-SPLADE RRF (`open_kg_q1s_h0`)"}
    L = ["## Final table — KG2RAG mode, PYTHONHASHSEED 0", "",
         f"Code: `code/tools/open_kg_dev.py` at commit `{commit}`. KG2RAG mode = KG-64 triplets + entity+siblings expansion, GraphFilter, "
         "frozen reader (Llama-3.1-8B-Instruct via vLLM 0.72, temperature 0, max_tokens 256, QA_PROMPT, bge-reranker-large, RERANK_BS 8), k = 10, "
         "PYTHONHASHSEED 0 (in each file's `meta.pythonhashseed`). Setting B runs reused from `q1splade_full/` (ffc9daa); open runs new.", "",
         "### Checks", "",
         f"- Open runs: seed docs = the arm's open top-10 {info['dense']['seeds_match']}/200 (dense), {info['q1s']['seeds_match']}/200 (Q1s); "
         f"empty answers {info['dense']['empty']} / {info['q1s']['empty']}; {info['dense']['seconds']} s / {info['q1s']['seconds']} s at RERANK_BS {info['dense']['rerank_bs']} / {info['q1s']['rerank_bs']}.",
         f"- Setting B rows equal the earlier final table in q1splade_full_dev.md (0.855/0.931/0.717, 0.475/0.510/0.590/0.223 and "
         f"0.897/0.945/0.791, 0.480/0.510/0.615/0.219): {'yes' if okB else 'NO: ' + json.dumps(gotB)}.",
         f"- Open seed triplet coverage (from the coverage section): dense {cov['dense']['open_after']:.2f} / 10, Q1s {cov['q1s']['open_after']:.2f} / 10 "
         f"(Setting B {cov['dense']['setting_b']:.2f} / {cov['q1s']['setting_b']:.2f}).", "",
         f"### Table 1 — retrieval (answer-bearing questions: Setting B n = {rows['B']['n_ab']}, doc-level; open n = {rows['open']['n_ab']}, containment labels) and response (all 200)", "",
         "| Run | seed Hit@5 | seed Hit@10 | seed MRR@10 | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2 F1 |",
         "|---|---|---|---|---|---|---|---|"]
    for sk in SET:
        for arm in ARMS:
            m, r = rows[sk]["retm"][arm], rows[sk]["resp"][arm]
            L.append(f"| {NM[(sk, arm)]} | {m['h5']:.3f} | {m['h10']:.3f} | {m['rr']:.3f} | {r['s']:.3f} | {r['n']:.3f} | {r['l']:.3f} | {r['r']:.3f} |")
    L += ["", "Δ = dense+Q1-SPLADE RRF − dense in points (MRR@10 ×100). arm-only / dense-only = discordant questions (McNemar) or questions "
          "where the arm / dense is higher (Wilcoxon). Holm over all 14 tests (2 settings × 7 metrics), as pre-declared.", ""]
    for sk, s in SET.items():
        L += [f"### Table 2{'a' if sk == 'B' else 'b'} — {s['title']}: dense+Q1-SPLADE RRF vs dense", "",
              "| Metric | Δ (points) | arm-only / dense-only | test | p | Holm p (14 tests) |", "|---|---|---|---|---|---|"]
        for t in [t for t in T if t["set"] == sk]:
            L.append(f"| {t['lab']} | {t['d']:+.1f} | {t['ao']} / {t['do']} | {t['test']} | {t['p']:.3f} | {t['holm']:.3f} |")
        L.append("")
    prim = {sk: next(t for t in T if t["set"] == sk and t["lab"] == "strict SAcc") for sk in SET}
    L += ["### Primary comparison (pre-declared)", ""]
    for sk, t in prim.items():
        L.append(f"- {SET[sk]['title']}: strict SAcc {rows[sk]['resp']['q1s']['s']:.3f} vs {rows[sk]['resp']['dense']['s']:.3f} "
                 f"(Δ {t['d']:+.1f} points; {t['ao']} arm-only / {t['do']} dense-only; McNemar p = {t['p']:.3f}, Holm p = {t['holm']:.3f}).")
    L.append("")
    json.dump(dict(meta=dict(commit=commit, setting_b_check=okB, info=info), perq=R, tests=T, rows=rows), open(out, "x"))
    with open(a.report, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))
    if not okB:
        sys.exit(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("pool", "extract_gold", "coverage", "answers", "score"), required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--rerank_bs", type=int, default=8)
    p.add_argument("--report", default=f"{M}/output/bioasq/lexical/answers/kg_final_dev.md")
    p.add_argument("--run_dir", default=f"{M}/output/bioasq/lexical/answers/kg_final")
    p.add_argument("--q1s_dir", default=f"{M}/output/bioasq/lexical/answers/q1splade_full")
    p.add_argument("--ans_dir", default=f"{M}/output/bioasq/lexical/answers")
    p.add_argument("--lex_dir", default=f"{M}/output/bioasq/lexical")
    p.add_argument("--open_dir", default=f"{M}/output/bioasq/open")
    p.add_argument("--out_kg", default=OPEN_KG)
    p.add_argument("--data_dir", default="../data/bioasq")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    if a.stage == "answers" and not a.arm:
        p.error("--arm is required for --stage answers")
    commit = git_commit(os.path.dirname(os.path.abspath(__file__)))
    dev = json.load(open(f"{a.data_dir}/dev_200.json"))
    stage(f"open_kg_dev stage={a.stage} arm={a.arm} commit={commit}")
    {"pool": stage_pool, "extract_gold": stage_extract_gold, "coverage": stage_coverage,
     "answers": stage_answers, "score": stage_score}[a.stage](a, dev, commit)


if __name__ == "__main__":
    main()
