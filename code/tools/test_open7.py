"""Open-retrieval TEST rerun at the supervisor's request (see output/bioasq/test_open7/test_open7.md): all 7 configurations
with ONE shared pool per question (union of the 7 configurations' top-20). Branch test/open7 from test/open bea0b23.
KG2RAG mode, PYTHONHASHSEED 0 in every stage, context-window fix, --overflow_fallback on, frozen reader, vLLM 0.72.
From code/ (vllm_test env):
    python tools/test_open7.py --stage seeds          # GPU encoders, no vLLM: seeds x2, re-checks, shared pools, KG status, split bound
    [driver, vLLM: --stage extract_gold, then preprocess/extract_kg_bioasq_kg64.py (ce5ca3b) for the rag-mini passages]
    python tools/test_open7.py --stage coverage       # GPU reranker, no vLLM: KG dict, coverage, exact split check (+ fallback)
    python tools/test_open7.py --stage answers --run R   # vLLM; R in RUNS
    python tools/test_open7.py --stage timing         # vLLM: live corpus retrieval + KG chain + reader, 5 warm-up + 100 questions
    CUDA_VISIBLE_DEVICES="" python tools/test_open7.py --stage latency   # CPU query latency, 7 configurations
    python tools/test_open7.py --stage score          # CPU: results table, cost table, internal statistics
Seeds (corpus level, the test_open rule extended to 7 configurations): dense = cached corpus embeddings (MiniLM
open_minilm.npy, mxbai corpus_emb.npy, MedCPT open_medcpt.npy = its article encoder) @ the query embedding (HFEnc / the
MedCPT query encoder of embedders.py), top by open_corpus.ranked_top (score, MD5 tie-break), seed score = min-max over the
shared pool; +BM25 = RRF k 60 over minrank(dense) and minrank(lexical), lexical = rank_bm25 BM25Okapi
(output/bioasq/open/bm25.pkl) or bm25s (retrievers.BM25sScorer over the same tokens), seed score = the RRF sum. Labels =
test_open's labels_test.json (read only). Outputs in output/bioasq/test_open7/ (never overwritten); output/bioasq/test_open/
is read only.
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402
import test_final as TF  # noqa: E402  (stage, xopen, git_commit, base_args, fixed_retriever)
from open_corpus import KGFolder, lookup, md5_12, node_of, raw_keys  # noqa: E402

M = TF.M
RD = f"{M}/output/bioasq/test_open7"
REP = f"{RD}/test_open7.md"
OLD = f"{M}/output/bioasq/test_open"  # read only
OPEN = f"{M}/output/bioasq/open"
EA = f"{M}/output/bioasq/embedders"
TEST, DEV = f"{M}/data/bioasq/test_1400.json", f"{M}/data/bioasq/dev_200.json"
KGD = f"{M}/data/bioasq/kgs"
NEW_KG = f"{KGD}/extract_subkgs_open_test"  # existing files read only; new files added
FOLDERS = [f"{KGD}/{d}" for d in ("extract_subkgs_hard", "extract_subkgs", "extract_subkgs_open", "extract_subkgs_open2")] + [NEW_KG]
RUNS = ("mxbai_dense", "mxbai_bm25", "medcpt_dense", "medcpt_bm25", "minilm_dense", "minilm_bm25", "minilm_bm25s")  # table order
POOL_ORDER = ("minilm_dense", "minilm_bm25", "mxbai_dense", "mxbai_bm25", "medcpt_dense", "medcpt_bm25", "minilm_bm25s")
OLD_RUNS = ("minilm_dense", "minilm_bm25", "mxbai_dense")  # the runs of test_open
CFG = {"mxbai_dense": ("mxbai", None), "mxbai_bm25": ("mxbai", "rank_bm25"), "medcpt_dense": ("medcpt", None),
       "medcpt_bm25": ("medcpt", "rank_bm25"), "minilm_dense": ("minilm", None), "minilm_bm25": ("minilm", "rank_bm25"),
       "minilm_bm25s": ("minilm", "bm25s")}
NAME = {"mxbai_dense": "mxbai dense only", "mxbai_bm25": "mxbai+BM25 (rank_bm25) RRF", "medcpt_dense": "MedCPT dense only",
        "medcpt_bm25": "MedCPT+BM25 (rank_bm25) RRF", "minilm_dense": "MiniLM dense only", "minilm_bm25": "MiniLM+BM25 (rank_bm25) RRF",
        "minilm_bm25s": "MiniLM+BM25 (bm25s) RRF"}
NOTE = '"Rerun at the supervisor\'s request (24 Nov) after the main open-retrieval test. All 7'
DEPTH = 20
TIMING_Q = (5, 105)  # test[0:5] warm-up, test[5:105] timed (= test_final)
stage, xopen = TF.stage, TF.xopen


def reenable_logging():
    logging.disable(logging.NOTSET)  # keep the OVERFLOW-FALLBACK lines visible


def load_corpus():
    with open(f"{OPEN}/corpus.jsonl") as f:
        f.readline()
        return [json.loads(l) for l in f]


def report(lines):
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def corpus_mats():
    return {"minilm": np.load(f"{EA}/cache/open_minilm.npy"), "mxbai": np.load(f"{OPEN}/corpus_emb.npy"),
            "medcpt": np.load(f"{EA}/cache/open_medcpt.npy")}


def bm25s_scorer(corpus):
    from retrievers import BM25sScorer, tokenize
    return BM25sScorer([tokenize(c["text"]) for c in corpus])


def bm25s_scores(bs, qt):
    known = [w for w in qt if w in bs.model.vocab_dict]  # = BM25sScorer.get_scores (OOV tokens score 0), as an array
    return np.asarray(bs.model.get_scores(known), dtype=np.float64) if known else np.zeros(bs.n)


def medcpt_query(device):
    """embedders.MedCPT with the query encoder only (the article side is the cached corpus matrix); .q() unchanged."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from embedders import MedCPT
    m = MedCPT.__new__(MedCPT)
    m.t, m.device = torch, device
    m.qt = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
    m.qm = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(device).eval()
    return m


def medcpt_q_cpu(m, text):  # = MedCPT._run for one query, on the CPU
    with m.t.no_grad():
        enc = m.qt([text], truncation=True, padding=True, return_tensors="pt", max_length=64)
        return m.qm(**enc).last_hidden_state[:, 0, :].float().numpy()[0]


def encoder(e, device="cuda"):
    from embedders import EMB, HFEnc
    return medcpt_query(device) if e == "medcpt" else HFEnc(EMB[e], None if e == "mxbai" else 64, device)


def fuse(d, lx):
    """RRF k 60 over minrank(dense) and minrank(lexical) (= test_open's MiniLM+BM25 expression)."""
    from open_corpus import minrank
    return 1.0 / (60 + minrank(d)) + 1.0 / (60 + minrank(lx))


def arm_scores(dense, lexv, runs):
    """Per configuration in `runs` the corpus score vector: dense scores, or fuse(dense, lexical)."""
    return {r: dense[CFG[r][0]] if CFG[r][1] is None else fuse(dense[CFG[r][0]], lexv[CFG[r][1]]) for r in runs}


# ------------------------------------------------------------------ seeds
def corpus_lists(qs, encs, ids, rb, bs, runs, device="cuda"):
    """Per question: top-20 index lists of `runs` and their scores for the passages in the union of the lists."""
    from open_corpus import ranked_top
    from retrievers import tokenize
    P = corpus_mats()
    Q = {}
    for e in encs:
        enc = encoder(e, device)
        Q[e] = enc.q([q["body"] for q in qs])
        del enc
    out = {}
    for j, q in enumerate(qs):
        qid = str(q["id"])
        qt = tokenize(q["body"])
        need = {CFG[r][1] for r in runs}
        lexv = {}
        if "rank_bm25" in need:
            lexv["rank_bm25"] = np.asarray(rb.get_scores(qt), dtype=np.float64)
        if "bm25s" in need:
            lexv["bm25s"] = bm25s_scores(bs, qt)
        sc = arm_scores({e: P[e] @ Q[e][j] for e in encs}, lexv, runs)
        o = {r: ranked_top(sc[r], ids, qid, DEPTH) for r in runs}
        keep = sorted({i for r in runs for i in o[r]})  # scores kept for the pool passages only (memory)
        o["sc"] = {r: {i: float(sc[r][i]) for i in keep} for r in runs}
        out[qid] = o
    return out


def shared_pools_and_seeds(L, qs, ids):
    """Shared pool per question = union of the 7 configurations' top-20 (POOL_ORDER, first occurrence); seeds = each
    configuration's top-10 with its seed score (dense: min-max over the shared pool; +BM25: the corpus-level RRF sum)."""
    from retrievers import min_max_normalize
    pools, seeds = {}, {r: {} for r in RUNS}
    for q in qs:
        qid = str(q["id"])
        pool = []
        for r in POOL_ORDER:
            pool += [i for i in L[qid][r] if i not in pool]
        pools[qid] = [ids[i] for i in pool]
        for r in RUNS:
            sc = L[qid]["sc"][r]
            if CFG[r][1]:
                seeds[r][qid] = [[ids[i], sc[i]] for i in L[qid][r][:10]]
            else:
                mm = dict(zip(pool, min_max_normalize([sc[i] for i in pool])))
                seeds[r][qid] = [[ids[i], float(mm[i])] for i in L[qid][r][:10]]
    return pools, seeds


def stage_seeds(a, test, commit):
    import pickle
    import torch
    from types import SimpleNamespace
    from llama_index.core import PromptTemplate, Settings
    import kg_rag_distractor as K
    reenable_logging()

    out = f"{RD}/seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    if NOTE not in open(REP).read().split("\n")[2]:
        sys.exit("the dated note must be at the top of the report")
    corpus = load_corpus()
    ids = [c["id"] for c in corpus]
    by_id = {c["id"]: c for c in corpus}
    dev = json.load(open(DEV))
    LT = json.load(open(f"{OLD}/labels_test.json"))
    n_ab = sum(bool(v["containment_ab"]) for v in LT["labels"].values())
    stage(f"test labels = test_open's labels_test.json (read only, commit {LT['meta']['commit']}): {n_ab}/1400 with >= 1 containment answer-bearing passage")
    rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    bs = bm25s_scorer(corpus)

    # the seed rule re-checked on dev against the earlier dev open runs (top-10 ids; MiniLM+BM25 RRF scores exactly)
    d = corpus_lists(dev, ("minilm", "mxbai", "medcpt"), ids, rb, bs, ("minilm_dense", "minilm_bm25", "mxbai_dense", "medcpt_dense"))
    S0, SX = json.load(open(f"{EA}/answers/seeds.json"))["seedsO"], json.load(open(f"{EA}/answers/seeds_extra.json"))["seedsO"]
    top_ids = lambda L_, q, r: [ids[i] for i in L_[q][r][:10]]
    dchk = dict(minilm_dense=sum(top_ids(d, q, "minilm_dense") == [c for c, _ in S0["minilm"]["alone"][q]] for q in d),
                mxbai_dense=sum(top_ids(d, q, "mxbai_dense") == [c for c, _ in S0["mxbai"]["alone"][q]] for q in d),
                medcpt_dense=sum(top_ids(d, q, "medcpt_dense") == [c for c, _ in S0["medcpt"]["alone"][q]] for q in d),
                minilm_bm25=sum([[ids[i], d[q]["sc"]["minilm_bm25"][i]] for i in d[q]["minilm_bm25"][:10]] == SX["minilm"]["bm25"][q] for q in d))
    stage(f"seed rule re-check on dev vs the earlier dev open runs: {dchk} (no earlier dev open run exists for mxbai+BM25, MedCPT+BM25, MiniLM+bm25s)")
    if any(v != 200 for v in dchk.values()):
        sys.exit("the seed rule does not reproduce the dev open seeds; stopping")
    del d

    passes = [corpus_lists(test, ("minilm", "mxbai", "medcpt"), ids, rb, bs, RUNS) for _ in (1, 2)]  # fresh encoders each pass
    det = {r: sum(passes[0][q][r] == passes[1][q][r] and passes[0][q]["sc"][r] == passes[1][q]["sc"][r] for q in passes[0]) for r in RUNS}
    stage(f"determinism (pass 1 = pass 2, top-20 lists and scores): {det}")
    if any(v != 1400 for v in det.values()):
        sys.exit("seed lists not deterministic; stopping")
    L = passes[0]
    del passes
    pools, seeds = shared_pools_and_seeds(L, test, ids)
    # test_open's three runs must be reproduced: top-10 ids (RRF: ids + scores) and its pool = a prefix of the new pool
    OP = json.load(open(f"{OLD}/seeds.json"))
    ochk = {r: sum(([c for c, _ in seeds[r][q]] == [c for c, _ in OP["seeds"][r][q]]) if not CFG[r][1] else (seeds[r][q] == OP["seeds"][r][q])
                   for q in pools) for r in OLD_RUNS}
    ochk["pool_prefix"] = sum(pools[q][:len(OP["pools"][q])] == OP["pools"][q] for q in pools)
    stage(f"test_open reproduced (top-10 seeds; pool prefix): {ochk}")
    if any(v != 1400 for v in ochk.values()):
        sys.exit("test_open's seeds / pools are not reproduced; stopping")
    differ = {f"{r} vs {b}": sum([c for c, _ in seeds[r][q]] != [c for c, _ in seeds[b][q]] for q in pools)
              for r, b in (("mxbai_bm25", "mxbai_dense"), ("medcpt_bm25", "medcpt_dense"), ("minilm_bm25", "minilm_dense"),
                           ("minilm_bm25s", "minilm_dense"), ("minilm_bm25s", "minilm_bm25"))}
    stage(f"shared pools: mean {np.mean([len(p) for p in pools.values()]):.1f} passages / q (test_open: {OP['meta']['mean_pool']:.1f}); seed lists differ: {differ}")

    # KG-64 status of every pool passage (all existing files read only)
    raw = raw_keys(dev + test)
    preexisting = sorted(os.listdir(NEW_KG))
    folders = [KGFolder(d) for d in FOLDERS]
    uniq = sorted({c for p in pools.values() for c in p})
    status, todo_r, todo_g = {}, [], []
    for cid in uniq:
        c = by_id[cid]
        dk, _ = node_of(c)
        hit, src = None, None
        for d_, fo in zip(FOLDERS, folders):
            hit = lookup(c, dk, fo, raw)
            if hit is not None:
                src = os.path.basename(d_)
                break
        if hit is None:
            src = "todo"
            if c["source"] == "ragmini":
                todo_r.append(cid)
            else:
                todo_g.append(dict(corpus_id=cid, doc_key=dk, chunk_key=md5_12(c["text"]), text=c["text"]))
        status[cid] = dict(src=src, doc_key=dk, key=hit[0] if hit else None, n_trip=len(hit[1]) if hit else None)
    # new records go to NEW files only: no todo passage may map to a file that already exists in extract_subkgs_open_test
    pre_set = set(preexisting)
    clash = sorted(k for k in {status[c]["doc_key"] for c in todo_r} | {g["doc_key"] for g in todo_g} if f"{k}.json" in pre_set)
    if clash:
        sys.exit(f"{len(clash)} todo passages map to existing files in {NEW_KG} (would modify them): {clash[:5]}; stopping")
    lookup_hf, all_ids = K.load_ragmini_corpus()
    rid = lambda cid: int(cid.split("_", 1)[1])
    ws_bad = sum(lookup_hf[rid(c)].strip() != by_id[c]["text"] for c in todo_r)
    if ws_bad:
        sys.exit(f"{ws_bad} rag-mini texts differ from corpus.jsonl; stopping")

    # worst-case prompt bound: the 10 longest pool passages must fit one reader prompt, else the exact check after the KG
    K.init_models(SimpleNamespace(llm_model=a.llm_model, llm_api_base="http://127.0.0.1:9/v1", llm_timeout=200, max_tokens=256,
                                  embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cpu"))
    synth = K.get_response_synthesizer(response_mode=K.ResponseMode.COMPACT, text_qa_template=PromptTemplate(K.QA_PROMPT))
    tok = Settings.tokenizer
    at_risk = []
    for q in test:
        texts = sorted((by_id[c]["text"] for c in pools[str(q["id"])]), key=lambda t: -len(tok(t)))[:10]
        try:
            synth._make_compact_text_chunks(q["body"], [t + "\n" for t in texts])
        except RuntimeError:
            at_risk.append(str(q["id"]))
    meta = dict(commit=commit, pythonhashseed=os.environ.get("PYTHONHASHSEED"), labels=f"{OLD}/labels_test.json", n_containment_ab=n_ab,
                dev_seed_recheck=dchk, determinism=det, test_open_reproduced=ochk, seeds_differ=differ,
                mean_pool=float(np.mean([len(p) for p in pools.values()])), mean_pool_test_open=OP["meta"]["mean_pool"], n_unique_pool=len(uniq),
                src_counts={s: sum(v["src"] == s for v in status.values()) for s in sorted({v["src"] for v in status.values()})},
                todo_ragmini=len(todo_r), todo_gold=len(todo_g), gold_doc_files=len({g["doc_key"] for g in todo_g}),
                at_risk=at_risk, carrier=str(dev[0]["id"]), newkg_preexisting=preexisting)
    stage("seeds: " + json.dumps({k: v for k, v in meta.items() if k not in ("at_risk", "newkg_preexisting")})
          + f"; extract_subkgs_open_test files before: {len(preexisting)}; at-risk questions (10-longest bound): {len(at_risk)}")
    json.dump({str(dev[0]["id"]): [rid(c) for c in todo_r]}, xopen(f"{RD}/extract_ragmini_distractors.json"))
    json.dump(todo_g, xopen(f"{RD}/extract_gold_todo.json"))
    json.dump(dict(meta=meta, seeds=seeds, pools=pools, status=status), xopen(out))
    torch.cuda.empty_cache()
    stage(f"wrote {out}")


# ------------------------------------------------------------------ extract_gold (vLLM)
def stage_extract_gold(a, test, commit):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from llama_index.llms.openai_like import OpenAILike
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))
    from extract_kg_bioasq_kg64 import extract_triplets, load_existing  # unchanged (ce5ca3b)

    todo = json.load(open(f"{RD}/extract_gold_todo.json"))
    pre = set(json.load(open(f"{RD}/seeds.json"))["meta"]["newkg_preexisting"])
    reg = f"{RD}/extract_gold_newfiles.json"
    new_files = sorted({f"{g['doc_key']}.json" for g in todo})
    if set(new_files) & pre:
        sys.exit("a gold todo file already existed before this run; stopping (existing KG files are never modified)")
    if not os.path.exists(reg):  # first attempt: none of the files may exist
        if any(os.path.exists(f"{NEW_KG}/{f}") for f in new_files):
            sys.exit("a new gold file exists before the first attempt; stopping")
        json.dump(new_files, xopen(reg))
    elif json.load(open(reg)) != new_files:
        sys.exit("gold todo changed between attempts; stopping")
    todo = [g for g in todo if g["chunk_key"] not in load_existing(NEW_KG, g["doc_key"])]
    stage(f"gold passages to extract: {len(todo)} -> new files in {NEW_KG} (texts from corpus.jsonl)")
    llm = OpenAILike(model="meta-llama/Llama-3.1-8B-Instruct", api_base="http://127.0.0.1:8000/v1", api_key="dummy",
                     is_chat_model=True, request_timeout=120, temperature=0.0, max_tokens=64)  # = the extractor's settings
    t0, done, empty, failed = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(extract_triplets, llm, g["text"]): g for g in todo}
        for fut in as_completed(futs):
            g = futs[fut]
            try:
                trip = fut.result()
            except Exception as err:  # noqa: BLE001 -- as the extractor: log, skip, retried next attempt
                failed += 1
                stage(f"Failed {g['doc_key']}/{g['chunk_key']}: {err}")
                continue
            empty += not trip
            cur = load_existing(NEW_KG, g["doc_key"])
            cur[g["chunk_key"]] = trip
            with open(f"{NEW_KG}/{g['doc_key']}.json", "w") as f:
                json.dump(cur, f)
            done += 1
    stage(f"gold: extracted {done}, no triplets {empty}, failed {failed} in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ coverage + exact split check (no vLLM)
def build_cands(P, by_id):
    nid = lambda cid: "##".join(node_of(by_id[cid]))
    cands = {q: [(*node_of(by_id[c]), by_id[c]["text"]) for c in p] for q, p in P["pools"].items()}
    seeds = {r: {q: [[nid(c), s] for c, s in v] for q, v in P["seeds"][r].items()} for r in RUNS}
    return cands, seeds


def stage_coverage(a, test, commit):
    from types import SimpleNamespace
    from FlagEmbedding import FlagReranker
    from llama_index.core import PromptTemplate, Settings
    from llama_index.core.schema import NodeWithScore, QueryBundle
    import kg_rag_distractor as K
    from retrievers import dedup_chunks
    from util.kg_post_processor import GraphFilterPostProcessor, KGRetrievePostProcessor, NaivePostprocessor
    reenable_logging()

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    out = f"{RD}/open_kg.json"
    if os.path.exists(out) or "## KG-64 coverage" in open(REP).read():
        sys.exit("coverage already done; refusing")
    P = json.load(open(f"{RD}/seeds.json"))
    m = P["meta"]
    corpus = load_corpus()
    by_id = {c["id"]: c for c in corpus}
    dev = json.load(open(DEV))
    raw = raw_keys(dev + test)
    folders = {os.path.basename(d): KGFolder(d) for d in FOLDERS}
    newf = folders[os.path.basename(NEW_KG)]
    pre = set(m["newkg_preexisting"])
    st, kg, missing, new = P["status"], {}, [], {"ragmini": [0, 0], "gold": [0, 0]}
    for cid, s in st.items():
        if s["src"] == "todo":
            hit = lookup(by_id[cid], s["doc_key"], newf, raw)
            if hit is None or f"{s['doc_key']}.json" in pre:
                missing.append(cid)
                continue
            new[by_id[cid]["source"]][0] += 1
            new[by_id[cid]["source"]][1] += not hit[1]
            s.update(src="open_test_new_file", key=hit[0], n_trip=len(hit[1]))
            trip = hit[1]
        else:
            trip = folders[s["src"]].get(s["doc_key"])[s["key"]]
        kg.setdefault(s["doc_key"], {})[cid] = trip
    if missing:
        sys.exit(f"{len(missing)} pool passages have no extraction record in a new file: {missing[:5]}")
    added = sorted(set(os.listdir(NEW_KG)) - pre)
    has = lambda cid: bool(st[cid]["n_trip"])
    qids = [str(q["id"]) for q in test]
    L = ["## KG-64 coverage and prompt-split check (before the answer runs)", "",
         f"Code: `code/tools/test_open7.py`, branch `test/open7`, seeds at commit `{m['commit']}`, this stage at `{commit}`.", "",
         f"- Labels: test_open's `labels_test.json` (read only): **n = {m['n_containment_ab']}** questions with ≥ 1 containment answer-bearing passage "
         "(retrieval metrics are over these).",
         f"- Seed rule re-checked on dev against the earlier dev open runs (top-10): {m['dev_seed_recheck']} of 200 (no earlier dev open run exists "
         f"for mxbai+BM25, MedCPT+BM25 or MiniLM+bm25s; they use the same fusion code). Test seed lists deterministic over two independent "
         f"encodings (top-20 ids and scores): {m['determinism']} of 1400. test_open reproduced (top-10 seeds of its 3 runs; its pool is a prefix "
         f"of the new pool): {m['test_open_reproduced']} of 1400. Seed lists differ (of 1400): {m['seeds_differ']}.",
         f"- Shared pool (union of all 7 configurations' top-20): {m['mean_pool']:.1f} passages / question on average (test_open: "
         f"{m['mean_pool_test_open']:.1f}), {m['n_unique_pool']:,} unique.",
         "- KG-64 records before: " + ", ".join(f"{k} {v:,}" for k, v in m["src_counts"].items()) + ".",
         f"- New files in `extract_subkgs_open_test/`: {len(added):,} (rag-mini {new['ragmini'][0]:,} passages via extractor ce5ca3b, "
         f"{new['ragmini'][1]} without triplets; gold {new['gold'][0]:,} via the extract_triplets wrapper, text from corpus.jsonl, {new['gold'][1]} "
         f"without triplets). The {len(pre):,} files there before this run are unchanged (md5, driver log); existing KG files elsewhere unchanged. "
         "Every pool passage has an extraction record.", "",
         "| Run | seeds with triplets / 10 | questions with all 10 seeds covered |", "|---|---|---|"]
    for r in RUNS:
        sw = np.mean([sum(has(c) for c, _ in P["seeds"][r][q]) for q in qids])
        full = sum(all(has(c) for c, _ in P["seeds"][r][q]) for q in qids)
        L.append(f"| {NAME[r]} | {sw:.2f} | {full}/1400 |")
    L += ["", f"Pool passages with triplets: {np.mean([sum(has(c) for c in P['pools'][q]) for q in qids]):.1f} / question (of {m['mean_pool']:.1f})."]

    K.init_models(SimpleNamespace(llm_model=a.llm_model, llm_api_base="http://127.0.0.1:9/v1", llm_timeout=200, max_tokens=256,
                                  embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cpu"))
    synth = K.get_response_synthesizer(response_mode=K.ResponseMode.COMPACT, text_qa_template=PromptTemplate(K.QA_PROMPT))
    tok = Settings.tokenizer
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    cands, seeds = build_cands(P, by_id)
    byq = {str(q["id"]): q for q in test}
    exact = {}
    for qid in m["at_risk"]:
        q = byq[qid]
        for r in RUNS:
            ents, dc, ci, subkg = K.build_chunks(cands[qid], kg)
            byn = {n.id_: n for n in dedup_chunks(dc)}
            nodes = [NodeWithScore(node=byn[i], score=float(sc)) for i, sc in seeds[r][qid]]
            qb = QueryBundle(q["body"])
            for pp in (KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=subkg, chunks_index=ci, expansion="entity+siblings"),
                       GraphFilterPostProcessor(dataset="bioasq", use_tpt=False, topk=10, ents=ents, doc2kg=subkg, chunks_index=ci, reranker=reranker),
                       NaivePostprocessor(dataset="bioasq")):
                nodes = pp.postprocess_nodes(nodes, query_bundle=qb)
            texts = [n.node.get_content(metadata_mode="llm") for n in nodes]
            try:
                synth._make_compact_text_chunks(q["body"], texts)
                continue
            except RuntimeError:
                pass
            rec = dict(n_chunks=len(texts), context_tokens=len(tok("".join(texts))))
            sink = []
            try:
                K.OverflowFallbackPostprocessor(reranker=reranker, synth=synth, qid=qid, tag=r, sink=sink).postprocess_nodes(nodes, query_bundle=qb)
                rec["fallback"] = sink[0]
            except RuntimeError as e:
                rec["fallback_error"] = str(e)
            exact[f"{qid}|{r}"] = rec
    bad = {k: v for k, v in exact.items() if "fallback" not in v}
    L += ["", f"Prompt-split check: {len(m['at_risk'])} questions where the 10 longest pool passages would not fit one reader prompt; "
          f"their actual final contexts were checked exactly for all 7 configurations. Contexts that overflow (the overflow fallback drops the "
          f"lowest-reranked chunk(s); expected triggers in the answer runs): {len(exact)}" + (":" if exact else "."), ""]
    if exact:
        L += ["| Question | Run | chunks | context tokens | after fallback: chunks dropped → context tokens (budget) |", "|---|---|---|---|---|"]
        for k, v in sorted(exact.items()):
            qq, rr = k.split("|")
            fb = v.get("fallback")
            L.append(f"| {qq} | {NAME[rr]} | {v['n_chunks']} | {v['context_tokens']} | "
                     + (f"{len(fb['dropped'])} → {fb['after']['context_tokens']} ({fb['budget']})" if fb else f"FAILED: {v['fallback_error']}") + " |")
    json.dump(dict(meta=dict(commit=commit, seeds_commit=m["commit"], new=new, added_files=added,
                             exact=exact, expected_fallbacks=sorted(exact)), kg=kg, status=st), xopen(out))
    if bad:
        L += ["", f"**STOPPED before the answer runs:** {len(bad)} context(s) cannot be fixed by the overflow fallback."]
        report(L)
        sys.exit("overflow the fallback cannot fix; stopping")
    report(L)


# ------------------------------------------------------------------ answers (vLLM)
def stage_answers(a, test, commit):
    from FlagEmbedding import FlagReranker
    import kg_rag_distractor as K
    reenable_logging()

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    if a.run not in RUNS:
        sys.exit(f"unknown run {a.run}")
    path = f"{RD}/{a.run}_h0.json"
    if os.path.exists(path) or os.path.exists(path + ".partial"):
        sys.exit(f"{path} (or .partial) exists; refusing")
    P = json.load(open(f"{RD}/seeds.json"))
    G = json.load(open(f"{RD}/open_kg.json"))
    by_id = {c["id"]: c for c in load_corpus()}
    cands, seeds = build_cands(P, by_id)
    args = TF.base_args(a, path)  # test_final flags: overflow_fallback=True, RERANK_BS 8, KG2RAG entity+siblings
    args.run_tag = a.run
    stage(f"START {a.run} ({NAME[a.run]}) on {len(test)} test questions, open retrieval, shared 7-configuration pool, "
          f"overflow_fallback={args.overflow_fallback} -> {path}")
    K.init_models(args)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = None
    K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    K.build_retriever = TF.fixed_retriever(seeds[a.run])
    t0 = time.time()
    pred = K.predict(args, test, G["kg"], reranker, lookup_hf, all_ids)
    pred["meta"] = dict(commit=commit, pythonhashseed=0, run=a.run, name=NAME[a.run], split="test_1400", setting="open, shared 7-configuration pool",
                        mode="KG2RAG entity+siblings", rerank_bs=8, context_window_fix="e063e00", overflow_fallback=True,
                        overflow_fallback_triggers=args.overflow_log)
    K.write_json(pred, path)
    dl = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))
    same = sum(pred["seed_docs"][str(q["id"])] == dl([c for c, _ in seeds[a.run][str(q["id"])]]) for q in test)
    info = dict(run=a.run, commit=commit, seconds=round(time.time() - t0), seeds_match=same, n=len(pred["answer"]),
                empty=sum(not v for v in pred["answer"].values()), overflow_fallbacks=[t["qid"] for t in args.overflow_log])
    json.dump(info, xopen(f"{RD}/{a.run}_h0.info.json"))
    stage(f"DONE {a.run}: {info}")
    if same != len(test):
        sys.exit(3)


# ------------------------------------------------------------------ timing study (vLLM; one configuration's models at a time)
def stage_timing(a, test, commit):
    import gc
    import pickle
    import torch
    from FlagEmbedding import FlagReranker
    from llama_index.core import Settings
    from llama_index.core.embeddings import MockEmbedding
    import kg_rag_distractor as K
    from open_corpus import ranked_top
    from retrievers import min_max_normalize, tokenize
    reenable_logging()

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    out = f"{RD}/timing.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    P = json.load(open(f"{RD}/seeds.json"))
    G = json.load(open(f"{RD}/open_kg.json"))
    corpus = load_corpus()
    ids = [c["id"] for c in corpus]
    by_id = {c["id"]: c for c in corpus}
    pos = {c: i for i, c in enumerate(ids)}
    cands, stored = build_cands(P, by_id)
    nid = lambda cid: "##".join(node_of(by_id[cid]))
    mats = corpus_mats()
    rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    bs = bm25s_scorer(corpus)  # index built once, outside the timed path
    args = TF.base_args(a, f"{RD}/timing_unused.json")
    args.device = "cpu"  # init_models: LLM client + Llama tokenizer; its default embed model is replaced below
    K.init_models(args)
    # open retrieval: the seeds come from the corpus index (timed below); the pipeline's per-question pool VectorStoreIndex is
    # not used by the fixed seeds, so it gets a zero-cost mock embedding here (in the answer runs it embedded the pool with mxbai)
    Settings.embed_model = MockEmbedding(embed_dim=8)
    gc.collect()
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = None
    K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    live = {}
    K.build_retriever = TF.fixed_retriever(live)
    T, same_ans, same_seed, outside, gpu = {}, {}, {}, {}, {}
    for r in RUNS:
        e, lex = CFG[r]
        torch.cuda.reset_peak_memory_stats()
        reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
        enc = encoder(e)
        qenc = (lambda t: enc.q([t])[0]) if e == "medcpt" else (lambda t: np.asarray(enc.m.get_query_embedding(t), dtype=np.float32))
        args.run_tag = f"timing:{r}"
        main = json.load(open(f"{RD}/{r}_h0.json"))["answer"]
        times, eq, eqs, out_n = [], 0, 0, 0
        for i, q in enumerate(test[:TIMING_Q[1]]):
            qid = str(q["id"])
            t0 = time.perf_counter()
            # live corpus retrieval: query encoding (GPU), dense search over the corpus, lexical + RRF, top-10
            d = mats[e] @ qenc(q["body"])
            if lex:
                qt = tokenize(q["body"])
                lx = np.asarray(rb.get_scores(qt), dtype=np.float64) if lex == "rank_bm25" else bm25s_scores(bs, qt)
                sc = fuse(d, lx)
            else:
                sc = d
            top = ranked_top(sc, ids, qid, 10)
            if lex:
                items = [[ids[j], float(sc[j])] for j in top]
            else:
                pidx = [pos[c] for c in P["pools"][qid]]
                mm = dict(zip(pidx, min_max_normalize([float(sc[j]) for j in pidx])))
                items = [[ids[j], float(mm[j])] if j in mm else None for j in top]
            if any(x is None or x[0] not in by_id or x[0] not in P["pools"][qid] for x in items):
                out_n += i >= TIMING_Q[0]
                live[qid] = stored[r][qid]  # a live seed outside the shared pool: use the stored seeds (counted)
            else:
                live[qid] = [[nid(c), s] for c, s in items]
            sid, ans, sup, sd = K.process_sample(args, q, G["kg"], reranker, lookup_hf, all_ids)
            dt = time.perf_counter() - t0
            if i >= TIMING_Q[0]:
                times.append(dt)
                eq += ans == main[qid]
                eqs += [c for c, _ in live[qid]] == [c for c, _ in stored[r][qid]]
        T[r] = dict(mean_s=float(np.mean(times)), median_s=float(np.median(times)), n=len(times))
        same_ans[r], same_seed[r], outside[r] = eq, eqs, out_n
        gpu[r] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        del reranker, enc, qenc
        gc.collect()
        torch.cuda.empty_cache()
        stage(f"timing {r}: {T[r]}; live seeds = stored {eqs}/{len(times)} (outside pool {out_n}); answers = main run {eq}/{len(times)}; "
              f"peak torch GPU {gpu[r]} GiB; models freed (reserved now {torch.cuda.memory_reserved() / 2 ** 30:.2f} GiB)")
    json.dump(dict(meta=dict(commit=commit, pythonhashseed=0, questions=f"test[{TIMING_Q[0]}:{TIMING_Q[1]}] (test[0:{TIMING_Q[0]}] warm-up)",
                             note="one configuration's models (query encoder + bge-reranker-large, RERANK_BS 8) loaded at a time and freed "
                                  "before the next; per question, one at a time: live corpus retrieval (query encoding on the GPU, dense search over "
                                  "the cached corpus embeddings, rank_bm25 / bm25s + RRF on the CPU, top-10), shared pool, KG expansion, GraphFilter + "
                                  "reranker, overflow fallback, one reader call to vLLM; pool VectorStoreIndex with a zero-cost mock embedding"),
                   timing=T, live_seeds_equal_stored=same_seed, live_seed_outside_pool=outside, answers_equal_main_run=same_ans,
                   peak_torch_gpu_gib=gpu, overflow_fallback_triggers=args.overflow_log), xopen(out))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ CPU query latency (no GPU)
def stage_latency(a, test, commit):
    import pickle
    import torch
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from embedders import EMB
    from open_corpus import minrank
    from open_corpus import ranked_top
    from retrievers import tokenize

    out = f"{RD}/latency.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    corpus = load_corpus()
    ids = [c["id"] for c in corpus]
    qs = [q["body"] for q in test[TIMING_Q[0]:TIMING_Q[1]]]
    rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    bs = bm25s_scorer(corpus)
    sz = bs.model.scores
    lexsize = dict(rank_bm25_pickle_mb=os.path.getsize(f"{OPEN}/bm25.pkl") / 2 ** 20,
                   bm25s_index_mb=sum(np.asarray(sz[k]).nbytes for k in ("data", "indices", "indptr")) / 2 ** 20)
    mats = corpus_mats()
    # lexical parts once (they do not depend on the embedder)
    tl = {"bm25": [], "bm25s": []}
    lex = []
    for qq in qs:
        qt = tokenize(qq)
        t0 = time.perf_counter(); s1 = np.asarray(rb.get_scores(qt), dtype=np.float64); tl["bm25"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); s2 = bm25s_scores(bs, qt); tl["bm25s"].append(time.perf_counter() - t0)
        lex.append((s1, s2))
    res = {}
    for e in ("mxbai", "medcpt", "minilm"):
        if e == "medcpt":
            m = medcpt_query("cpu")
            qenc = lambda t: medcpt_q_cpu(m, t)
        else:
            enc = HuggingFaceEmbedding(model_name=EMB[e], device="cpu")
            qenc = lambda t: np.asarray(enc.get_query_embedding(t), dtype=np.float32)
        qenc(qs[0])
        t = {"enc": [], "dense": [], "fuse": []}
        for k, qq in enumerate(qs):
            t0 = time.perf_counter(); v = qenc(qq); t["enc"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); d = mats[e] @ v; ranked_top(d, ids, "x", 10); t["dense"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); ranked_top(1.0 / (60 + minrank(d)) + 1.0 / (60 + minrank(lex[k][0])), ids, "x", 10); t["fuse"].append(time.perf_counter() - t0)
        res[e] = {k: 1000 * float(np.mean(v)) for k, v in t.items()}
        stage(f"latency {e}: {res[e]}")
    res["lexical"] = {k: 1000 * float(np.mean(v)) for k, v in tl.items()}
    arms = {}
    for r, (e, lx) in CFG.items():
        x = res[e]["enc"] + res[e]["dense"]
        if lx:
            x += res["lexical"]["bm25" if lx == "rank_bm25" else "bm25s"] + res[e]["fuse"]
        arms[r] = x
    json.dump(dict(meta=dict(commit=commit, n_queries=len(qs), torch_threads=torch.get_num_threads(), questions=f"test[{TIMING_Q[0]}:{TIMING_Q[1]}]",
                             note="batch size 1, CPU: query encoding + dense search over the open corpus + top-10 (+ BM25 + RRF + top-10)"),
                   parts_ms=res, arms_ms=arms, lexical_index=lexsize), xopen(out))
    stage(f"latency arms (ms/query, CPU): {arms}; lexical index {lexsize}; wrote {out}")


# ------------------------------------------------------------------ score (CPU)
def stage_score(a, test, commit):
    from scipy.stats import binomtest, t as tdist
    if "## Results" in open(REP).read():
        sys.exit("results already present; refusing")
    gold = {str(q["id"]): q for q in test}
    qids = list(gold)
    P = json.load(open(f"{RD}/seeds.json"))
    G = json.load(open(f"{RD}/open_kg.json"))["meta"]
    TIM = json.load(open(f"{RD}/timing.json"))
    LAT = json.load(open(f"{RD}/latency.json"))
    COST = json.load(open(f"{EA}/answers/cost.json"))["embedders"]
    labels = json.load(open(f"{OLD}/labels_test.json"))["labels"]
    pos = {c["id"]: i for i, c in enumerate(load_corpus())}
    lab = [q for q in qids if labels[q]["containment_ab"]]
    R, info, trig, preds = {}, {}, {}, {}
    for r in RUNS:
        pred = json.load(open(f"{RD}/{r}_h0.json"))
        if pred["meta"]["pythonhashseed"] != 0 or set(pred["answer"]) != set(qids) or pred["meta"]["commit"] != P["meta"]["commit"]:
            sys.exit(f"{r}: hash seed / question set / commit mismatch")
        preds[r] = pred["answer"]
        info[r] = json.load(open(f"{RD}/{r}_h0.info.json"))
        trig[r] = pred["meta"]["overflow_fallback_triggers"]
        o = {}
        for q in qids:
            ents, just = E.parse_response(pred["answer"][q])
            s_, l_, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            o[q] = dict(s=s_, l=l_, r=E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None)
        R[r] = o
    common = [q for q in qids if all(R[r][q]["r"] is not None for r in RUNS)]
    mean = lambda xs: sum(xs) / len(xs)

    def ret(r, q):
        lst, ab = [pos[c] for c, _ in P["seeds"][r][q]], set(labels[q]["containment_ab"])
        return dict(h5=int(any(i in ab for i in lst[:5])), h10=int(any(i in ab for i in lst[:10])),
                    mrr=next((1.0 / k for k, i in enumerate(lst[:10], 1) if i in ab), 0.0))
    qual = {r: dict(s=mean([R[r][q]["s"] for q in qids]), l=mean([R[r][q]["l"] for q in qids]), r=mean([R[r][q]["r"] for q in common]),
                    **{k: mean([ret(r, q)[k] for q in lab]) for k in ("h5", "h10", "mrr")}) for r in RUNS}
    qc = lambda x: f"{x['s']:.3f} | {x['l']:.3f} | {x['r']:.3f} | {x['h5']:.3f} | {x['h10']:.3f} | {x['mrr']:.3f}"
    obs = sorted(f"{t['qid']}|{r}" for r in RUNS for t in trig[r])
    tm = TIM["meta"]
    L = ["## Results", "",
         f"Code: branch `test/open7`; seeds / KG / answers at commit `{P['meta']['commit']}` / `{G['commit']}` / "
         + ", ".join(f"{r} `{info[r]['commit']}`" for r in RUNS) + f"; timing `{tm['commit']}`, latency `{LAT['meta']['commit']}`, scoring `{commit}`. "
         "Log: `output/logs/test_open7.log`.", "",
         "### Checks", "",
         "- Runs (answers / empty / seed docs = seeds): " + "; ".join(f"{r} {info[r]['n']}/{info[r]['empty']}/{info[r]['seeds_match']}" for r in RUNS) + ".",
         f"- Overflow fallback: expected from the exact check {G['expected_fallbacks'] or 'none'}; triggered "
         + ("; ".join(f"{t['qid']} / {r}: dropped {len(t['dropped'])} chunk(s), context {t['before']['context_tokens']} → "
                      f"{t['after']['context_tokens']} tokens (budget {t['budget']})" for r in RUNS for t in trig[r]) or "none")
         + f" ({'as expected' if obs == G['expected_fallbacks'] else 'DIFFERS from the expectation'}).",
         "- Timing study (live corpus retrieval, 100 questions): live seeds = stored seeds " + ", ".join(f"{r} {v}/100" for r, v in TIM["live_seeds_equal_stored"].items())
         + "; answers = main run " + ", ".join(f"{r} {v}/100" for r, v in TIM["answers_equal_main_run"].items())
         + "; live seeds outside the shared pool: " + ", ".join(f"{r} {v}" for r, v in TIM["live_seed_outside_pool"].items()) + ".", "",
         "### Table — open retrieval, test, KG2RAG mode, one shared 7-configuration pool", "",
         f"Strict SAcc and LAcc over all 1,400 questions; ROUGE-2 F1 over the {len(common)} questions where all 7 runs have a justification; "
         f"Hit@5 / Hit@10 / MRR@10 of the seeds (passage level) over the {len(lab)} questions with ≥ 1 containment answer-bearing passage.", "",
         f"| Run | Strict SAcc | LAcc | ROUGE-2 F1 (n = {len(common)}) | Hit@5 | Hit@10 | MRR@10 |", "|---|---|---|---|---|---|---|"]
    for r in RUNS:
        L.append(f"| {NAME[r]} | {qc(qual[r])} |")
    lx = LAT["lexical_index"]
    extra = {None: "", "rank_bm25": f" + {lx['rank_bm25_pickle_mb']:.0f} MB BM25 (rank_bm25 pickle)", "bm25s": f" + {lx['bm25s_index_mb']:.0f} MB BM25 (bm25s sparse index)"}
    L += ["", "### Cost table", "",
          "Parameters, dense index size (46,242-passage open corpus, float32 N × d × 4) and corpus encoding time are reused from the earlier cost "
          "measurement (`output/bioasq/embedders/answers/cost.json`, commit 956ac45; GPU = RTX 4090; **CPU encoding time extrapolated** from a "
          "200-passage sample; MedCPT parameters = query + article encoders). Query latency = mean per query, batch size 1, CPU (query encoding + "
          f"dense search over the corpus + top-10, + BM25 + RRF for the hybrids), {LAT['meta']['n_queries']} test questions, "
          f"{LAT['meta']['torch_threads']} torch threads (`latency.json`). End-to-end time per question = timing study, mean over 100 test questions "
          "one at a time after 5 warm-up (`timing.json`): live corpus retrieval (query encoding on the GPU), shared pool, KG expansion, GraphFilter + "
          "reranker, one vLLM call; one configuration's models loaded at a time.", "",
          "| Run | Params | Index size | Corpus encoding GPU / CPU (extrap.) | Query latency (CPU) | End-to-end / question | Strict SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in RUNS:
        e, lex = CFG[r]
        c = COST[e]
        L.append(f"| {NAME[r]} | {c['params_m']:.1f} M | {c['index_mb']:.0f} MB{extra[lex]} | {c['enc_cuda_corpus_min_extrap']:.1f} min / "
                 f"{c['enc_cpu_corpus_min_extrap']:.0f} min | {LAT['arms_ms'][r]:.1f} ms | {TIM['timing'][r]['mean_s']:.2f} s | {qc(qual[r])} |")
    L.append("")

    def mcn(Ra, Rb, ref, arm):
        ao = sum(Ra[arm][q]["s"] and not Rb[ref][q]["s"] for q in qids)
        ro = sum(Rb[ref][q]["s"] and not Ra[arm][q]["s"] for q in qids)
        return ao, ro, (binomtest(min(ao, ro), ao + ro, 0.5).pvalue if ao + ro else 1.0)
    I = ["# Internal statistics — open-retrieval test rerun, 7 configurations, one shared pool", "",
         f"Scoring commit `{commit}`; answers at `{P['meta']['commit']}`. Strict SAcc, 1,400 questions; McNemar exact, two-sided.", "",
         "| Comparison | Δ (points) | arm-only / reference-only | McNemar p |", "|---|---|---|---|"]
    for labx, ref, arm in (("Primary: MiniLM+BM25 (rank_bm25) RRF vs MiniLM dense only", "minilm_dense", "minilm_bm25"),
                           ("MiniLM dense only vs mxbai dense only", "mxbai_dense", "minilm_dense"),
                           ("MiniLM+BM25 (bm25s) RRF vs MiniLM dense only", "minilm_dense", "minilm_bm25s")):
        ao, ro, p = mcn(R, R, ref, arm)
        I.append(f"| {labx} | {100 * (qual[arm]['s'] - qual[ref]['s']):+.1f} | {ao} / {ro} | {p:.4f} |")
    d = np.array([R["minilm_bm25"][q]["s"] - R["mxbai_dense"][q]["s"] for q in qids], dtype=float)
    n = len(d)
    dm, se, marg = d.mean(), d.std(ddof=1) / np.sqrt(n), 0.03
    p_lo, p_hi = 1 - tdist.cdf((dm + marg) / se, n - 1), tdist.cdf((dm - marg) / se, n - 1)
    ci = (dm - tdist.ppf(0.95, n - 1) * se, dm + tdist.ppf(0.95, n - 1) * se)
    I += ["", "TOST equivalence, MiniLM+BM25 (rank_bm25) RRF vs mxbai dense only, margin ±3 points strict SAcc (paired per-question "
          "differences, two one-sided paired t-tests, α = 0.05):", "",
          f"- mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points",
          f"- p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; TOST p = {max(p_lo, p_hi):.4f} → "
          f"{'equivalent within ±3 points' if max(p_lo, p_hi) < 0.05 else 'equivalence NOT shown within ±3 points'}", ""]
    # old (test_open, 3-run pool) vs new (7-configuration pool) for the 3 runs of test_open
    OS = json.load(open(f"{OLD}/scores.json"))
    OP = json.load(open(f"{OLD}/seeds.json"))
    RO = OS["perq"]
    I += ["## Old (test_open, pool = union of 3 runs' top-20) vs new (this rerun, pool = union of 7 configurations' top-20)", "",
          f"Same seeds (top-10 ids; RRF scores too) for these 3 runs; the pool grew from {OP['meta']['mean_pool']:.1f} to {P['meta']['mean_pool']:.1f} "
          f"passages / question on average, and the dense seed scores are min-max normalised over the larger pool. Old ROUGE-2 as reported (n = "
          f"{OS['n_rouge_common']}) and re-averaged over this rerun's common set (n = {len(common)}).", "",
          "| Run | Strict SAcc old → new | LAcc old → new | ROUGE-2 old (n = %d) / old on new n → new | Hit@5 old → new | Hit@10 old → new | MRR@10 old → new | identical answers | strict: new-only / old-only, McNemar p |" % OS["n_rouge_common"],
          "|---|---|---|---|---|---|---|---|---|"]
    for r in OLD_RUNS:
        o, nw = OS["quality"][r], qual[r]
        old_ans = json.load(open(f"{OLD}/{r}_h0.json"))["answer"]
        same = sum(old_ans[q] == preds[r][q] for q in qids)
        ao, ro, p = mcn(R, {r: RO[r]}, r, r)
        r_old_new = mean([RO[r][q]["r"] for q in common if RO[r][q]["r"] is not None])
        I.append(f"| {NAME[r]} | {o['s']:.3f} → {nw['s']:.3f} | {o['l']:.3f} → {nw['l']:.3f} | {o['r']:.3f} / {r_old_new:.3f} → {nw['r']:.3f} | "
                 f"{o['h5']:.3f} → {nw['h5']:.3f} | {o['h10']:.3f} → {nw['h10']:.3f} | {o['mrr']:.3f} → {nw['mrr']:.3f} | {same}/1400 | {ao} / {ro}, p = {p:.4f} |")
    ao_o, ro_o, p_o = mcn(RO, RO, "minilm_dense", "minilm_bm25")
    so = OS["quality"]
    ao_n, ro_n, p_n = mcn(R, R, "minilm_dense", "minilm_bm25")
    I += ["", "Primary comparison (MiniLM+BM25 rank_bm25 vs MiniLM dense only, strict SAcc, McNemar), both runs:", "",
          f"- original pre-declared run (test_open): Δ {100 * (so['minilm_bm25']['s'] - so['minilm_dense']['s']):+.1f} points, {ao_o} / {ro_o}, p = {p_o:.4f}",
          f"- this rerun (shared 7-configuration pool): Δ {100 * (qual['minilm_bm25']['s'] - qual['minilm_dense']['s']):+.1f} points, {ao_n} / {ro_n}, p = {p_n:.4f}", ""]
    json.dump(dict(meta=dict(commit=commit, answers_commit=P["meta"]["commit"]), quality=qual, n_rouge_common=len(common), n_ab=len(lab), perq=R),
              xopen(f"{RD}/scores.json"))
    with xopen(f"{RD}/test_open7_internal_stats.md") as f:
        f.write("\n".join(I) + "\n")
    report(L)
    print("\n".join(I))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("seeds", "extract_gold", "coverage", "answers", "timing", "latency", "score"), required=True)
    p.add_argument("--run")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    commit = TF.git_commit()
    test = json.load(open(TEST))
    stage(f"test_open7 stage={a.stage} run={a.run} commit={commit}")
    {"seeds": stage_seeds, "extract_gold": stage_extract_gold, "coverage": stage_coverage, "answers": stage_answers,
     "timing": stage_timing, "latency": stage_latency, "score": stage_score}[a.stage](a, test, commit)


if __name__ == "__main__":
    main()
