"""Open-retrieval TEST run test_open_bm25s (see output/bioasq/test_open_bm25s/test_open_bm25s.md): 7 configurations, BM25 = bm25s
everywhere, ONE shared pool per question (union of the 7 configurations' top-20). Branch test/open-bm25s from test/open7 029fef2;
everything not listed below is test_open7.py unchanged (KG2RAG mode entity+siblings, GraphFilter, bge-reranker-large RERANK_BS 8,
PYTHONHASHSEED 0 in every stage, context-window fix, --overflow_fallback on, frozen reader, vLLM 0.72).
From code/ (vllm_test env), --split dev5 (dry run: dev[0:5], outputs in test_open_bm25s/dryrun_dev5/) or --split test:
    python tools/test_open_bm25s.py --split S --stage seeds        # GPU encoders, no vLLM: seeds x2, sanity checks, shared pools, KG status
    [driver, vLLM: --stage extract_gold, then preprocess/extract_kg_bioasq_kg64.py (ce5ca3b) into the STAGING folder]
    python tools/test_open_bm25s.py --split S --stage install      # staged KG-64 records -> NEW files, atomic, never overwriting
    python tools/test_open_bm25s.py --split S --stage coverage     # GPU reranker, no vLLM: KG dict, coverage, exact split check (+ fallback)
    python tools/test_open_bm25s.py --split S --stage answers --run R   # vLLM; R in RUNS
    python tools/test_open_bm25s.py --split S --stage timing       # vLLM: live corpus retrieval + KG chain + reader, TIMED runs only
    CUDA_VISIBLE_DEVICES="" python tools/test_open_bm25s.py --split S --stage latency   # CPU query latency + bm25s index build time
    python tools/test_open_bm25s.py --split S --stage score        # CPU: Tables 5.1-5.3, internal statistics
Differences vs test_open7.py: configurations (no rank_bm25; new bm25s-only, mxbai+bm25s, MedCPT+bm25s); pool order; bm25s-only
seed score = min-max of the bm25s scores over the shared pool (= the pipeline's BM25 retriever, HybridAlphaRetriever alpha 0);
sanity check = the 4 configurations shared with test_open7 must have test_open7's top-10 seeds; new KG files go to a NEW folder
via a staging folder and an atomic no-overwrite install; latency includes query tokenisation and times RRF on the bm25s scores;
bm25s index build time measured on the CPU.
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
from open_kg_dev import KGFolder, lookup, md5_12, node_of, raw_keys  # noqa: E402

M = TF.M
BASE = f"{M}/output/bioasq/test_open_bm25s"
O7 = f"{M}/output/bioasq/test_open7"  # read only
OLD = f"{M}/output/bioasq/test_open"  # read only (labels_test.json)
OPEN = f"{M}/output/bioasq/open"
EA = f"{M}/output/bioasq/embedders"
TEST, DEV = f"{M}/data/bioasq/test_1400.json", f"{M}/data/bioasq/dev_200.json"
KGD = f"{M}/data/bioasq/kgs"
OLD_FOLDERS = [f"{KGD}/{d}" for d in ("extract_subkgs_hard", "extract_subkgs", "extract_subkgs_open", "extract_subkgs_open2",
                                      "extract_subkgs_open_test")]  # all read only
DRY = os.environ.get("TOB_DRY", "dryrun_dev5")  # dry-run folder name (a retry gets a new name; nothing is overwritten)
SPLIT = {"test": dict(rd=BASE, rep=f"{BASE}/test_open_bm25s.md", stats=f"{BASE}/test_open_bm25s_internal_stats.md",
                      kg=f"{KGD}/extract_subkgs_open_bm25s", timing_q=(5, 105)),
         "dev5": dict(rd=f"{BASE}/{DRY}", rep=f"{BASE}/{DRY}/{DRY}.md", stats=f"{BASE}/{DRY}/{DRY}_internal_stats.md",
                      kg=f"{KGD}/extract_subkgs_open_bm25s_{DRY.replace('dryrun_', '')}", timing_q=(1, 3))}
RUNS = ("bm25s", "mxbai_dense", "mxbai_bm25s", "medcpt_dense", "medcpt_bm25s", "minilm_dense", "minilm_bm25s")  # table order = 1..7
NUM = {r: i + 1 for i, r in enumerate(RUNS)}
POOL_ORDER = ("minilm_dense", "mxbai_dense", "medcpt_dense", "minilm_bm25s", "bm25s", "mxbai_bm25s", "medcpt_bm25s")
O7_RUNS = ("mxbai_dense", "medcpt_dense", "minilm_dense", "minilm_bm25s")  # also in test_open7
TIMED = ("bm25s", "mxbai_dense", "medcpt_dense", "minilm_dense", "minilm_bm25s")  # configurations 1, 2, 4, 6, 7
CFG = {"bm25s": (None, "bm25s"), "mxbai_dense": ("mxbai", None), "mxbai_bm25s": ("mxbai", "bm25s"), "medcpt_dense": ("medcpt", None),
       "medcpt_bm25s": ("medcpt", "bm25s"), "minilm_dense": ("minilm", None), "minilm_bm25s": ("minilm", "bm25s")}
RRF = lambda r: CFG[r][0] is not None and CFG[r][1] is not None  # seed score = RRF sum; else min-max over the shared pool
NAME = {"bm25s": "BM25 only (bm25s)", "mxbai_dense": "mxbai dense only", "mxbai_bm25s": "mxbai + BM25 (bm25s) RRF",
        "medcpt_dense": "MedCPT dense only", "medcpt_bm25s": "MedCPT + BM25 (bm25s) RRF", "minilm_dense": "MiniLM dense only",
        "minilm_bm25s": "MiniLM + BM25 (bm25s) RRF"}
ENC_NAME = {"mxbai": "mxbai-embed-large-v1", "medcpt": "MedCPT", "minilm": "MiniLM"}
NOTE = '"New open-retrieval test run test_open_bm25s (29 Nov): 7 configurations with BM25 = bm25s everywhere'
DECL = "Pre-declared (2026-11-29, before scoring):"
DEPTH = 20
stage, xopen = TF.stage, TF.xopen
S = {}  # split settings, set in main()


def reenable_logging():
    logging.disable(logging.NOTSET)  # open_step0 disables WARNING on import; keep the OVERFLOW-FALLBACK lines visible


def load_corpus():
    with open(f"{OPEN}/corpus.jsonl") as f:
        f.readline()
        return [json.loads(l) for l in f]


def load_qs():
    return json.load(open(TEST)) if S["name"] == "test" else json.load(open(DEV))[:5]


def report(lines):
    with open(S["rep"], "a") as f:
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
    """embedders_dev.MedCPT with the query encoder only (the article side is the cached corpus matrix); .q() unchanged."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from embedders_dev import MedCPT
    m = MedCPT.__new__(MedCPT)
    m.t = torch
    m.qt = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
    m.qm = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(device).eval()
    return m


def medcpt_q_cpu(m, text):  # = MedCPT._run for one query, on the CPU
    with m.t.no_grad():
        enc = m.qt([text], truncation=True, padding=True, return_tensors="pt", max_length=64)
        return m.qm(**enc).last_hidden_state[:, 0, :].float().numpy()[0]


def encoder(e):
    from embedders_dev import EMB, HFEnc
    return medcpt_query("cuda") if e == "medcpt" else HFEnc(EMB[e], None if e == "mxbai" else 64)


def fuse(d, lx):
    """RRF k 60 over minrank(dense) and minrank(lexical) (= test_open7.fuse)."""
    from lexical_dev import minrank
    return 1.0 / (60 + minrank(d)) + 1.0 / (60 + minrank(lx))


def arm_scores(dense, lexv, runs):
    """Per configuration the corpus score vector: dense scores, bm25s scores, or fuse(dense, bm25s)."""
    out = {}
    for r in runs:
        e, lx = CFG[r]
        out[r] = dense[e] if lx is None else lexv[lx] if e is None else fuse(dense[e], lexv[lx])
    return out


def snap_md5(d):
    import hashlib
    return {os.path.relpath(os.path.join(r, f), d): hashlib.md5(open(os.path.join(r, f), "rb").read()).hexdigest()
            for r, _, fs in os.walk(d) for f in fs}


# ------------------------------------------------------------------ seeds
def corpus_lists(qs, ids, bs, runs):
    """Per question: top-20 index lists of `runs` and their scores for the passages in the union of the lists."""
    from open_step0 import ranked_top
    from retrievers import tokenize
    encs = sorted({CFG[r][0] for r in runs} - {None})
    P = corpus_mats()
    Q = {}
    for e in encs:
        enc = encoder(e)
        Q[e] = enc.q([q["body"] for q in qs])
        del enc
    out = {}
    for j, q in enumerate(qs):
        qid = str(q["id"])
        lexv = {"bm25s": bm25s_scores(bs, tokenize(q["body"]))}
        sc = arm_scores({e: P[e] @ Q[e][j] for e in encs}, lexv, runs)
        o = {r: ranked_top(sc[r], ids, qid, DEPTH) for r in runs}
        keep = sorted({i for r in runs for i in o[r]})  # scores kept for the pool passages only (memory)
        o["sc"] = {r: {i: float(sc[r][i]) for i in keep} for r in runs}
        out[qid] = o
    return out


def stage_seeds(a, qs, commit):
    import torch
    from types import SimpleNamespace
    from llama_index.core import PromptTemplate, Settings
    import kg_rag_distractor as K
    from retrievers import min_max_normalize
    reenable_logging()

    RD = S["rd"]
    out = f"{RD}/seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    if NOTE not in open(S["rep"]).read().split("\n")[2]:
        sys.exit("the dated note must be at the top of the report")
    if os.path.exists(S["kg"]):
        sys.exit(f"{S['kg']} already exists; the new KG folder must be created by this run's install stage")
    n = len(qs)
    corpus = load_corpus()
    ids = [c["id"] for c in corpus]
    by_id = {c["id"]: c for c in corpus}
    pos = {c: i for i, c in enumerate(ids)}
    dev = json.load(open(DEV))
    test = json.load(open(TEST))
    bs = bm25s_scorer(corpus)
    meta = dict(split=S["name"], n_questions=n)
    if S["name"] == "test":
        LT = json.load(open(f"{OLD}/labels_test.json"))
        meta["n_containment_ab"] = sum(bool(v["containment_ab"]) for v in LT["labels"].values())
        stage(f"test labels = test_open's labels_test.json (read only, commit {LT['meta']['commit']}): {meta['n_containment_ab']}/1400 answer-bearing")

    # seed rule re-check on the dev questions against the earlier dev open runs (dense top-10 ids), as test_open7
    dq = dev if S["name"] == "test" else qs
    d = corpus_lists(dq, ids, bs, ("minilm_dense", "mxbai_dense", "medcpt_dense"))
    S0 = json.load(open(f"{EA}/answers/seeds.json"))["seedsO"]
    top_ids = lambda q, r: [ids[i] for i in d[q][r][:10]]
    dchk = {f"{e}_dense": sum(top_ids(q, f"{e}_dense") == [c for c, _ in S0[e]["alone"][q]] for q in d) for e in ("minilm", "mxbai", "medcpt")}
    stage(f"seed rule re-check on {len(dq)} dev questions vs the earlier dev open runs (dense top-10): {dchk}")
    if any(v != len(dq) for v in dchk.values()):
        sys.exit("the seed rule does not reproduce the dev open seeds; stopping")
    meta["dev_seed_recheck"] = dict(n=len(dq), **dchk)
    del d

    passes = [corpus_lists(qs, ids, bs, RUNS) for _ in (1, 2)]  # fresh encoders each pass
    det = {r: sum(passes[0][q][r] == passes[1][q][r] and passes[0][q]["sc"][r] == passes[1][q]["sc"][r] for q in passes[0]) for r in RUNS}
    stage(f"determinism (pass 1 = pass 2, top-20 lists and scores): {det}")
    if any(v != n for v in det.values()):
        sys.exit("seed lists not deterministic; stopping")
    meta["determinism"] = det
    L = passes[0]
    del passes
    pools, seeds = {}, {r: {} for r in RUNS}
    for q in qs:
        qid = str(q["id"])
        pool = []
        for r in POOL_ORDER:
            pool += [i for i in L[qid][r] if i not in pool]
        pools[qid] = [ids[i] for i in pool]
        for r in RUNS:
            sc = L[qid]["sc"][r]
            if RRF(r):
                seeds[r][qid] = [[ids[i], sc[i]] for i in L[qid][r][:10]]
            else:  # dense only and BM25 only: min-max over the shared pool
                mm = dict(zip(pool, min_max_normalize([sc[i] for i in pool])))
                seeds[r][qid] = [[ids[i], float(mm[i])] for i in L[qid][r][:10]]

    # sanity check (test only): the 4 configurations shared with test_open7 must have test_open7's top-10 seeds
    if S["name"] == "test":
        O = json.load(open(f"{O7}/seeds.json"))["seeds"]
        bad = {}
        for r in O7_RUNS:
            for q in pools:
                mine, old = seeds[r][q], O[r][q]
                same = mine == old if RRF(r) else [c for c, _ in mine] == [c for c, _ in old]
                if not same:
                    bad.setdefault(r, []).append(q)
        sanity = {r: n - len(bad.get(r, [])) for r in O7_RUNS}
        meta["sanity_vs_test_open7"] = sanity
        stage(f"sanity check vs test_open7 (top-10 seed ids; minilm_bm25s ids + RRF scores), identical of {n}: {sanity}")
        if bad:
            json.dump(dict(commit=commit, identical=sanity, mismatch={r: {q: dict(new=seeds[r][q], test_open7=O[r][q]) for q in v} for r, v in bad.items()}),
                      xopen(f"{RD}/sanity_mismatch.json"))
            report(["## Sanity check vs test_open7 — FAILED (stopped before KG extraction and generation)", "",
                    f"Seeds at commit `{commit}`. Identical top-10 seeds (of {n}): {sanity}. Mismatching question IDs per configuration "
                    f"(first 20; all in `sanity_mismatch.json`): " + "; ".join(f"{r}: {v[:20]}" for r, v in bad.items())])
            sys.exit("seed lists differ from test_open7; stopping")
    differ = {f"{a_} vs {b_}": sum([c for c, _ in seeds[a_][q]] != [c for c, _ in seeds[b_][q]] for q in pools)
              for a_, b_ in (("mxbai_bm25s", "mxbai_dense"), ("medcpt_bm25s", "medcpt_dense"), ("minilm_bm25s", "minilm_dense"),
                             ("minilm_bm25s", "bm25s"), ("bm25s", "minilm_dense"))}
    O7P = json.load(open(f"{O7}/seeds.json"))
    meta.update(seeds_differ=differ, mean_pool=float(np.mean([len(p) for p in pools.values()])))
    if S["name"] == "test":
        meta["mean_pool_test_open7"] = O7P["meta"]["mean_pool"]
        meta["pool_overlap_test_open7"] = float(np.mean([len(set(pools[q]) & set(O7P["pools"][q])) for q in pools]))
    stage(f"shared pools: mean {meta['mean_pool']:.1f} passages / q; seed lists differ: {differ}")

    # KG-64 status of every pool passage (all existing folders read only; the new folder does not exist yet)
    raw = raw_keys(dev + test)
    folders = [KGFolder(d_) for d_ in OLD_FOLDERS]
    uniq = sorted({c for p in pools.values() for c in p})
    status, todo_r, todo_g = {}, [], []
    for cid in uniq:
        c = by_id[cid]
        dk, _ = node_of(c)
        hit, src = None, None
        for d_, fo in zip(OLD_FOLDERS, folders):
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
    for q in qs:
        texts = sorted((by_id[c]["text"] for c in pools[str(q["id"])]), key=lambda t: -len(tok(t)))[:10]
        try:
            synth._make_compact_text_chunks(q["body"], [t + "\n" for t in texts])
        except RuntimeError:
            at_risk.append(str(q["id"]))
    meta.update(commit=commit, pythonhashseed=os.environ.get("PYTHONHASHSEED"), n_unique_pool=len(uniq),
                src_counts={s: sum(v["src"] == s for v in status.values()) for s in sorted({v["src"] for v in status.values()})},
                todo_ragmini=len(todo_r), todo_gold=len(todo_g), gold_doc_files=len({g["doc_key"] for g in todo_g}),
                at_risk=at_risk, carrier=str(dev[0]["id"]), new_kg=S["kg"])
    stage("seeds: " + json.dumps({k: v for k, v in meta.items() if k != "at_risk"}) + f"; at-risk questions (10-longest bound): {len(at_risk)}")
    json.dump({str(dev[0]["id"]): [rid(c) for c in todo_r]}, xopen(f"{RD}/extract_ragmini_distractors.json"))
    json.dump(todo_g, xopen(f"{RD}/extract_gold_todo.json"))
    json.dump(dict(meta=meta, seeds=seeds, pools=pools, status=status), xopen(out))
    if S["name"] == "test":
        report(["## Sanity check vs test_open7 (after seed retrieval, before KG extraction and generation)", "",
                f"Seeds at commit `{commit}`, PYTHONHASHSEED {meta['pythonhashseed']}. Identical top-10 seeds vs `output/bioasq/test_open7/seeds.json` "
                f"(dense: ids; MiniLM + BM25 (bm25s): ids and RRF scores), of 1400: {meta['sanity_vs_test_open7']} — **passed**.", "",
                f"- Seed rule re-check on all 200 dev questions vs the earlier dev open runs (dense top-10): {dchk}.",
                f"- Determinism over two independent encodings (top-20 ids and scores): {det}.",
                f"- Shared pool: {meta['mean_pool']:.1f} passages / question (test_open7: {meta['mean_pool_test_open7']:.1f}; on average "
                f"{meta['pool_overlap_test_open7']:.1f} passages in both), {len(uniq):,} unique. Seed lists differ (of 1400): {differ}.",
                f"- KG-64 records already present: " + ", ".join(f"{k} {v:,}" for k, v in meta["src_counts"].items()) +
                f" (todo: rag-mini {len(todo_r)}, gold {len(todo_g)}). Questions where the 10 longest pool passages exceed one prompt: {len(at_risk)}."])
    torch.cuda.empty_cache()
    stage(f"wrote {out}")


# ------------------------------------------------------------------ extract_gold (vLLM) -> staging folder
def stage_extract_gold(a, qs, commit):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from llama_index.llms.openai_like import OpenAILike
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))
    from extract_kg_bioasq_kg64 import extract_triplets, load_existing  # unchanged (ce5ca3b)

    stg = f"{S['rd']}/kg_staging/gold"
    os.makedirs(stg, exist_ok=True)
    todo = json.load(open(f"{S['rd']}/extract_gold_todo.json"))
    todo = [g for g in todo if g["chunk_key"] not in load_existing(stg, g["doc_key"])]
    stage(f"gold passages to extract: {len(todo)} -> staging {stg} (texts from corpus.jsonl)")
    if not todo:
        return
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
            cur = load_existing(stg, g["doc_key"])
            cur[g["chunk_key"]] = trip
            tmp = f"{stg}/.{g['doc_key']}.json.tmp"
            with open(tmp, "w") as f:
                json.dump(cur, f)
            os.replace(tmp, f"{stg}/{g['doc_key']}.json")  # staging only (this run's folder)
            done += 1
    stage(f"gold: extracted {done}, no triplets {empty}, failed {failed} in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ install: staging -> NEW files in the new KG folder
def stage_install(a, qs, commit):
    """Every todo passage's record is taken from the staging folders (rag-mini: extractor ce5ca3b output; gold: extract_gold), grouped
    per doc file, and written as a NEW file in S['kg']: temp file + fsync, os.link to the final name (fails if it exists, so nothing is
    ever overwritten), unlink the temp file. Records of the carrier question's own passages that the extractor adds are not installed."""
    P = json.load(open(f"{S['rd']}/seeds.json"))
    by_id = {c["id"]: c for c in load_corpus()}
    raw = raw_keys(json.load(open(DEV)) + json.load(open(TEST)))
    stg = {"ragmini": KGFolder(f"{S['rd']}/kg_staging/ragmini"), "gold": KGFolder(f"{S['rd']}/kg_staging/gold")}
    files, missing = {}, []
    for cid, s in P["status"].items():
        if s["src"] != "todo":
            continue
        c = by_id[cid]
        hit = lookup(c, s["doc_key"], stg["ragmini" if c["source"] == "ragmini" else "gold"], raw)
        if hit is None:
            missing.append(cid)
            continue
        files.setdefault(s["doc_key"], {})[hit[0]] = hit[1]
    if missing:
        sys.exit(f"{len(missing)} todo passages have no staged record (first {missing[:5]}); not installing")
    os.makedirs(S["kg"], exist_ok=True)
    clash = sorted(k for k in files if os.path.exists(f"{S['kg']}/{k}.json"))
    if clash:
        sys.exit(f"{len(clash)} target files already exist in {S['kg']} (first {clash[:5]}); not installing")
    for k, rec in sorted(files.items()):
        tmp, dst = f"{S['kg']}/.{k}.json.tmp.{os.getpid()}", f"{S['kg']}/{k}.json"
        with open(tmp, "x") as f:
            json.dump(rec, f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, dst)  # atomic, never replaces an existing file
        finally:
            os.unlink(tmp)
    n = sum(len(v) for v in files.values())
    json.dump(dict(commit=commit, files=sorted(files), n_records=n), xopen(f"{S['rd']}/kg_installed.json"))
    stage(f"installed {len(files)} new files ({n} records) in {S['kg']}")


# ------------------------------------------------------------------ coverage + exact split check (no vLLM)
def build_cands(P, by_id):
    nid = lambda cid: "##".join(node_of(by_id[cid]))
    cands = {q: [(*node_of(by_id[c]), by_id[c]["text"]) for c in p] for q, p in P["pools"].items()}
    seeds = {r: {q: [[nid(c), s] for c, s in v] for q, v in P["seeds"][r].items()} for r in RUNS}
    return cands, seeds


def stage_coverage(a, qs, commit):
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
    RD = S["rd"]
    out = f"{RD}/open_kg.json"
    if os.path.exists(out) or "## KG-64 coverage" in open(S["rep"]).read():
        sys.exit("coverage already done; refusing")
    P = json.load(open(f"{RD}/seeds.json"))
    m = P["meta"]
    inst = json.load(open(f"{RD}/kg_installed.json"))
    corpus = load_corpus()
    by_id = {c["id"]: c for c in corpus}
    raw = raw_keys(json.load(open(DEV)) + json.load(open(TEST)))
    folders = {os.path.basename(d): KGFolder(d) for d in OLD_FOLDERS}
    newf = KGFolder(S["kg"])
    st, kg, missing, new = P["status"], {}, [], {"ragmini": [0, 0], "gold": [0, 0]}
    for cid, s in st.items():
        if s["src"] == "todo":
            hit = lookup(by_id[cid], s["doc_key"], newf, raw)
            if hit is None:
                missing.append(cid)
                continue
            new[by_id[cid]["source"]][0] += 1
            new[by_id[cid]["source"]][1] += not hit[1]
            s.update(src=os.path.basename(S["kg"]), key=hit[0], n_trip=len(hit[1]))
            trip = hit[1]
        else:
            trip = folders[s["src"]].get(s["doc_key"])[s["key"]]
        kg.setdefault(s["doc_key"], {})[cid] = trip
    if missing:
        sys.exit(f"{len(missing)} pool passages have no extraction record: {missing[:5]}")
    has = lambda cid: bool(st[cid]["n_trip"])
    qids = [str(q["id"]) for q in qs]
    n = len(qids)
    L = ["## KG-64 coverage and prompt-split check (before the answer runs)", "",
         f"Code: `code/tools/test_open_bm25s.py`, branch `test/open-bm25s`, seeds at commit `{m['commit']}`, this stage at `{commit}`.", "",
         f"- Shared pool (union of all 7 configurations' top-20, order {', '.join(POOL_ORDER)}): {m['mean_pool']:.1f} passages / question, "
         f"{m['n_unique_pool']:,} unique.",
         "- KG-64 records before: " + ", ".join(f"{k} {v:,}" for k, v in m["src_counts"].items()) + ".",
         f"- New files in `{os.path.relpath(S['kg'], M)}/`: {len(inst['files']):,} (rag-mini {new['ragmini'][0]:,} passages via extractor ce5ca3b, "
         f"{new['ragmini'][1]} without triplets; gold {new['gold'][0]:,} via the extract_triplets wrapper, {new['gold'][1]} without triplets), "
         "written via a staging folder with an atomic no-overwrite install. Every pool passage has an extraction record.", "",
         "| Run | seeds with triplets / 10 | questions with all 10 seeds covered |", "|---|---|---|"]
    for r in RUNS:
        sw = np.mean([sum(has(c) for c, _ in P["seeds"][r][q]) for q in qids])
        full = sum(all(has(c) for c, _ in P["seeds"][r][q]) for q in qids)
        L.append(f"| {NUM[r]}. {NAME[r]} | {sw:.2f} | {full}/{n} |")
    L += ["", f"Pool passages with triplets: {np.mean([sum(has(c) for c in P['pools'][q]) for q in qids]):.1f} / question (of {m['mean_pool']:.1f})."]

    K.init_models(SimpleNamespace(llm_model=a.llm_model, llm_api_base="http://127.0.0.1:9/v1", llm_timeout=200, max_tokens=256,
                                  embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cpu"))
    synth = K.get_response_synthesizer(response_mode=K.ResponseMode.COMPACT, text_qa_template=PromptTemplate(K.QA_PROMPT))
    tok = Settings.tokenizer
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    cands, seeds = build_cands(P, by_id)
    byq = {str(q["id"]): q for q in qs}
    exact = {}
    for qid in m["at_risk"]:
        q = byq[qid]
        for r in RUNS:
            ents, dc, ci, subkg = K.build_chunks(cands[qid], kg)
            byn = {n_.id_: n_ for n_ in dedup_chunks(dc)}
            nodes = [NodeWithScore(node=byn[i], score=float(sc)) for i, sc in seeds[r][qid]]
            qb = QueryBundle(q["body"])
            for pp in (KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=subkg, chunks_index=ci, expansion="entity+siblings"),
                       GraphFilterPostProcessor(dataset="bioasq", use_tpt=False, topk=10, ents=ents, doc2kg=subkg, chunks_index=ci, reranker=reranker),
                       NaivePostprocessor(dataset="bioasq")):
                nodes = pp.postprocess_nodes(nodes, query_bundle=qb)
            texts = [n_.node.get_content(metadata_mode="llm") for n_ in nodes]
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
          f"their actual final contexts were checked exactly for all 7 configurations. Contexts that overflow (expected overflow-fallback "
          f"triggers in the answer runs): {len(exact)}" + (":" if exact else "."), ""]
    if exact:
        L += ["| Question | Run | chunks | context tokens | after fallback: chunks dropped → context tokens (budget) |", "|---|---|---|---|---|"]
        for k, v in sorted(exact.items()):
            qq, rr = k.split("|")
            fb = v.get("fallback")
            L.append(f"| {qq} | {NAME[rr]} | {v['n_chunks']} | {v['context_tokens']} | "
                     + (f"{len(fb['dropped'])} → {fb['after']['context_tokens']} ({fb['budget']})" if fb else f"FAILED: {v['fallback_error']}") + " |")
    json.dump(dict(meta=dict(commit=commit, seeds_commit=m["commit"], new=new, added_files=inst["files"],
                             exact=exact, expected_fallbacks=sorted(exact)), kg=kg, status=st), xopen(out))
    if bad:
        L += ["", f"**STOPPED before the answer runs:** {len(bad)} context(s) cannot be fixed by the overflow fallback."]
        report(L)
        sys.exit("overflow the fallback cannot fix; stopping")
    report(L)


# ------------------------------------------------------------------ answers (vLLM)
def stage_answers(a, qs, commit):
    from FlagEmbedding import FlagReranker
    import kg_rag_distractor as K
    reenable_logging()

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    if a.run not in RUNS:
        sys.exit(f"unknown run {a.run}")
    RD = S["rd"]
    path = f"{RD}/{a.run}_h0.json"
    if os.path.exists(path) or os.path.exists(path + ".partial"):
        sys.exit(f"{path} (or .partial) exists; refusing")
    P = json.load(open(f"{RD}/seeds.json"))
    G = json.load(open(f"{RD}/open_kg.json"))
    by_id = {c["id"]: c for c in load_corpus()}
    cands, seeds = build_cands(P, by_id)
    args = TF.base_args(a, path)  # test_final flags: overflow_fallback=True, RERANK_BS 8, KG2RAG entity+siblings
    args.run_tag = a.run
    stage(f"START {a.run} ({NAME[a.run]}) on {len(qs)} {S['name']} questions, open retrieval, shared 7-configuration pool, "
          f"overflow_fallback={args.overflow_fallback} -> {path}")
    K.init_models(args)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = None
    K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    K.build_retriever = TF.fixed_retriever(seeds[a.run])
    t0 = time.time()
    pred = K.predict(args, qs, G["kg"], reranker, lookup_hf, all_ids)
    pred["meta"] = dict(commit=commit, pythonhashseed=0, run=a.run, name=NAME[a.run], split=S["name"],
                        setting="open, shared 7-configuration pool (bm25s)", mode="KG2RAG entity+siblings", rerank_bs=8,
                        context_window_fix="e063e00", overflow_fallback=True, overflow_fallback_triggers=args.overflow_log)
    K.write_json(pred, path)
    dl = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))
    same = sum(pred["seed_docs"][str(q["id"])] == dl([c for c, _ in seeds[a.run][str(q["id"])]]) for q in qs)
    info = dict(run=a.run, commit=commit, seconds=round(time.time() - t0), seeds_match=same, n=len(pred["answer"]),
                empty=sum(not v for v in pred["answer"].values()), overflow_fallbacks=[t["qid"] for t in args.overflow_log])
    json.dump(info, xopen(f"{RD}/{a.run}_h0.info.json"))
    stage(f"DONE {a.run}: {info}")
    if same != len(qs):
        sys.exit(3)


# ------------------------------------------------------------------ timing study (vLLM; one configuration's models at a time)
def stage_timing(a, qs, commit):
    import gc
    import torch
    from FlagEmbedding import FlagReranker
    from llama_index.core import Settings
    from llama_index.core.embeddings import MockEmbedding
    import kg_rag_distractor as K
    from open_step0 import ranked_top
    from retrievers import min_max_normalize, tokenize
    reenable_logging()

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    RD = S["rd"]
    TQ = S["timing_q"]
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
    bs = bm25s_scorer(corpus)  # index built once, outside the timed path
    args = TF.base_args(a, f"{RD}/timing_unused.json")
    args.device = "cpu"  # init_models: LLM client + Llama tokenizer; its default embed model is replaced below
    K.init_models(args)
    # open retrieval: seeds come from the corpus index (timed below); the per-question pool VectorStoreIndex is not used by the
    # fixed seeds, so it gets a zero-cost mock embedding here (as test_open7)
    Settings.embed_model = MockEmbedding(embed_dim=8)
    gc.collect()
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = None
    K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    live = {}
    K.build_retriever = TF.fixed_retriever(live)
    T, same_ans, same_seed, outside, gpu = {}, {}, {}, {}, {}
    for r in TIMED:
        e, lex = CFG[r]
        torch.cuda.reset_peak_memory_stats()
        reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
        enc = encoder(e) if e else None
        qenc = None if e is None else (lambda t: enc.q([t])[0]) if e == "medcpt" else (lambda t: np.asarray(enc.m.get_query_embedding(t), dtype=np.float32))
        args.run_tag = f"timing:{r}"
        main = json.load(open(f"{RD}/{r}_h0.json"))["answer"]
        times, eq, eqs, out_n = [], 0, 0, 0
        for i, q in enumerate(qs[:TQ[1]]):
            qid = str(q["id"])
            t0 = time.perf_counter()
            # live corpus retrieval: query encoding (GPU) + dense search over the corpus and/or tokenise + bm25s (+ RRF), top-10
            d = mats[e] @ qenc(q["body"]) if e else None
            lx = bm25s_scores(bs, tokenize(q["body"])) if lex else None
            sc = fuse(d, lx) if RRF(r) else (d if e else lx)
            top = ranked_top(sc, ids, qid, 10)
            if RRF(r):
                items = [[ids[j], float(sc[j])] for j in top]
            else:
                pidx = [pos[c] for c in P["pools"][qid]]
                mm = dict(zip(pidx, min_max_normalize([float(sc[j]) for j in pidx])))
                items = [[ids[j], float(mm[j])] if j in mm else None for j in top]
            if any(x is None or x[0] not in by_id or x[0] not in P["pools"][qid] for x in items):
                out_n += i >= TQ[0]
                live[qid] = stored[r][qid]  # a live seed outside the shared pool: use the stored seeds (counted)
            else:
                live[qid] = [[nid(c), s] for c, s in items]
            sid, ans, sup, sd = K.process_sample(args, q, G["kg"], reranker, lookup_hf, all_ids)
            dt = time.perf_counter() - t0
            if i >= TQ[0]:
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
    json.dump(dict(meta=dict(commit=commit, pythonhashseed=0, questions=f"{S['name']}[{TQ[0]}:{TQ[1]}] ({S['name']}[0:{TQ[0]}] warm-up)",
                             note="as test_open7: one configuration's models (query encoder + bge-reranker-large, RERANK_BS 8) loaded at a time and "
                                  "freed before the next; per question, one at a time: live corpus retrieval (query encoding on the GPU, dense search "
                                  "over the cached corpus embeddings, tokenise + bm25s (+ RRF) on the CPU, top-10), shared pool, KG expansion, "
                                  "GraphFilter + reranker, overflow fallback, one reader call to vLLM; pool VectorStoreIndex with a zero-cost mock embedding"),
                   timing=T, live_seeds_equal_stored=same_seed, live_seed_outside_pool=outside, answers_equal_main_run=same_ans,
                   peak_torch_gpu_gib=gpu, overflow_fallback_triggers=args.overflow_log), xopen(out))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ CPU query latency + bm25s index build (no GPU)
def stage_latency(a, qs, commit):
    import torch
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from embedders_dev import EMB
    from open_step0 import ranked_top
    from retrievers import BM25sScorer, tokenize

    RD = S["rd"]
    TQ = S["timing_q"]
    out = f"{RD}/latency.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    corpus = load_corpus()
    ids = [c["id"] for c in corpus]
    texts = [q["body"] for q in qs[TQ[0]:TQ[1]]]
    # bm25s index build on the CPU (corpus tokenisation + indexing), 3 repetitions
    build = []
    for _ in range(3):
        t0 = time.perf_counter()
        toks = [tokenize(c["text"]) for c in corpus]
        t1 = time.perf_counter()
        bs = BM25sScorer(toks)
        build.append(dict(tokenise_s=t1 - t0, index_s=time.perf_counter() - t1))
    sz = bs.model.scores
    bm25s_mb = sum(np.asarray(sz[k]).nbytes for k in ("data", "indices", "indptr")) / 2 ** 20
    mats = corpus_mats()
    # lexical parts once (independent of the embedder): tokenise, bm25s scores, top-10 (BM25 only)
    tl = {"tokenise": [], "bm25s": [], "bm25_top": []}
    lex = []
    for qq in texts:
        t0 = time.perf_counter(); qt = tokenize(qq); tl["tokenise"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); s2 = bm25s_scores(bs, qt); tl["bm25s"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); ranked_top(s2, ids, "x", 10); tl["bm25_top"].append(time.perf_counter() - t0)
        lex.append(s2)
    res = {}
    for e in ("mxbai", "medcpt", "minilm"):  # one model at a time
        if e == "medcpt":
            m = medcpt_query("cpu")
            qenc = lambda t: medcpt_q_cpu(m, t)
        else:
            enc = HuggingFaceEmbedding(model_name=EMB[e], device="cpu")
            qenc = lambda t: np.asarray(enc.get_query_embedding(t), dtype=np.float32)
        qenc(texts[0])
        t = {"enc": [], "dense": [], "fuse": []}
        for k, qq in enumerate(texts):
            t0 = time.perf_counter(); v = qenc(qq); t["enc"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); d = mats[e] @ v; ranked_top(d, ids, "x", 10); t["dense"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); ranked_top(fuse(d, lex[k]), ids, "x", 10); t["fuse"].append(time.perf_counter() - t0)
        res[e] = {k: 1000 * float(np.mean(v)) for k, v in t.items()}
        stage(f"latency {e}: {res[e]}")
        if e == "medcpt":
            del m
        else:
            del enc
    res["lexical"] = {k: 1000 * float(np.mean(v)) for k, v in tl.items()}
    arms = {}
    for r, (e, lx) in CFG.items():
        if e is None:
            arms[r] = res["lexical"]["tokenise"] + res["lexical"]["bm25s"] + res["lexical"]["bm25_top"]
        else:
            arms[r] = res[e]["enc"] + res[e]["dense"] + (res["lexical"]["tokenise"] + res["lexical"]["bm25s"] + res[e]["fuse"] if lx else 0.0)
    bmean = {k: float(np.mean([b[k] for b in build])) for k in ("tokenise_s", "index_s")}
    json.dump(dict(meta=dict(commit=commit, n_queries=len(texts), torch_threads=torch.get_num_threads(), questions=f"{S['name']}[{TQ[0]}:{TQ[1]}]",
                             note="batch size 1, CPU: BM25 only = tokenise + bm25s + top-10; dense = query encoding + dense search over the open "
                                  "corpus + top-10; hybrid = dense + tokenise + bm25s + RRF (on the bm25s scores) + top-10"),
                   parts_ms=res, arms_ms=arms, bm25s_index_mb=bm25s_mb, bm25s_build=dict(reps=build, mean=bmean,
                   total_s=bmean["tokenise_s"] + bmean["index_s"])), xopen(out))
    stage(f"latency arms (ms/query, CPU): {arms}; bm25s index {bm25s_mb:.1f} MB, build {bmean}; wrote {out}")


# ------------------------------------------------------------------ score (CPU)
def stage_score(a, qs, commit):
    from scipy.stats import binomtest, t as tdist
    RD = S["rd"]
    if "## Results" in open(S["rep"]).read():
        sys.exit("results already present; refusing")
    if DECL not in open(S["stats"]).read():
        sys.exit("the pre-declared comparisons must be at the top of the internal stats file")
    test = S["name"] == "test"
    gold = {str(q["id"]): q for q in qs}
    qids = list(gold)
    N = len(qids)
    P = json.load(open(f"{RD}/seeds.json"))
    G = json.load(open(f"{RD}/open_kg.json"))["meta"]
    TIM = json.load(open(f"{RD}/timing.json"))
    LAT = json.load(open(f"{RD}/latency.json"))
    COST = json.load(open(f"{EA}/answers/cost.json"))
    CE = COST["embedders"]
    pos = {c["id"]: i for i, c in enumerate(load_corpus())}
    labels = json.load(open(f"{OLD}/labels_test.json"))["labels"] if test else None
    lab = [q for q in qids if labels[q]["containment_ab"]] if test else []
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
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")

    def ret(r, q):
        lst, ab = [pos[c] for c, _ in P["seeds"][r][q]], set(labels[q]["containment_ab"])
        return dict(h5=int(any(i in ab for i in lst[:5])), h10=int(any(i in ab for i in lst[:10])),
                    mrr=next((1.0 / k for k, i in enumerate(lst[:10], 1) if i in ab), 0.0))
    qual = {r: dict(s=mean([R[r][q]["s"] for q in qids]), l=mean([R[r][q]["l"] for q in qids]), r=mean([R[r][q]["r"] for q in common]),
                    **{k: mean([ret(r, q)[k] for q in lab]) for k in ("h5", "h10", "mrr")}) for r in RUNS}
    qc = lambda x: f"{x['s']:.3f} | {x['l']:.3f} | {x['r']:.3f} | {x['h5']:.3f} | {x['h10']:.3f} | {x['mrr']:.3f}"
    QH = "SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10"
    obs = sorted(f"{t['qid']}|{r}" for r in RUNS for t in trig[r])
    tm = TIM["meta"]
    lx = LAT
    bm_min = LAT["bm25s_build"]["total_s"] / 60

    def params(e):
        return "0 (no learned parameters)" if e is None else f"{CE[e]['params_m']:.1f} M"

    def index(e, lex):
        return " + ".join(([f"dense {CE[e]['index_mb']:.0f} MB"] if e else []) + ([f"BM25 (bm25s) {lx['bm25s_index_mb']:.0f} MB"] if lex else []))

    def encoding(e, lex):
        dense = f"{CE[e]['enc_cuda_corpus_min_extrap']:.1f} min / {CE[e]['enc_cpu_corpus_min_extrap']:.0f} min" if e else "n/a (no GPU) / "
        bm = f"BM25 index {bm_min:.2f} min (CPU)"
        return (dense + (f"; + {bm}" if lex else "")) if e else f"n/a / {bm}"
    L = ["## Results", "",
         f"Code: branch `test/open-bm25s`; seeds / KG / answers at commit `{P['meta']['commit']}` / `{G['commit']}` / "
         + ", ".join(f"{r} `{info[r]['commit']}`" for r in RUNS) + f"; timing `{tm['commit']}`, latency `{LAT['meta']['commit']}`, scoring `{commit}`. "
         f"PYTHONHASHSEED = {P['meta']['pythonhashseed']} in every stage. Log: `output/logs/test_open_bm25s.log`.", "",
         "### Checks", "",
         "- Runs (answers / empty / seed docs = seeds): " + "; ".join(f"{r} {info[r]['n']}/{info[r]['empty']}/{info[r]['seeds_match']}" for r in RUNS) + ".",
         f"- **Overflow fallback**: expected from the exact check {G['expected_fallbacks'] or 'none'}; triggered {len(obs)} time(s)"
         + (": " + "; ".join(f"question {t['qid']} / {NAME[r]}: dropped {len(t['dropped'])} chunk(s), context {t['before']['context_tokens']} → "
                             f"{t['after']['context_tokens']} tokens (budget {t['budget']})" for r in RUNS for t in trig[r]) if obs else "")
         + f" ({'as expected' if obs == G['expected_fallbacks'] else 'DIFFERS from the expectation'}).",
         "- Timing study (live corpus retrieval): live seeds = stored seeds " + ", ".join(f"{r} {v}/{TIM['timing'][r]['n']}" for r, v in TIM["live_seeds_equal_stored"].items())
         + "; answers = main run " + ", ".join(f"{r} {v}/{TIM['timing'][r]['n']}" for r, v in TIM["answers_equal_main_run"].items())
         + "; live seeds outside the shared pool: " + ", ".join(f"{r} {v}" for r, v in TIM["live_seed_outside_pool"].items()) + ".", "",
         f"Metrics: strict SAcc and LAcc over all {N:,} questions (n = {N}); ROUGE-2 F1 (justification vs the first ideal answer) over the "
         f"**n = {len(common)}** questions where all 7 runs have a justification; Hit@5 / Hit@10 / MRR@10 of the top-10 seeds (passage level) over "
         f"the **n = {len(lab)}** questions with ≥ 1 containment answer-bearing passage (test_open's `labels_test.json`)."
         + ("" if test else " (Dry run on dev: no labels, retrieval metrics not computed.)"), "",
         "### Table 5.1 — main comparison (open retrieval, test, KG2RAG mode, one shared 7-configuration pool)", "",
         f"| Configuration | {QH} | Params | Index size | Corpus encoding (GPU / CPU) | Query latency (CPU) | End-to-end time / question |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in TIMED:
        e, lex = CFG[r]
        L.append(f"| {NUM[r]}. {NAME[r]} | {qc(qual[r])} | {params(e)} | {index(e, lex)} | {encoding(e, lex)} | {LAT['arms_ms'][r]:.1f} ms | "
                 f"{TIM['timing'][r]['mean_s']:.2f} s |")
    L += ["", f"Cost columns: Params, dense index size (46,242-passage open corpus, float32 N × d × 4) and dense corpus encoding time reused from "
          f"the earlier cost measurement as in test_open7 (`output/bioasq/embedders/answers/cost.json`, commit {COST['meta']['commit']}; GPU = "
          f"{COST['meta']['gpu']}; **CPU encoding time extrapolated** from a 200-passage sample; MedCPT parameters = query + article encoders). "
          f"BM25 (bm25s) index = sparse score matrix (data + indices + indptr); its build time (corpus tokenisation + indexing, CPU, mean of 3) "
          f"was measured in this run (`latency.json`): {LAT['bm25s_build']['mean']['tokenise_s']:.1f} s + {LAT['bm25s_build']['mean']['index_s']:.1f} s. "
          f"Query latency = mean per query, batch size 1, CPU, {LAT['meta']['n_queries']} questions, {LAT['meta']['torch_threads']} torch threads: "
          "query encoding + dense search + top-10, and for BM25 tokenisation + bm25s scoring (+ RRF) + top-10. End-to-end = timing study, mean over "
          f"{TIM['timing'][TIMED[0]]['n']} questions one at a time after {S['timing_q'][0]} warm-up (`timing.json`): live corpus retrieval (query encoding on the GPU), "
          "shared pool, KG expansion, GraphFilter + reranker, one vLLM call; one configuration's models loaded at a time.", "",
          "### Table 5.2 — dense encoders (dense only)", "",
          f"| Encoder | Params | {QH} |", "|---|---|---|---|---|---|---|---|"]
    for r in ("mxbai_dense", "medcpt_dense", "minilm_dense"):
        L.append(f"| {NUM[r]}. {NAME[r]} | {params(CFG[r][0])} | {qc(qual[r])} |")
    L += ["", "### Table 5.3 — dense only vs + BM25 (bm25s) RRF, per encoder", "",
          f"| Encoder | Retrieval | {QH} |", "|---|---|---|---|---|---|---|---|"]
    for e in ("mxbai", "medcpt", "minilm"):
        L.append(f"| {ENC_NAME[e]} | {NUM[e + '_dense']}. dense only | {qc(qual[e + '_dense'])} |")
        L.append(f"| | {NUM[e + '_bm25s']}. + BM25 (bm25s) RRF | {qc(qual[e + '_bm25s'])} |")

    # differences vs test_open7 (test only)
    if test:
        O7S = json.load(open(f"{O7}/scores.json"))
        O7P = json.load(open(f"{O7}/seeds.json"))
        ident = {r: sum(json.load(open(f"{O7}/{r}_h0.json"))["answer"][q] == preds[r][q] for q in qids) for r in O7_RUNS}
        L += ["", "### Differences vs test_open7", "",
              "- BM25 is the bm25s implementation (method robertson, k1 1.5, b 0.75, `retrievers.BM25sScorer`, same tokens as test_open7's "
              "MiniLM + BM25 (bm25s) row) in every configuration; no rank_bm25 configuration. New configurations: BM25 only (bm25s), "
              "mxbai + BM25 (bm25s) RRF, MedCPT + BM25 (bm25s) RRF. BM25 only seed score = min-max of the bm25s scores over the shared pool.",
              f"- Shared pool = union of this run's 7 top-20s: {P['meta']['mean_pool']:.1f} passages / question (test_open7: "
              f"{P['meta']['mean_pool_test_open7']:.1f}; {P['meta']['pool_overlap_test_open7']:.1f} in both on average).",
              "- The 4 configurations also in test_open7 have identical top-10 seeds (sanity check: " + str(P["meta"]["sanity_vs_test_open7"])
              + "); the dense-only seed scores are min-max normalised over the new pool and the candidate pool differs, so their answers can "
              "differ. Identical answers vs test_open7 (of 1400): " + ", ".join(f"{NAME[r]} {v}" for r, v in ident.items()) + ".",
              "- Quality old (test_open7) → new: " + "; ".join(f"{NAME[r]} SAcc {O7S['quality'][r]['s']:.3f} → {qual[r]['s']:.3f}, LAcc "
                                                            f"{O7S['quality'][r]['l']:.3f} → {qual[r]['l']:.3f}" for r in O7_RUNS)
              + f" (ROUGE-2 common sets differ: test_open7 n = {O7S['n_rouge_common']}, here n = {len(common)}; retrieval metrics are identical by the sanity check).",
              "- Cost: BM25 index size and build time are bm25s only; the query latency now includes query tokenisation and times RRF on the "
              "bm25s scores (test_open7 timed tokenisation-free bm25s scoring and RRF on the rank_bm25 vector); end-to-end timing covers "
              "configurations 1, 2, 4, 6, 7 only."]
    L.append("")

    # internal statistics (separate file; the pre-declared header was written before scoring)
    def mcn(arm, ref, Ra=R, Rb=R):
        ao = sum(Ra[arm][q]["s"] and not Rb[ref][q]["s"] for q in qids)
        ro = sum(Rb[ref][q]["s"] and not Ra[arm][q]["s"] for q in qids)
        return ao, ro, (binomtest(min(ao, ro), ao + ro, 0.5).pvalue if ao + ro else 1.0)

    def mrow(lab_, arm, ref):
        ao, ro, p = mcn(arm, ref)
        return f"| {lab_} | {100 * (qual[arm]['s'] - qual[ref]['s']):+.1f} | {ao} / {ro} | {p:.4f} |"
    d = np.array([R["minilm_bm25s"][q]["s"] - R["mxbai_dense"][q]["s"] for q in qids], dtype=float)
    dm, se, marg = d.mean(), d.std(ddof=1) / np.sqrt(N), 0.03
    p_lo, p_hi = (1 - tdist.cdf((dm + marg) / se, N - 1), tdist.cdf((dm - marg) / se, N - 1)) if se > 0 else (float("nan"),) * 2
    ci = (dm - tdist.ppf(0.95, N - 1) * se, dm + tdist.ppf(0.95, N - 1) * se)
    TH = ["| Comparison | Δ strict SAcc (points) | arm-only / reference-only | McNemar p |", "|---|---|---|---|"]
    I = ["", "## Results (scoring commit `%s`; answers at `%s`; strict SAcc over %d questions; McNemar exact, two-sided)" % (commit, P["meta"]["commit"], N), "",
         "### Primary: 7. MiniLM + BM25 (bm25s) RRF vs 2. mxbai dense only", "",
         "TOST equivalence, margin ±3 points strict SAcc (paired per-question differences, two one-sided paired t-tests, α = 0.05):", "",
         f"- mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points",
         f"- p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; TOST p = {max(p_lo, p_hi):.4f} → "
         f"{'equivalent within ±3 points' if max(p_lo, p_hi) < 0.05 else 'equivalence NOT shown within ±3 points'}", "", *TH,
         mrow("7. MiniLM + BM25 (bm25s) RRF vs 2. mxbai dense only", "minilm_bm25s", "mxbai_dense"), "",
         "### Secondary: 7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only", "", *TH,
         mrow("7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only", "minilm_bm25s", "minilm_dense"), "",
         "### Exploratory (not corrected for multiplicity)", "", *TH,
         mrow("7. MiniLM + BM25 (bm25s) RRF vs 1. BM25 only (bm25s)", "minilm_bm25s", "bm25s"),
         mrow("3. mxbai + BM25 (bm25s) RRF vs 2. mxbai dense only", "mxbai_bm25s", "mxbai_dense"),
         mrow("5. MedCPT + BM25 (bm25s) RRF vs 4. MedCPT dense only", "medcpt_bm25s", "medcpt_dense"), ""]
    if test:
        RO = O7S["perq"]
        I += ["Old (test_open7) vs new (this run) for the 4 configurations in both (same top-10 seeds; different pool):", "",
              "| Configuration | Strict SAcc old → new | identical answers | new-only / old-only, McNemar p |", "|---|---|---|---|"]
        for r in O7_RUNS:
            ao, ro, p = mcn(r, r, R, {r: RO[r]})
            I.append(f"| {NAME[r]} | {O7S['quality'][r]['s']:.3f} → {qual[r]['s']:.3f} | {ident[r]}/1400 | {ao} / {ro}, p = {p:.4f} |")
        I.append("")
    json.dump(dict(meta=dict(commit=commit, answers_commit=P["meta"]["commit"]), quality=qual, n=N, n_rouge_common=len(common), n_ab=len(lab),
                   overflow_fallback_triggers=obs, perq=R), xopen(f"{RD}/scores.json"))
    with open(S["stats"], "a") as f:
        f.write("\n".join(I) + "\n")
    report(L)
    print("\n".join(I))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=tuple(SPLIT), required=True)
    p.add_argument("--stage", choices=("seeds", "extract_gold", "install", "coverage", "answers", "timing", "latency", "score"), required=True)
    p.add_argument("--run")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    S.update(SPLIT[a.split], name=a.split)
    commit = TF.git_commit()
    qs = load_qs()
    stage(f"test_open_bm25s split={a.split} stage={a.stage} run={a.run} commit={commit}")
    {"seeds": stage_seeds, "extract_gold": stage_extract_gold, "install": stage_install, "coverage": stage_coverage,
     "answers": stage_answers, "timing": stage_timing, "latency": stage_latency, "score": stage_score}[a.stage](a, qs, commit)


if __name__ == "__main__":
    main()
