"""The open-retrieval test of the thesis (Chapter 5): 7 seed configurations, one shared pool per question, KG2RAG mode.

Run from code/ with PYTHONHASHSEED=0 (scripts/run_test.sh runs every stage, starting and stopping vLLM):
    python run_test.py --stage seeds                 # GPU (query encoders), no vLLM: seeds of the 7 configurations, pools
    python run_test.py --stage kg                    # vLLM: KG-64 records of every pool passage (extracts the missing ones)
    python run_test.py --stage answers --run R       # vLLM + GPU reranker: KG2RAG answers of configuration R (7 runs)
    python run_test.py --stage timing                # vLLM: end-to-end time per question, configurations 1, 2, 4, 6, 7
    python run_test.py --stage latency               # CPU: query latency of every configuration, bm25s index build
    python run_test.py --stage cost                  # GPU, no vLLM: params, index size, corpus encoding time
    python run_test.py --stage score                 # CPU: Tables 5.1-5.3 and the statistics -> results.md

Outputs go to --out (default output/bioasq/<--name>); no file is ever overwritten, and every output records the commit
(the working tree must be committed). The thesis results are output/bioasq/test_open_bm25s/, produced by the same
stages; scripts/chapter5_tables.py re-scores them.

Inputs: data/bioasq/test_1400.json (+ dev_200.json), the open corpus, labels and corpus embeddings
(preprocess/build_open_corpus.py, preprocess/encode_corpus.py), model/bge-reranker-large, and the KG-64 folders
--kg_dirs, read in order (default: data/bioasq/kgs/kg64.json, the merged thesis folders; the folders themselves if it
is absent). New KG records go to --new_kg as new files only.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus as C  # noqa: E402
from retrievers import (CONFIGS, NAME, RUNS, BM25sScorer, config_scores, is_rrf, min_max_normalize, ranked_top,  # noqa: E402
                        rrf, seeds_and_pool, tokenize)

TIMED = ("bm25s", "mxbai_dense", "medcpt_dense", "minilm_dense", "minilm_bm25s")  # configurations 1, 2, 4, 6, 7
TIMING_Q = (5, 105)  # questions 0-4 warm up, 5-104 are timed


def stage(msg):
    print(f"[{time.strftime('%F %T')}] [PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'unset')}] {msg}", flush=True)


def git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    git = lambda *c: subprocess.run(["git", *c], cwd=here, capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--").returncode:
        sys.exit("commit all changes before producing results")
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def xopen(path):
    if os.path.exists(path):
        sys.exit(f"refusing to overwrite {path}")
    return open(path, "x")


def need_hashseed():
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")


def corpus_mats():
    return {e: np.load(p) for e, p in C.EMB_FILES.items()}


def candidates(P, by_id):
    """Per question the pipeline's candidate pool [(doc_key, chunk_key, text)] and per configuration its seeds by node id."""
    cands = {q: [(*C.node_of(by_id[c]), by_id[c]["text"]) for c in p] for q, p in P["pools"].items()}
    seeds = {r: {q: [[C.node_id(by_id[c]), s] for c, s in v] for q, v in P["seeds"][r].items()} for r in RUNS}
    return cands, seeds


# ------------------------------------------------------------------ seeds
def stage_seeds(a, qs, commit):
    from embedders import encode_queries

    out = f"{a.out}/seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    corpus = C.load_corpus()
    ids = [c["id"] for c in corpus]
    bs = BM25sScorer([tokenize(c["text"]) for c in corpus])
    P = corpus_mats()
    Q = encode_queries([q["body"] for q in qs])
    seeds, pools = {r: {} for r in RUNS}, {}
    for j, q in enumerate(qs):
        qid = str(q["id"])
        sc = config_scores({e: P[e] @ Q[e][j] for e in P}, bs.scores(tokenize(q["body"])))
        pools[qid], s, _ = seeds_and_pool(qid, sc, ids)
        for r in RUNS:
            seeds[r][qid] = s[r]
    meta = dict(commit=commit, pythonhashseed=os.environ.get("PYTHONHASHSEED"), split=a.split, n_questions=len(qs),
                mean_pool=float(np.mean([len(p) for p in pools.values()])), n_unique_pool=len({c for p in pools.values() for c in p}))
    json.dump(dict(meta=meta, seeds=seeds, pools=pools), xopen(out))
    stage(f"seeds: {meta}; wrote {out}")


# ------------------------------------------------------------------ KG-64 records of the pool passages
def stage_kg(a, qs, commit):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "preprocess"))
    import extract_kg64 as X

    out = f"{a.out}/open_kg.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    P = json.load(open(f"{a.out}/seeds.json"))
    by_id = {c["id"]: c for c in C.load_corpus()}
    uniq = [by_id[c] for c in sorted({c for p in P["pools"].values() for c in p})]
    store = C.KGStore(a.kg_dirs, C.load_questions("dev") + C.load_questions("test"))
    todo = [c for c in uniq if store.find(c) is None]
    stage(f"{len(uniq):,} unique pool passages; {len(todo):,} without a KG-64 record in {[os.path.basename(d) for d in store.dirs]}")
    installed = {}
    if todo:
        if os.path.exists(a.new_kg):
            sys.exit(f"{a.new_kg} already exists; give a new folder with --new_kg")
        staging = f"{a.out}/kg_staging"
        _, _, failed = X.extract(todo, staging, X.make_llm(), log=stage)
        if failed:
            sys.exit(f"{failed} passages failed; run the stage again to retry them (nothing installed)")
        installed = X.install(todo, staging, a.new_kg)
        stage(f"installed {len(installed)} new files ({sum(installed.values())} records) in {a.new_kg}")
        store = C.KGStore(a.kg_dirs + [a.new_kg], C.load_questions("dev") + C.load_questions("test"))
    kg, missing = store.pool_kg(uniq)
    if missing:
        sys.exit(f"{len(missing)} pool passages still have no KG record: {missing[:5]}")
    n_trip = {c["id"]: len(kg[C.node_of(c)[0]][c["id"]]) for c in uniq}
    meta = dict(commit=commit, kg_dirs=[os.path.relpath(d, C.ROOT) for d in store.dirs], extracted=len(todo),
                new_files=len(installed), with_triplets=sum(v > 0 for v in n_trip.values()), n_passages=len(uniq))
    json.dump(dict(meta=meta, kg=kg), xopen(out))
    stage(f"pool KG: {meta}; wrote {out}")


# ------------------------------------------------------------------ answers
def stage_answers(a, qs, commit):
    import pipeline as K

    need_hashseed()
    if a.run not in RUNS:
        sys.exit(f"--run must be one of {RUNS}")
    path = f"{a.out}/{a.run}_h0.json"
    if os.path.exists(path) or os.path.exists(path + ".partial"):
        sys.exit(f"{path} (or .partial) exists; refusing")
    P = json.load(open(f"{a.out}/seeds.json"))
    G = json.load(open(f"{a.out}/open_kg.json"))
    by_id = {c["id"]: c for c in C.load_corpus()}
    cands, seeds = candidates(P, by_id)
    stage(f"START {a.run} ({NAME[a.run]}) on {len(qs)} {a.split} questions -> {path}")
    K.init_models(llm_api_base=a.llm_api_base)
    reranker = K.load_reranker(a.reranker)
    log = []
    t0 = time.time()
    pred = K.predict(qs, cands, seeds[a.run], G["kg"], reranker, path, tag=a.run, sink=log)
    pred["meta"] = dict(commit=commit, pythonhashseed=0, run=a.run, name=NAME[a.run], split=a.split, mode="KG2RAG entity+siblings",
                        rerank_bs=K.RERANK_BATCH_SIZE, overflow_fallback=True, overflow_fallback_triggers=log)
    K.write_json(pred, path)
    dl = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))
    same = sum(pred["seed_docs"][str(q["id"])] == dl([c for c, _ in seeds[a.run][str(q["id"])]]) for q in qs)
    info = dict(run=a.run, commit=commit, seconds=round(time.time() - t0), seeds_match=same, n=len(pred["answer"]),
                empty=sum(not v for v in pred["answer"].values()), overflow_fallbacks=[t["qid"] for t in log])
    json.dump(info, xopen(f"{a.out}/{a.run}_h0.info.json"))
    stage(f"DONE {a.run}: {info}")
    if same != len(qs):
        sys.exit(3)


# ------------------------------------------------------------------ end-to-end timing (one configuration's models at a time)
def stage_timing(a, qs, commit):
    import gc

    import torch

    import pipeline as K
    from embedders import encoder

    need_hashseed()
    out = f"{a.out}/timing.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    P = json.load(open(f"{a.out}/seeds.json"))
    G = json.load(open(f"{a.out}/open_kg.json"))
    corpus = C.load_corpus()
    ids = [c["id"] for c in corpus]
    by_id = {c["id"]: c for c in corpus}
    pos = {c: i for i, c in enumerate(ids)}
    cands, stored = candidates(P, by_id)
    mats = corpus_mats()
    bs = BM25sScorer([tokenize(c["text"]) for c in corpus])  # index built once, outside the timed path
    K.init_models(llm_api_base=a.llm_api_base)
    T, same_ans, same_seed, outside, gpu, log = {}, {}, {}, {}, {}, []
    for r in TIMED:
        e, lex = CONFIGS[r]
        torch.cuda.reset_peak_memory_stats()
        reranker = K.load_reranker(a.reranker)
        enc = encoder(e) if e else None
        qenc = None if e is None else (lambda t: enc.q([t])[0]) if e == "medcpt" else (lambda t: np.asarray(enc.m.get_query_embedding(t), dtype=np.float32))
        main = json.load(open(f"{a.out}/{r}_h0.json"))["answer"]
        times, eq, eqs, out_n = [], 0, 0, 0
        for i, q in enumerate(qs[:TIMING_Q[1]]):
            qid = str(q["id"])
            t0 = time.perf_counter()
            # live corpus retrieval: query encoding (GPU) + dense search and/or tokenise + bm25s (+ RRF), top-10
            d = mats[e] @ qenc(q["body"]) if e else None
            lx = bs.scores(tokenize(q["body"])) if lex else None
            sc = rrf(d, lx) if is_rrf(r) else (d if e else lx)
            top = ranked_top(sc, ids, qid, 10)
            if is_rrf(r):
                items = [[ids[j], float(sc[j])] for j in top]
            else:
                pidx = [pos[c] for c in P["pools"][qid]]
                mm = dict(zip(pidx, min_max_normalize([float(sc[j]) for j in pidx])))
                items = [[ids[j], float(mm[j])] if j in mm else None for j in top]
            if any(x is None or x[0] not in P["pools"][qid] for x in items):  # live seed outside the pool: stored seeds (counted)
                out_n += i >= TIMING_Q[0]
                live = stored[r][qid]
            else:
                live = [[C.node_id(by_id[c]), s] for c, s in items]
            ans, _, _ = K.answer_question(q["body"], qid, cands[qid], live, G["kg"], reranker, tag=f"timing:{r}", sink=log)
            dt = time.perf_counter() - t0
            if i >= TIMING_Q[0]:
                times.append(dt)
                eq += ans == main[qid]
                eqs += [c for c, _ in live] == [c for c, _ in stored[r][qid]]
        T[r] = dict(mean_s=float(np.mean(times)), median_s=float(np.median(times)), n=len(times))
        same_ans[r], same_seed[r], outside[r] = eq, eqs, out_n
        gpu[r] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        del reranker, enc, qenc
        gc.collect()
        torch.cuda.empty_cache()
        stage(f"timing {r}: {T[r]}; live seeds = stored {eqs}/{len(times)}; answers = main run {eq}/{len(times)}; peak GPU {gpu[r]} GiB")
    json.dump(dict(meta=dict(commit=commit, pythonhashseed=0, questions=f"{a.split}[{TIMING_Q[0]}:{TIMING_Q[1]}] ({a.split}[0:{TIMING_Q[0]}] warm-up)",
                             note="one configuration's models (query encoder + bge-reranker-large, RERANK_BS 8) loaded at a time; per question, "
                                  "one at a time: live corpus retrieval (query encoding on the GPU, dense search over the cached corpus "
                                  "embeddings, tokenise + bm25s (+ RRF) on the CPU, top-10), shared pool, KG expansion, graph filter + "
                                  "reranker, overflow fallback, one reader call to vLLM"),
                   timing=T, live_seeds_equal_stored=same_seed, live_seed_outside_pool=outside, answers_equal_main_run=same_ans,
                   peak_torch_gpu_gib=gpu, overflow_fallback_triggers=log), xopen(out))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ CPU query latency + bm25s index build (no GPU)
def stage_latency(a, qs, commit):
    import torch

    from embedders import encoder

    out = f"{a.out}/latency.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    corpus = C.load_corpus()
    ids = [c["id"] for c in corpus]
    texts = [q["body"] for q in qs[TIMING_Q[0]:TIMING_Q[1]]]
    build = []
    for _ in range(3):  # bm25s index build on the CPU: corpus tokenisation + indexing, 3 repetitions
        t0 = time.perf_counter()
        toks = [tokenize(c["text"]) for c in corpus]
        t1 = time.perf_counter()
        bs = BM25sScorer(toks)
        build.append(dict(tokenise_s=t1 - t0, index_s=time.perf_counter() - t1))
    mats = corpus_mats()
    tl, lex = {"tokenise": [], "bm25s": [], "bm25_top": []}, []
    for qq in texts:
        t0 = time.perf_counter(); qt = tokenize(qq); tl["tokenise"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); s2 = bs.scores(qt); tl["bm25s"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); ranked_top(s2, ids, "x", 10); tl["bm25_top"].append(time.perf_counter() - t0)
        lex.append(s2)
    res = {}
    for e in ("mxbai", "medcpt", "minilm"):  # one model at a time, batch size 1
        enc = encoder(e, "cpu")
        qenc = (lambda t: enc.q([t])[0]) if e == "medcpt" else (lambda t: np.asarray(enc.m.get_query_embedding(t), dtype=np.float32))
        qenc(texts[0])
        t = {"enc": [], "dense": [], "fuse": []}
        for k, qq in enumerate(texts):
            t0 = time.perf_counter(); v = qenc(qq); t["enc"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); d = mats[e] @ v; ranked_top(d, ids, "x", 10); t["dense"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); ranked_top(rrf(d, lex[k]), ids, "x", 10); t["fuse"].append(time.perf_counter() - t0)
        res[e] = {k: 1000 * float(np.mean(v)) for k, v in t.items()}
        stage(f"latency {e}: {res[e]}")
        del enc
    res["lexical"] = {k: 1000 * float(np.mean(v)) for k, v in tl.items()}
    lexical = res["lexical"]["tokenise"] + res["lexical"]["bm25s"]
    arms = {r: (lexical + res["lexical"]["bm25_top"] if e is None else res[e]["enc"] + res[e]["dense"] + (lexical + res[e]["fuse"] if lx else 0.0))
            for r, (e, lx) in CONFIGS.items()}
    bmean = {k: float(np.mean([b[k] for b in build])) for k in ("tokenise_s", "index_s")}
    json.dump(dict(meta=dict(commit=commit, n_queries=len(texts), torch_threads=torch.get_num_threads(), questions=f"{a.split}[{TIMING_Q[0]}:{TIMING_Q[1]}]",
                             note="batch size 1, CPU: BM25 only = tokenise + bm25s + top-10; dense = query encoding + dense search over the open "
                                  "corpus + top-10; hybrid = dense + tokenise + bm25s + RRF (on the bm25s scores) + top-10"),
                   parts_ms=res, arms_ms=arms, bm25s_index_mb=bs.index_mb(),
                   bm25s_build=dict(reps=build, mean=bmean, total_s=bmean["tokenise_s"] + bmean["index_s"])), xopen(out))
    stage(f"latency (ms/query, CPU): {arms}; bm25s index {bs.index_mb():.1f} MB, build {bmean}; wrote {out}")


# ------------------------------------------------------------------ cost: params, index size, corpus encoding time (GPU free)
def stage_cost(a, qs, commit):
    import torch

    from embedders import encoder

    out = f"{a.out}/cost.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    texts = [c["text"] for c in C.load_corpus()]
    samp = [texts[i] for i in np.random.RandomState(0).choice(len(texts), 1000, replace=False)]
    sync = lambda d: torch.cuda.synchronize() if d == "cuda" else None
    E = {}
    for e in ("mxbai", "medcpt", "minilm"):
        P = np.load(C.EMB_FILES[e], mmap_mode="r")
        row = dict(dim=int(P.shape[1]), index_mb=P.shape[0] * P.shape[1] * 4 / 2 ** 20)
        for device, n in (("cuda", 1000), ("cpu", 200)):  # corpus encoding time extrapolated from a sample
            enc = encoder(e, device, articles=True)
            row["params_m"] = enc.params() / 1e6  # MedCPT: query + article encoders
            enc.p(samp[:20]); sync(device)  # warm-up
            t0 = time.time(); enc.p(samp[:n]); sync(device)
            row[f"enc_{device}_per_passage_ms"] = 1000 * (time.time() - t0) / n
            row[f"enc_{device}_corpus_min_extrap"] = row[f"enc_{device}_per_passage_ms"] * len(texts) / 60000
            del enc
            torch.cuda.empty_cache()
        E[e] = row
        stage(f"cost {e}: {row}")
    json.dump(dict(meta=dict(commit=commit, n_passages=len(texts), torch_threads=torch.get_num_threads(), gpu=torch.cuda.get_device_name(0)),
                   embedders=E), xopen(out))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ score (CPU)
def stage_score(a, qs, commit):
    from scoring import score_runs, stats_lines, table_lines

    out = f"{a.out}/results.md"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    ids = [c["id"] for c in C.load_corpus()]
    sc = score_runs(a.out, qs, C.load_labels(a.split), ids)
    LAT, TIM = json.load(open(f"{a.out}/latency.json")), json.load(open(f"{a.out}/timing.json"))
    COST = json.load(open(f"{a.out}/cost.json" if os.path.exists(f"{a.out}/cost.json") else C.COST))
    S, Ph = stats_lines(sc)
    trig = {r: json.load(open(f"{a.out}/{r}_h0.json"))["meta"]["overflow_fallback_triggers"] for r in RUNS}
    L = [f"# Open-retrieval test ({a.split}, {len(qs)} questions) — scored at commit {commit}", "",
         f"Overflow fallback triggers: " + ("; ".join(f"{t['qid']} / {NAME[r]}" for r in RUNS for t in trig[r]) or "none"), "",
         *table_lines(sc, LAT, TIM, COST, TIMING_Q[0]), "", "## Statistics (strict SAcc)", "", *S, "", *Ph, ""]
    with xopen(out) as f:
        f.write("\n".join(L))
    json.dump(dict(meta=dict(commit=commit), quality=sc["qual"], n=len(sc["qids"]), n_rouge_common=len(sc["common"]), n_ab=len(sc["lab"]),
                   perq=sc["R"]), xopen(f"{a.out}/scores.json"))
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("seeds", "kg", "answers", "timing", "latency", "cost", "score"))
    p.add_argument("--run", help="configuration for --stage answers: " + ", ".join(RUNS))
    p.add_argument("--split", default="test", choices=("dev", "test"))
    p.add_argument("--limit", type=int, default=None, help="first N questions only (smoke tests)")
    p.add_argument("--name", default="test_open_rerun", help="output folder name under output/bioasq/")
    p.add_argument("--out", default=None, help="output folder (overrides --name)")
    p.add_argument("--kg_dirs", nargs="*", default=C.KG_SOURCES,
                   help="KG-64 sources read in order: merged files (default data/bioasq/kgs/kg64.json) and/or folders")
    p.add_argument("--new_kg", default=None, help="new KG folder for extracted records (default data/bioasq/kgs/<name>)")
    p.add_argument("--reranker", default=C.RERANKER)
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    a = p.parse_args()
    a.out = a.out or f"{C.OUT}/{a.name}"
    a.new_kg = a.new_kg or f"{C.KGD}/{os.path.basename(a.out.rstrip('/'))}"
    os.makedirs(a.out, exist_ok=True)
    commit = git_commit()
    qs = C.load_questions(a.split)[:a.limit]
    stage(f"run_test stage={a.stage} run={a.run} split={a.split} n={len(qs)} commit={commit} out={a.out}")
    {"seeds": stage_seeds, "kg": stage_kg, "answers": stage_answers, "timing": stage_timing, "latency": stage_latency,
     "cost": stage_cost, "score": stage_score}[a.stage](a, qs, commit)


if __name__ == "__main__":
    main()
