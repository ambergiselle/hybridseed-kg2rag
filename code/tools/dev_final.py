"""Dev-set (dev_200.json) counterpart of the final test runs: the 7 configurations (mxbai / MedCPT / MiniLM dense,
each +BM25 rank_bm25 RRF, and MiniLM+BM25 bm25s RRF) in Setting B and in open retrieval, with exactly the seed rules
and answer arguments of tools/test_final.py (Setting B) and tools/test_open7.py (open retrieval). Never reads
test_1400.json except where the open corpus already holds the test snippet texts (built by build_open_corpus.py).
From code/:
    python tools/dev_final.py --stage seeds [--device cpu]            # no vLLM; Setting B and open seeds, derived twice
    PYTHONHASHSEED=0 python tools/dev_final.py --stage answers --setting B|open --run RUN   # vLLM + bge-reranker-large
    python tools/score_final.py --setting B|open --run_dir ../output/bioasq/dev_final/B|open --split dev

Seeds stage: every list is derived twice (fresh index / encoding) and must be identical; it is then compared with the
saved dev runs of the experiment history (output/bioasq/embedders/, dev_consistency/, thesis2/), ids and, where the saved
run has them, seed scores. Outputs in output/bioasq/dev_final/{B,open}/ (never overwritten).
Open answers need a KG-64 record for every pool passage: the answers stage stops and lists the passages without one
(extract them with preprocess/extract_kg_bioasq_kg64.py, as scripts/test_open7_driver.sh does for the test pools).
"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import test_final as TF  # noqa: E402  (settingB_seed_pass, base_args, fixed_retriever, git_commit, stage, xopen)
import test_open7 as T7  # noqa: E402  (corpus_lists, shared_pools_and_seeds, build_cands, FOLDERS)

M = TF.M
OUT = f"{M}/output/bioasq/dev_final"
DEV = f"{M}/data/bioasq/dev_200.json"
EA, TH, DC = f"{M}/output/bioasq/embedders", f"{M}/output/bioasq/thesis2", f"{M}/output/bioasq/dev_consistency"
RUNS = T7.RUNS
stage, xopen = TF.stage, TF.xopen
doc_list = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))
ids_of = lambda lst: [c for c, _ in lst]


def references(setting):
    """Saved dev seed lists per configuration: (name, {qid: list}, kind). kind: 'pairs' = [[id, score], ...] compared on ids and
    scores; 'pair_ids' = [[id, score], ...] compared on ids only; 'ids' = [id, ...]; 'docs' = seed doc keys."""
    j = lambda p: json.load(open(p))
    S0, SX, BS, ES = j(f"{EA}/answers/seeds.json"), j(f"{EA}/answers/seeds_extra.json"), j(f"{EA}/bm25s/seeds.json"), j(f"{EA}/embedders_seeds.json")
    if setting == "B":
        DCS = j(f"{DC}/seeds.json")["seeds"]
        return {"mxbai_dense": [("embedders/answers seedsB mxbai alone", S0["seedsB"]["mxbai"]["alone"], "pairs"),
                                ("thesis2 dev_kg_dense_hardB_entsib seed_docs", j(f"{TH}/dev_kg_dense_hardB_entsib.json")["seed_docs"], "docs")],
                "mxbai_bm25": [("embedders_seeds lists B mxbai_bm25", ES["lists"]["B"]["mxbai_bm25"], "ids"),
                               ("thesis2 dev_kg_rrf_hardB_entsib seed_docs", j(f"{TH}/dev_kg_rrf_hardB_entsib.json")["seed_docs"], "docs")],
                "medcpt_dense": [("embedders/answers seedsB medcpt alone", S0["seedsB"]["medcpt"]["alone"], "pairs")],
                "medcpt_bm25": [("embedders_seeds lists B medcpt_bm25", ES["lists"]["B"]["medcpt_bm25"], "ids")],
                "minilm_dense": [("embedders/answers seedsB minilm alone", S0["seedsB"]["minilm"]["alone"], "pairs"),
                                 ("dev_consistency minilm_dense", DCS["minilm_dense"], "pairs")],
                "minilm_bm25": [("embedders/answers seeds_extra seedsB minilm bm25", SX["seedsB"]["minilm"]["bm25"], "pairs"),
                                ("dev_consistency minilm_bm25", DCS["minilm_bm25"], "pairs")],
                "minilm_bm25s": [("embedders/bm25s seedsB", BS["seedsB"], "pairs")]}
    # open: dense seed scores were min-max normalised over each earlier run's own pool, so dense compares ids only
    return {"mxbai_dense": [("embedders/answers seedsO mxbai alone", S0["seedsO"]["mxbai"]["alone"], "pair_ids")],
            "mxbai_bm25": [("embedders_seeds lists open mxbai_bm25", ES["lists"]["open"]["mxbai_bm25"], "ids")],
            "medcpt_dense": [("embedders/answers seedsO medcpt alone", S0["seedsO"]["medcpt"]["alone"], "pair_ids")],
            "medcpt_bm25": [("embedders_seeds lists open medcpt_bm25", ES["lists"]["open"]["medcpt_bm25"], "ids")],
            "minilm_dense": [("embedders/answers seedsO minilm alone", S0["seedsO"]["minilm"]["alone"], "pair_ids")],
            "minilm_bm25": [("embedders/answers seeds_extra seedsO minilm bm25", SX["seedsO"]["minilm"]["bm25"], "pairs")],
            "minilm_bm25s": [("embedders/bm25s seedsO", BS["seedsO"], "pairs")]}


def compare(seeds, setting, qids):
    """Per configuration and reference: questions whose seed list equals the saved one (ids, and ids + scores for 'pairs')."""
    strip = lambda c: c
    out = {}
    for r, refs in references(setting).items():
        for name, ref, kind in refs:
            mine = {q: [[strip(c), s] for c, s in seeds[r][q]] for q in qids}
            ref_ids = lambda q: ids_of(ref[q]) if kind in ("pairs", "pair_ids") else ref[q]
            if kind == "docs":
                n_ids = sum(doc_list(ids_of(mine[q])) == ref[q] for q in qids)
                out[f"{r} | {name}"] = dict(seed_docs=n_ids, n=len(qids))
                continue
            rec = dict(ids=sum(ids_of(mine[q]) == [strip(c) for c in ref_ids(q)][:10] for q in qids), n=len(qids))
            if kind == "pairs":
                rec["ids_and_scores"] = sum(mine[q] == [[strip(c), s] for c, s in ref[q]] for q in qids)
            out[f"{r} | {name}"] = rec
    return out


def seeds_B(dev, device):
    import kg_rag_distractor as K
    from retrievers import dedup_chunks
    lookup_hf, _ = K.load_ragmini_corpus()
    dist = json.load(open(TF.DIST))
    pools = {}
    for q in dev:
        _, dc, _, _ = K.build_chunks(K.bioasq_candidates(q, lookup_hf, dist), {})
        pools[str(q["id"])] = dict(raw=list(dc), dd=dedup_chunks(dc))
    uniq = sorted({n.text for p in pools.values() for n in p["dd"]})
    row = {t: i for i, t in enumerate(uniq)}
    seeds, det, bm = {}, {}, {}
    for e in ("mxbai", "medcpt", "minilm"):
        names = [r for r, v in TF.RUNS.items() if v[0] == e]
        passes = [TF.settingB_seed_pass(e, names, dev, pools, uniq, row, bm, device) for _ in (1, 2)]
        for r in names:
            det[r] = sum(passes[0][r][q] == passes[1][r][q] for q in pools)
            seeds[r] = passes[0][r]
        stage(f"Setting B {e}: determinism (pass 1 = pass 2) {[(r, det[r]) for r in names]}")
    return seeds, det, None


def seeds_open(dev, device):
    corpus = T7.load_corpus()
    ids = [c["id"] for c in corpus]
    rb = pickle.load(open(f"{T7.OPEN}/bm25.pkl", "rb"))
    bs = T7.bm25s_scorer(corpus)
    passes = [T7.corpus_lists(dev, ("minilm", "mxbai", "medcpt"), ids, rb, bs, RUNS, device) for _ in (1, 2)]
    det = {r: sum(passes[0][q][r] == passes[1][q][r] and passes[0][q]["sc"][r] == passes[1][q]["sc"][r] for q in passes[0]) for r in RUNS}
    stage(f"open: determinism (pass 1 = pass 2, top-20 lists and scores) {det}")
    pools, seeds = T7.shared_pools_and_seeds(passes[0], dev, ids)  # corpus ids, as test_open7's seeds.json
    return seeds, det, pools


def stage_seeds(a, dev, commit):
    qids = [str(q["id"]) for q in dev]
    result = {}
    for setting in a.settings:
        out = f"{OUT}/{setting}/seeds.json"
        if os.path.exists(out):
            sys.exit(f"refusing to overwrite {out}")
        seeds, det, pools = (seeds_B if setting == "B" else seeds_open)(dev, a.device)
        chk = compare(seeds, setting, qids)
        for k, v in chk.items():
            stage(f"{setting} vs saved dev run: {k}: {v}")
        os.makedirs(f"{OUT}/{setting}", exist_ok=True)
        meta = dict(commit=commit, device=a.device, setting=setting, determinism=det, saved_run_check=chk)
        json.dump(dict(meta=meta, seeds=seeds, **({"pools": pools} if pools else {})), xopen(out))
        stage(f"wrote {out}")
        result[setting] = meta
    bad = [(s, k, v) for s, m in result.items() for k, v in m["saved_run_check"].items() if any(x != v["n"] for x in v.values())]
    bad += [(s, r, n) for s, m in result.items() for r, n in m["determinism"].items() if n != len(qids)]
    if bad:
        stage(f"MISMATCHES: {bad}")
        sys.exit(2)
    stage("all dev seed lists deterministic and equal to the saved dev runs")


def stage_answers(a, dev, commit):
    from FlagEmbedding import FlagReranker
    import kg_rag_distractor as K
    T7.reenable_logging()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    if a.run not in RUNS:
        sys.exit(f"unknown run {a.run}")
    RD = f"{OUT}/{a.setting}"
    path = f"{RD}/{a.run}_h0.json"
    if os.path.exists(path) or os.path.exists(path + ".partial"):
        sys.exit(f"{path} (or .partial) exists; refusing")
    P = json.load(open(f"{RD}/seeds.json"))
    seeds = P["seeds"][a.run]
    lookup_hf, all_ids = K.load_ragmini_corpus()
    if a.setting == "B":
        kg = K.read_kg(TF.HARD_KG)
        dist = json.load(open(TF.DIST))
    else:  # KG-64 records of the shared pool passages from the existing folders (read only)
        from open_corpus import KGFolder, lookup, raw_keys
        by_id = {c["id"]: c for c in T7.load_corpus()}
        test = json.load(open(T7.TEST))  # snippet texts only: raw keys of gold passages
        raw = raw_keys(dev + test)
        folders = [KGFolder(d) for d in T7.FOLDERS]
        kg, missing = {}, []
        for cid in sorted({c for p in P["pools"].values() for c in p}):
            dk, _ = T7.node_of(by_id[cid])
            hit = next((h for h in (lookup(by_id[cid], dk, f, raw) for f in folders) if h is not None), None)
            if hit is None:
                missing.append(cid)
            else:
                kg.setdefault(dk, {})[cid] = hit[1]
        if missing:
            json.dump(missing, xopen(f"{RD}/kg_missing.json"))
            sys.exit(f"{len(missing)} open pool passages have no KG-64 record (listed in {RD}/kg_missing.json); extract them first")
        cands, node_seeds = T7.build_cands(P, by_id)  # node ids "doc_key##corpus id", as test_open7's answers stage
        seeds = node_seeds[a.run]
        dist = None
        K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    args = TF.base_args(a, path)  # test_final / test_open7 flags: overflow_fallback=True, RERANK_BS 8, KG2RAG entity+siblings
    args.run_tag = a.run
    stage(f"START dev {a.setting} {a.run} ({T7.NAME[a.run]}) on {len(dev)} questions -> {path}")
    K.init_models(args)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    args.saved_distractors = dist
    K.build_retriever = TF.fixed_retriever(seeds)
    t0 = time.time()
    pred = K.predict(args, dev, kg, reranker, lookup_hf, all_ids)
    pred["meta"] = dict(commit=commit, pythonhashseed=0, run=a.run, name=T7.NAME[a.run], split="dev_200", setting=a.setting,
                        mode="KG2RAG entity+siblings", rerank_bs=8, overflow_fallback=True, overflow_fallback_triggers=args.overflow_log)
    K.write_json(pred, path)
    same = sum(pred["seed_docs"][str(q["id"])] == doc_list(ids_of(seeds[str(q["id"])])) for q in dev)
    info = dict(run=a.run, commit=commit, seconds=round(time.time() - t0), seeds_match=same, n=len(dev),
                empty=sum(not v for v in pred["answer"].values()), overflow_fallbacks=[t["qid"] for t in args.overflow_log])
    json.dump(info, xopen(f"{RD}/{a.run}_h0.info.json"))
    stage(f"DONE {a.run}: {info}")
    if same != len(dev):
        sys.exit(3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("seeds", "answers"), required=True)
    p.add_argument("--settings", nargs="+", choices=("B", "open"), default=["B", "open"], help="seeds stage")
    p.add_argument("--setting", choices=("B", "open"), help="answers stage")
    p.add_argument("--run")
    p.add_argument("--device", default="cuda", help="encoders in the seeds stage")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    commit = TF.git_commit()
    dev = json.load(open(DEV))
    stage(f"dev_final stage={a.stage} commit={commit}")
    {"seeds": stage_seeds, "answers": stage_answers}[a.stage](a, dev, commit)


if __name__ == "__main__":
    main()
