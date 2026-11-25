"""Final Setting B TEST run (thesis tables): 7 KG2RAG runs over the 1,400 test questions, PYTHONHASHSEED 0, context-window
fix, frozen reader; plus a CPU query-latency measurement and an end-to-end timing study. From code/ (vllm_test env):
    python tools/test_final.py --stage seeds     # GPU encoders, no vLLM: KG coverage, seeds x2 (determinism), split bound
    CUDA_VISIBLE_DEVICES="" python tools/test_final.py --stage latency   # CPU retrieval latency (open corpus), no vLLM
    PYTHONHASHSEED=0 python tools/test_final.py --stage answers --run NAME   # vLLM + bge-reranker-large
    PYTHONHASHSEED=0 python tools/test_final.py --stage timing   # vLLM: real pipeline end to end, 5 warm-up + 100 questions
    python tools/test_final.py --stage score     # CPU: Table 1, Table 2, internal statistics
Runs NAME: mxbai_dense, mxbai_bm25, medcpt_dense, medcpt_bm25, minilm_dense, minilm_bm25 (rank_bm25), minilm_bm25s.
Pools: the pipeline's bioasq_candidates with data/bioasq/distractors_hard15.json; KG-64 = data/bioasq/kgs/extract_subkgs_hard
(read only; every pool passage must have a record, else the seeds stage stops). Seeds: the pipeline's own retrievers with
Settings.embed_model = E (HybridAlphaRetriever alpha 1 = dense; RRFRetriever = +BM25, lexical rank_bm25 or bm25s); MedCPT
(no llama_index loader) = inner products of its query/article encoders, min-max over the pool (dense) / RRF k = 60 over
scores_to_ranks with the pipeline's BM25Okapi pool scores (+BM25), _top_k order. Every list is derived twice (fresh index /
fresh encoding) and must be identical; mxbai dense / +BM25 must equal the seed docs of the frozen test runs in
output/bioasq/test/ (read only). Answers: the unchanged kg_rag_distractor.predict / process_sample with build_retriever ->
the fixed seeds, with --overflow_fallback in all 7 runs and the timing study (a final context that does not fit one reader
prompt drops its lowest-reranked chunk(s) until it fits; every trigger is logged and stored in meta). Outputs in output/bioasq/test_final/ (never overwritten); the commit hash is in every output file.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402

# Repository root holding data/, model/ and output/ (override with KG2RAG_ROOT, e.g. when the code runs from a git worktree)
M = os.environ.get("KG2RAG_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
RD = f"{M}/output/bioasq/test_final"
REP = f"{RD}/test_final.md"
TEST = f"{M}/data/bioasq/test_1400.json"
DIST = f"{M}/data/bioasq/distractors_hard15.json"
HARD_KG = f"{M}/data/bioasq/kgs/extract_subkgs_hard"
FROZEN = f"{M}/output/bioasq/test"
OPEN = f"{M}/output/bioasq/open"
EMBA = f"{M}/output/bioasq/embedders"
RUNS = {"mxbai_dense": ("mxbai", "dense", None), "mxbai_bm25": ("mxbai", "rrf", "rank_bm25"),
        "medcpt_dense": ("medcpt", "dense", None), "medcpt_bm25": ("medcpt", "rrf", "rank_bm25"),
        "minilm_dense": ("minilm", "dense", None), "minilm_bm25": ("minilm", "rrf", "rank_bm25"),
        "minilm_bm25s": ("minilm", "rrf", "bm25s")}
NAME = {"mxbai_dense": "mxbai dense only", "mxbai_bm25": "mxbai+BM25 RRF", "medcpt_dense": "MedCPT dense only",
        "medcpt_bm25": "MedCPT+BM25 RRF", "minilm_dense": "MiniLM dense only", "minilm_bm25": "MiniLM+BM25 (rank_bm25) RRF",
        "minilm_bm25s": "MiniLM+BM25 (bm25s) RRF"}
DECL = '"Developed on dev after the main Setting B test. Primary comparison: MiniLM+BM25 (rank_bm25) RRF vs MiniLM dense only'
TIMING_Q = (5, 105)  # test[0:5] warm-up, test[5:105] timed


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


# ------------------------------------------------------------------ seeds
def settingB_seed_pass(e, names, qs, pools, uniq, row, bm, device="cuda"):
    """One seed pass of embedder e over the Setting B pools: {run: {qid: [[chunk id, seed score], ...]}} for `names`.
    pools[qid] = dict(raw=build_chunks nodes, dd=dedup_chunks(raw)); uniq / row = the unique pool texts and their index
    (MedCPT encodes them once); bm caches the pool BM25Okapi scores per question across calls."""
    from llama_index.core import Settings, VectorStoreIndex
    from rank_bm25 import BM25Okapi
    from embedders import EMB, HFEnc, MedCPT
    from retrievers import HybridAlphaRetriever, RRFRetriever, min_max_normalize, scores_to_ranks, tie_break_key, tokenize

    enc = MedCPT(device) if e == "medcpt" else HFEnc(EMB[e], None if e == "mxbai" else 64, device)
    Qe = enc.q([q["body"] for q in qs])
    got = {r: {} for r in names}
    if e == "medcpt":
        Be = enc.p(uniq)
        for j, q in enumerate(qs):
            qid, dd = str(q["id"]), pools[str(q["id"])]["dd"]
            raw = [float(x) for x in Be[[row[n.text] for n in dd]] @ Qe[j]]
            if qid not in bm:
                bm[qid] = list(BM25Okapi([tokenize(n.text) for n in dd]).get_scores(tokenize(q["body"])))
            order = lambda sc: sorted(range(len(dd)), key=lambda i: (-sc[i], tie_break_key(q["id"], dd[i].id_)))[:10]
            dn = min_max_normalize(raw)
            got["medcpt_dense"][qid] = [[dd[i].id_, float(dn[i])] for i in order(dn)]
            rr = [1.0 / (60 + x) + 1.0 / (60 + y) for x, y in zip(scores_to_ranks(raw), scores_to_ranks(bm[qid]))]
            got["medcpt_bm25"][qid] = [[dd[i].id_, float(rr[i])] for i in order(rr)]
    else:
        Settings.embed_model = enc.m
        for q in qs:
            qid, p = str(q["id"]), pools[str(q["id"])]
            idx = VectorStoreIndex(p["raw"], show_progress=False)
            for r in names:
                _, kind, lex = RUNS[r]
                ret = (HybridAlphaRetriever(idx, p["raw"], 10, alpha=1.0, qid=q["id"]) if kind == "dense"
                       else RRFRetriever(idx, p["raw"], 10, k=60, qid=q["id"], lexical=lex))
                got[r][qid] = [[n.node.id_, float(n.score)] for n in ret.retrieve(q["body"])]
    del enc
    return got


def stage_seeds(a, test, commit):
    from llama_index.core import PromptTemplate, Settings
    from types import SimpleNamespace
    import kg_rag_distractor as K
    from retrievers import dedup_chunks

    out = f"{RD}/seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    if DECL not in open(REP).read():
        sys.exit("the declaration must be at the top of the report")
    qids = [str(q["id"]) for q in test]
    lookup_hf, all_ids = K.load_ragmini_corpus()
    dist = json.load(open(DIST))
    kg = K.read_kg(HARD_KG)
    pools, missing, n_chunks, n_trip = {}, [], 0, 0
    for q in test:
        cands = K.bioasq_candidates(q, lookup_hf, dist)
        for dk, ck, _ in cands:
            n_chunks += 1
            rec = kg.get(dk, {}).get(ck)
            if rec is None and not os.path.exists(f"{HARD_KG}/{dk}.json"):
                missing.append((str(q["id"]), dk, ck))
            elif rec is None:
                with open(f"{HARD_KG}/{dk}.json") as f:
                    if ck not in json.load(f):
                        missing.append((str(q["id"]), dk, ck))
            n_trip += bool(rec)
        _, dc, _, _ = K.build_chunks(cands, {})
        pools[str(q["id"])] = dict(raw=list(dc), dd=dedup_chunks(dc))
    cov = dict(pool_chunks=n_chunks, with_triplets=n_trip, missing=len(missing))
    stage(f"KG coverage: {cov}")
    if missing:
        sys.exit(f"stopping: {len(missing)} pool passages have no KG-64 record in extract_subkgs_hard (first {missing[:3]})")

    # worst-case reader prompt per question: the 10 longest pool passages must fit one prompt (no CompactAndRefine split)
    K.init_models(SimpleNamespace(llm_model="meta-llama/Llama-3.1-8B-Instruct", llm_api_base="http://127.0.0.1:9/v1", llm_timeout=200,
                                  max_tokens=256, embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cuda"))
    synth = K.get_response_synthesizer(response_mode=K.ResponseMode.COMPACT, text_qa_template=PromptTemplate(K.QA_PROMPT))
    tok = Settings.tokenizer
    worst, at_risk = [], []
    for q in test:
        texts = sorted((n.text for n in pools[str(q["id"])]["dd"]), key=lambda t: -len(tok(t)))[:10]
        texts = [t + "\n" for t in texts]
        try:
            synth._make_compact_text_chunks(q["body"], texts)
        except RuntimeError:
            at_risk.append(str(q["id"]))
        worst.append(len(tok(K.QA_PROMPT.format(context_str="".join(texts), query_str=q["body"]))))
    split_bound = dict(at_risk=at_risk, worst_case_prompt_tokens_max=int(max(worst)), worst_case_mean=float(np.mean(worst)),
                       context_budget_tokens=synth._prompt_helper._get_available_chunk_size(PromptTemplate(K.QA_PROMPT).partial_format(query_str="x")))
    stage(f"split bound (10 longest pool passages): {split_bound}; questions at risk are checked exactly after the seeds")

    uniq = sorted({n.text for p in pools.values() for n in p["dd"]})
    row = {t: i for i, t in enumerate(uniq)}
    seeds, det = {}, {}
    bm = {}
    for e in ("mxbai", "medcpt", "minilm"):
        names = [r for r, v in RUNS.items() if v[0] == e]
        passes = [settingB_seed_pass(e, names, test, pools, uniq, row, bm) for _ in (1, 2)]  # fresh index / encoding each pass
        for r in names:
            det[r] = sum(passes[0][r][q] == passes[1][r][q] for q in qids)
            seeds[r] = passes[0][r]
        stage(f"{e}: determinism (pass 1 = pass 2) {[(r, det[r]) for r in names]}")
    doc_list = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))
    frozen = {}
    for r, f in (("mxbai_dense", "test_kg_dense_hardB_entsib.json"), ("mxbai_bm25", "test_kg_rrf_hardB_entsib.json")):
        sd = json.load(open(f"{FROZEN}/{f}"))["seed_docs"]
        frozen[r] = sum(doc_list([c for c, _ in seeds[r][q]]) == sd[q] for q in qids)
    stage(f"mxbai seed docs = frozen test runs: {frozen}")
    if any(v != len(qids) for v in det.values()) or any(v != len(qids) for v in frozen.values()):
        sys.exit("seed lists are not deterministic / do not match the frozen test runs; stopping")
    # exact split check for the at-risk questions: each run's real KG chain (fixed seeds -> entity+siblings -> GraphFilter with
    # bge-reranker-large -> NaivePostprocessor), PYTHONHASHSEED 0, then the reader's own packing of the actual final context
    if at_risk:
        if os.environ.get("PYTHONHASHSEED") != "0":
            sys.exit("the exact split check needs PYTHONHASHSEED=0")
        from FlagEmbedding import FlagReranker
        from llama_index.core.schema import NodeWithScore, QueryBundle
        from util.kg_post_processor import GraphFilterPostProcessor, KGRetrievePostProcessor, NaivePostprocessor
        reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
        byq = {str(q["id"]): q for q in test}
        exact = {}
        for qid in at_risk:
            q = byq[qid]
            for r in RUNS:
                ents, dc, ci, subkg = K.build_chunks(K.bioasq_candidates(q, lookup_hf, dist), kg)
                by = {n.id_: n for n in dedup_chunks(dc)}
                nodes = [NodeWithScore(node=by[i], score=float(sc)) for i, sc in seeds[r][qid]]
                qb = QueryBundle(q["body"])
                for pp in (KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=subkg, chunks_index=ci, expansion="entity+siblings"),
                           GraphFilterPostProcessor(dataset="bioasq", use_tpt=False, topk=10, ents=ents, doc2kg=subkg, chunks_index=ci, reranker=reranker),
                           NaivePostprocessor(dataset="bioasq")):
                    nodes = pp.postprocess_nodes(nodes, query_bundle=qb)
                texts = [n.node.get_content(metadata_mode="llm") for n in nodes]
                ctx = len(tok("".join(texts)))
                budget = split_bound["context_budget_tokens"]
                try:
                    synth._make_compact_text_chunks(q["body"], texts)
                    split = False
                except RuntimeError:
                    split = True
                exact[f"{qid}|{r}"] = dict(split=split, n_chunks=len(texts), context_tokens=ctx, budget=budget, over=max(0, ctx - budget),
                                           prompt_tokens=len(tok(K.QA_PROMPT.format(context_str="".join(texts), query_str=q["body"]))))
                if split:  # --overflow_fallback (the same postprocessor as in the answer runs); fails loud if it cannot make it fit
                    sink = []
                    try:
                        K.OverflowFallbackPostprocessor(reranker=reranker, synth=synth, qid=qid, tag=r, sink=sink).postprocess_nodes(nodes, query_bundle=qb)
                        exact[f"{qid}|{r}"]["fallback"] = sink[0]
                    except RuntimeError as e:
                        exact[f"{qid}|{r}"]["fallback_error"] = str(e)
        split_bound["exact_at_risk"] = exact
        stage(f"exact split check (actual final contexts): {exact}")
        split_bound["expected_fallbacks"] = sorted(k for k, v in exact.items() if v["split"])
        stage(f"expected overflow fallbacks in the answer runs: {split_bound['expected_fallbacks']}")
        bad = {k: v for k, v in exact.items() if v["split"] and "fallback" not in v}
        if bad:
            L = ["", f"## STOPPED before any answer run: prompt overflow the fallback cannot fix ({time.strftime('%F %T')}, commit `{commit}`)", "",
                 f"The exact check (each run's actual final KG2RAG context, PYTHONHASHSEED 0) found {len(bad)} (question, run) pairs whose context "
                 f"does not fit one reader prompt (context budget {split_bound['context_budget_tokens']} Llama tokens = context window 8128 − "
                 "num_output 256 − the QA_PROMPT template); with the context-window fix such a prompt raises instead of being split, so the run "
                 "would fail. Nothing was run (no vLLM, no answers).", "",
                 "| Question | Run | final-context chunks | context tokens | over budget by | full prompt tokens |", "|---|---|---|---|---|---|"]
            for k, v in sorted(bad.items()):
                qq, rr = k.split("|")
                L.append(f"| {qq} | {NAME[rr]} | {v['n_chunks']} | {v['context_tokens']} | {v['over']} | {v['prompt_tokens']} |")
            L += ["", "Options (none applied; the pipeline is unchanged until decided):", "",
                  "1. Raise vLLM `--max-model-len` (frozen at 8192) for the test run, with `context_window` raised to match — changes a frozen setting for all runs.",
                  "2. Let these questions split as before the fix (CompactAndRefine with the default refine prompt) and report the count — reintroduces the refine-split behaviour for them only.",
                  "3. Truncate the reader context for these questions to the budget (drop the tail of the lowest-ranked chunk) — a new reader rule.",
                  "4. Exclude these questions from all runs and report n = 1,400 − k — changes the test set.", ""]
            with open(REP, "a") as f:
                f.write("\n".join(L) + "\n")
            sys.exit(f"an actual final context would overflow ({len(bad)} pairs); report written; stopping")
    abd = {str(q["id"]): E.answer_bearing_docs(q) for q in test}
    lab = [q for q in qids if abd[q]]
    seedm = {r: {q: dict(hit={str(k): E.hit_rate_at_k(doc_list([c for c, _ in seeds[r][q]][:k]), abd[q], k) for k in (1, 5, 10)},
                         rr=E.retrieval_mrr(doc_list([c for c, _ in seeds[r][q]]), abd[q])) for q in lab} for r in RUNS}
    json.dump(dict(meta=dict(commit=commit, coverage=cov, split_bound=split_bound, determinism=det, frozen_match=frozen, n_answer_bearing=len(lab)),
                   seeds=seeds, seedm=seedm), xopen(out))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ latency (CPU, open corpus)
def stage_latency(a, test, commit):
    import pickle
    import torch
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from embedders import EMB
    from open_corpus import load_corpus, minrank, ranked_top
    from retrievers import BM25sScorer, tokenize

    out = f"{RD}/latency.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    ids = [c["id"] for c in corpus]
    qs = [q["body"] for q in test[TIMING_Q[0]:TIMING_Q[1]]]
    rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    bs = BM25sScorer([tokenize(c["text"]) for c in corpus])
    sz = bs.model.scores
    lexsize = dict(rank_bm25_pickle_mb=os.path.getsize(f"{OPEN}/bm25.pkl") / 2 ** 20,
                   bm25s_index_mb=sum(np.asarray(sz[k]).nbytes for k in ("data", "indices", "indptr")) / 2 ** 20)
    res = {}
    for e, P in (("mxbai", np.load(f"{OPEN}/corpus_emb.npy")), ("minilm", np.load(f"{EMBA}/cache/open_minilm.npy"))):
        enc = HuggingFaceEmbedding(model_name=EMB[e], device="cpu")
        enc.get_query_embedding(qs[0])
        t = {"enc": [], "dense": [], "bm25": [], "bm25s": [], "fuse": []}
        for qq in qs:
            t0 = time.perf_counter(); v = np.asarray(enc.get_query_embedding(qq), dtype=np.float32); t["enc"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); d = P @ v; ranked_top(d, ids, "x", 10); t["dense"].append(time.perf_counter() - t0)
            if e == "minilm":
                qt = tokenize(qq)
                t0 = time.perf_counter(); s1 = rb.get_scores(qt); t["bm25"].append(time.perf_counter() - t0)
                kq = [w for w in qt if w in bs.model.vocab_dict]  # = BM25sScorer.get_scores, without the list conversion
                t0 = time.perf_counter(); s2 = bs.model.get_scores(kq); t["bm25s"].append(time.perf_counter() - t0)
                t0 = time.perf_counter(); ranked_top(1.0 / (60 + minrank(d)) + 1.0 / (60 + minrank(s1)), ids, "x", 10); t["fuse"].append(time.perf_counter() - t0)
        res[e] = {k: 1000 * float(np.mean(v)) for k, v in t.items() if v}
        stage(f"latency {e}: {res[e]}")
    arms = {"mxbai_dense": res["mxbai"]["enc"] + res["mxbai"]["dense"], "minilm_dense": res["minilm"]["enc"] + res["minilm"]["dense"],
            "minilm_bm25": res["minilm"]["enc"] + res["minilm"]["dense"] + res["minilm"]["bm25"] + res["minilm"]["fuse"],
            "minilm_bm25s": res["minilm"]["enc"] + res["minilm"]["dense"] + res["minilm"]["bm25s"] + res["minilm"]["fuse"]}
    json.dump(dict(meta=dict(commit=commit, n_queries=len(qs), torch_threads=torch.get_num_threads(), questions=f"test[{TIMING_Q[0]}:{TIMING_Q[1]}]"),
                   parts_ms=res, arms_ms=arms, lexical_index=lexsize), xopen(out))
    stage(f"latency arms (ms/query, CPU): {arms}; lexical index {lexsize}; wrote {out}")


# ------------------------------------------------------------------ answers
def fixed_retriever(seeds):
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore
    from retrievers import dedup_chunks

    class FixedSeeds(BaseRetriever):
        def __init__(self, doc_chunks, items):
            by = {n.id_: n for n in dedup_chunks(doc_chunks)}
            self.items = [(by[i], s) for i, s in items]
            super().__init__()

        def _retrieve(self, query_bundle):
            return [NodeWithScore(node=n, score=float(s)) for n, s in self.items]

    return lambda name_, index, doc_chunks, top_k, *, qid, **kw: FixedSeeds(doc_chunks, seeds[str(qid)])


def base_args(a, path, retriever="dense", lexical="rank_bm25"):
    from types import SimpleNamespace
    return SimpleNamespace(llm_model=a.llm_model, llm_api_base=a.llm_api_base, llm_timeout=200, max_tokens=256,
                           embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cuda", retriever=retriever, lexical=lexical, top_k=10,
                           rrf_k=60, use_tpt=False, no_kg=False, expansion="entity+siblings",
                           checkpoint_every=20, result_path=path, rerank_batch_size=8,
                           overflow_fallback=True, run_tag="", overflow_log=[])  # --overflow_fallback in all 7 runs and the timing study


def stage_answers(a, test, commit):
    from FlagEmbedding import FlagReranker
    import kg_rag_distractor as K

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    if a.run not in RUNS:
        sys.exit(f"unknown run {a.run}")
    path = f"{RD}/{a.run}_h0.json"
    if os.path.exists(path):
        stage(f"SKIP {a.run} (exists)")
        return
    if os.path.exists(path + ".partial"):
        sys.exit(f"{path}.partial exists; inspect it, then move it away")
    S = json.load(open(f"{RD}/seeds.json"))
    seeds = S["seeds"][a.run]
    args = base_args(a, path)
    args.run_tag = a.run
    stage(f"START {a.run} ({NAME[a.run]}) on {len(test)} test questions, RERANK_BS=8 -> {path}")
    K.init_models(args)
    kg = K.read_kg(HARD_KG)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = json.load(open(DIST))
    K.build_retriever = fixed_retriever(seeds)
    t0 = time.time()
    pred = K.predict(args, test, kg, reranker, lookup_hf, all_ids)
    pred["meta"] = dict(commit=commit, pythonhashseed=0, run=a.run, name=NAME[a.run], rerank_bs=8, split="test_1400", setting="B",
                        mode="KG2RAG entity+siblings", context_window_fix="e063e00", overflow_fallback=True,
                        overflow_fallback_triggers=args.overflow_log)
    K.write_json(pred, path)
    doc_list = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))
    same = sum(pred["seed_docs"][str(q["id"])] == doc_list([c for c, _ in seeds[str(q["id"])]]) for q in test)
    info = dict(run=a.run, commit=commit, seconds=round(time.time() - t0), seeds_match=same, n=len(test), empty=sum(not v for v in pred["answer"].values()),
                overflow_fallbacks=[t["qid"] for t in args.overflow_log])
    json.dump(info, xopen(f"{RD}/{a.run}_h0.info.json"))
    stage(f"DONE {a.run}: {info}")
    if same != len(test):
        sys.exit(3)


# ------------------------------------------------------------------ timing study (real pipeline path)
def stage_timing(a, test, commit):
    from FlagEmbedding import FlagReranker
    import kg_rag_distractor as K
    from embedders import EMB, HFEnc
    from llama_index.core import Settings

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    out = f"{RD}/timing.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    import gc
    import torch
    args = base_args(a, f"{RD}/timing_unused.json")
    args.device = "cpu"  # init_models: LLM client + Llama tokenizer; its default embed model is loaded on the CPU and dropped below
    K.init_models(args)
    Settings._embed_model = None
    gc.collect()
    kg = K.read_kg(HARD_KG)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = json.load(open(DIST))
    T, same, gpu = {}, {}, {}
    for r, e in (("mxbai_dense", "mxbai"), ("minilm_dense", "minilm"), ("minilm_bm25", "minilm"), ("minilm_bm25s", "minilm")):
        _, kind, lex = RUNS[r]
        # this configuration's models only (embedder + bge-reranker-large, RERANK_BS 8); freed before the next one
        torch.cuda.reset_peak_memory_stats()
        reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
        Settings.embed_model = HFEnc(EMB[e], None if e == "mxbai" else 64).m
        args.retriever, args.lexical = kind, lex or "rank_bm25"
        args.run_tag = f"timing:{r}"
        main = json.load(open(f"{RD}/{r}_h0.json"))["answer"]
        times, eq = [], 0
        for i, q in enumerate(test[:TIMING_Q[1]]):
            t0 = time.perf_counter()
            sid, ans, sup, sd = K.process_sample(args, q, kg, reranker, lookup_hf, all_ids)
            dt = time.perf_counter() - t0
            if i >= TIMING_Q[0]:
                times.append(dt)
                eq += ans == main[str(q["id"])]
        T[r] = dict(mean_s=float(np.mean(times)), median_s=float(np.median(times)), n=len(times))
        same[r] = eq
        gpu[r] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        del reranker
        Settings._embed_model = None
        gc.collect()
        torch.cuda.empty_cache()
        stage(f"timing {r}: peak torch GPU memory {gpu[r]} GiB; models freed (torch reserved now {torch.cuda.memory_reserved() / 2 ** 30:.2f} GiB)")
        stage(f"timing {r}: {T[r]}; answers = main run {eq}/{len(times)}")
    json.dump(dict(meta=dict(commit=commit, pythonhashseed=0, questions=f"test[{TIMING_Q[0]}:{TIMING_Q[1]}] (test[0:{TIMING_Q[0]}] warm-up)",
                             note="one configuration's models (embedder + bge-reranker-large, RERANK_BS 8) loaded at a time and freed before the next; real pipeline path: pool build, VectorStoreIndex embedding of the pool with E (GPU), seed retrieval, KG expansion, "
                                  "GraphFilter + reranker, one reader call to vLLM; one question at a time"),
                   timing=T, answers_equal_main_run=same, peak_torch_gpu_gib=gpu, overflow_fallback_triggers=args.overflow_log), xopen(out))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ score
TIMING_PENDING = "pending (timing study)"


def timing_check_line(TIM):
    if TIM is None:
        return f"- Timing study answers = main-run answers (real pipeline path vs fixed seeds): {TIMING_PENDING}."
    return ("- Timing study answers = main-run answers (real pipeline path vs fixed seeds): "
            + ", ".join(f"{r} {v}/100" for r, v in TIM["answers_equal_main_run"].items()) + ".")


def table2_row(r, qual, LAT, COST, TIM):
    C = {"mxbai_dense": "mxbai", "minilm_dense": "minilm", "minilm_bm25": "minilm", "minilm_bm25s": "minilm"}
    lx = LAT["lexical_index"]
    extra_idx = {"mxbai_dense": "", "minilm_dense": "", "minilm_bm25": f" + {lx['rank_bm25_pickle_mb']:.0f} MB BM25 (rank_bm25 pickle)",
                 "minilm_bm25s": f" + {lx['bm25s_index_mb']:.0f} MB BM25 (bm25s sparse index)"}
    c, q = COST[C[r]], qual[r]
    e2e = f"{TIM['timing'][r]['mean_s']:.2f} s" if TIM else TIMING_PENDING
    return (f"| {NAME[r]} | {c['params_m']:.1f} M | {c['index_mb']:.0f} MB{extra_idx[r]} | {c['enc_cuda_corpus_min_extrap']:.1f} min / "
            f"{c['enc_cpu_corpus_min_extrap']:.0f} min | {LAT['arms_ms'][r]:.1f} ms | {e2e} | {q['s']:.3f} | {q['l']:.3f} | {q['r']:.3f} | "
            f"{q['h5']:.3f} | {q['h10']:.3f} | {q['mrr']:.3f} |")


def stage_timing_fill(a, test, commit):
    """After the timing study: put its end-to-end times (and answer check) into the pending cells of Table 2 in test_final.md."""
    TIM = json.load(open(f"{RD}/timing.json"))
    SC = json.load(open(f"{RD}/scores.json"))
    LAT = json.load(open(f"{RD}/latency.json"))
    COST = json.load(open(f"{EMBA}/answers/cost.json"))["embedders"]
    if TIM["meta"]["pythonhashseed"] != 0:
        sys.exit("timing.json: hash seed mismatch")
    txt = open(REP).read()
    if TIMING_PENDING not in txt:
        sys.exit("no pending timing cells in the report; refusing")
    for r in ("mxbai_dense", "minilm_dense", "minilm_bm25", "minilm_bm25s"):
        old, new = table2_row(r, SC["quality"], LAT, COST, None), table2_row(r, SC["quality"], LAT, COST, TIM)
        if txt.count(old) != 1:
            sys.exit(f"Table 2 row for {r} not found exactly once; refusing")
        txt = txt.replace(old, new)
    old, new = timing_check_line(None), timing_check_line(TIM)
    if txt.count(old) != 1:
        sys.exit("timing check line not found exactly once; refusing")
    txt = txt.replace(old, new)
    txt += (f"\nNote ({time.strftime('%F')}): Table 2's end-to-end column and the timing-study check were filled from `timing.json` "
            f"(timing study rerun alone after a CUDA OOM in the first attempt, commit `{TIM['meta']['commit']}`: one configuration's models "
            f"loaded at a time and freed before the next, vLLM 0.72, RERANK_BS 8, one request at a time; peak torch GPU memory per configuration "
            f"{TIM.get('peak_torch_gpu_gib')} GiB). Everything else in the results is unchanged (scoring commit `{SC['meta']['commit']}`).\n")
    open(REP, "w").write(txt)
    stage("Table 2 end-to-end column filled")


def stage_score(a, test, commit):
    from scipy.stats import binomtest, t as tdist
    gold = {str(q["id"]): q for q in test}
    qids = list(gold)
    if "## Results" in open(REP).read():
        sys.exit("results already present; refusing")
    S = json.load(open(f"{RD}/seeds.json"))
    LAT = json.load(open(f"{RD}/latency.json"))
    TIM = json.load(open(f"{RD}/timing.json")) if os.path.exists(f"{RD}/timing.json") else None  # else filled later by --stage timing_fill
    COST = json.load(open(f"{EMBA}/answers/cost.json"))["embedders"]
    R, info = {}, {}
    for r in RUNS:
        pred = json.load(open(f"{RD}/{r}_h0.json"))
        # answers come from the answer stage's commit (= the seeds stage's); scoring may run at a later commit of this branch
        if pred["meta"]["pythonhashseed"] != 0 or pred["meta"]["commit"] != S["meta"]["commit"]:
            sys.exit(f"{r}: hash seed / commit mismatch with seeds.json ({pred['meta']})")
        info[r] = json.load(open(f"{RD}/{r}_h0.info.json"))
        o = {}
        for q in qids:
            ents, just = E.parse_response(pred["answer"][q])
            s_, l_, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            o[q] = dict(s=s_, l=l_, r=E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None)
        R[r] = o
    fb = {r: [t["qid"] for t in json.load(open(f"{RD}/{r}_h0.json"))["meta"]["overflow_fallback_triggers"]] for r in RUNS}
    fb_trig = {r: json.load(open(f"{RD}/{r}_h0.json"))["meta"]["overflow_fallback_triggers"] for r in RUNS}
    splits = {r: open(f"{M}/output/logs/test_final.{r}_h0.bs8.log", errors="replace").read().count("prompt repack oversize") for r in RUNS}
    common = [q for q in qids if all(R[r][q]["r"] is not None for r in RUNS)]
    mean = lambda xs: sum(xs) / len(xs)
    sm = S["seedm"]
    qual = {r: dict(s=mean([R[r][q]["s"] for q in qids]), l=mean([R[r][q]["l"] for q in qids]), r=mean([R[r][q]["r"] for q in common]),
                    h5=mean([sm[r][q]["hit"]["5"] for q in sm[r]]), h10=mean([sm[r][q]["hit"]["10"] for q in sm[r]]),
                    mrr=mean([sm[r][q]["rr"] for q in sm[r]])) for r in RUNS}
    qc = lambda r: f"{qual[r]['s']:.3f} | {qual[r]['l']:.3f} | {qual[r]['r']:.3f} | {qual[r]['h5']:.3f} | {qual[r]['h10']:.3f} | {qual[r]['mrr']:.3f}"
    m = S["meta"]
    L = ["## Results", "",
         f"Code: branch `test/final`. Seeds, latency and the 7 answer runs at commit `{S['meta']['commit']}`; scoring (and the timing study rerun) at "
         f"commit `{commit}`. Every output file records its commit in `meta.commit` / `commit`. Log: `output/logs/test_final.log`.", "",
         "### Checks", "",
         f"- KG-64 coverage: {m['coverage']['pool_chunks']:,} pool passages over the 1,400 questions, all with a record in `extract_subkgs_hard` "
         f"({m['coverage']['with_triplets']:,} with triplets); no new extraction.",
         f"- Seed lists re-derive deterministically (two independent passes, ids and scores): " + ", ".join(f"{r} {v}/1400" for r, v in m["determinism"].items())
         + f"; mxbai dense / +BM25 seed docs = the frozen test runs in `output/bioasq/test/`: {m['frozen_match']['mxbai_dense']}/1400 / {m['frozen_match']['mxbai_bm25']}/1400.",
         f"- Prompt splits: none possible outside the at-risk questions (the 10 longest passages of every other pool fit one reader prompt); "
         f"at-risk questions checked exactly: {', '.join(m['split_bound']['at_risk'])}. Overflow fallback (`--overflow_fallback`, all 7 runs: drop the "
         f"lowest-reranked chunk(s) until the context fits) expected from the seeds-stage check: {m['split_bound'].get('expected_fallbacks', [])}; "
         f"triggered in the answer runs: " + "; ".join(f"{r} {fb[r] or 'none'}" for r in RUNS) + ". Details: "
         + "; ".join(f"{t['qid']} / {r}: dropped {len(t['dropped'])} chunk(s) ({', '.join(d['id'] for d in t['dropped'])}), context "
                     f"{t['before']['context_tokens']} → {t['after']['context_tokens']} tokens (budget {t['budget']})" for r in RUNS for t in fb_trig[r])
         + f". `prompt repack oversize` errors in the run logs: " + ", ".join(f"{r} {v}" for r, v in splits.items()) + ".",
         f"- Runs: seed docs = seeds 1400/1400 and empty answers per run: " + ", ".join(f"{r} {info[r]['seeds_match']}/{info[r]['empty']}" for r in RUNS) + ".",
         timing_check_line(TIM), "",
         "### Table 1 — Setting B test, KG2RAG mode", "",
         f"Strict SAcc and LAcc over all 1,400 questions; ROUGE-2 F1 over the {len(common)} questions where all 7 runs have a justification; "
         f"Hit@5 / Hit@10 / MRR@10 of the seeds over the {m['n_answer_bearing']} answer-bearing questions (document level). Retrieval metrics for "
         "MedCPT and MiniLM are affected by the mxbai+BM25 distractor mining.", "",
         f"| Run | Strict SAcc | LAcc | ROUGE-2 F1 (n = {len(common)}) | Hit@5 | Hit@10 | MRR@10 |", "|---|---|---|---|---|---|---|"]
    for r in ("mxbai_dense", "mxbai_bm25", "medcpt_dense", "medcpt_bm25", "minilm_dense", "minilm_bm25"):
        L.append(f"| {NAME[r]} | {qc(r)} |")
    L += ["", "### Table 2 — cost and quality", "",
          f"Parameters, dense index size (46,242-passage open corpus, float32 N × d × 4) and corpus encoding time are reused from the earlier "
          f"cost measurement (`output/bioasq/embedders/answers/cost.json`; GPU = RTX 4090; **CPU encoding time is extrapolated** from a 200-passage sample). "
          f"Query latency = mean per query, batch size 1, CPU retrieval over the open corpus (query encoding + dense search + BM25 + RRF + top-10), "
          f"{LAT['meta']['n_queries']} test questions, {LAT['meta']['torch_threads']} torch threads (`latency.json`). End-to-end time per question = timing "
          f"study on the real pipeline path (Setting B pool, embedding of the pool on the GPU, seed retrieval, KG expansion, GraphFilter + reranker, one "
          f"vLLM call), 100 test questions one at a time after 5 warm-up questions, mean (`timing.json`).", "",
          "| Run | Params | Index size | Corpus encoding GPU / CPU (extrap.) | Query latency (CPU) | End-to-end / question | Strict SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ("mxbai_dense", "minilm_dense", "minilm_bm25", "minilm_bm25s"):
        L.append(table2_row(r, qual, LAT, COST, TIM))
    L.append("")
    # internal statistics (not for the thesis table)
    def mcn(a_, b_, key="s"):
        ao = sum(R[b_][q][key] and not R[a_][q][key] for q in qids)
        do = sum(R[a_][q][key] and not R[b_][q][key] for q in qids)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)
    I = [f"# Internal statistics — final Setting B test (not for the thesis table)", "",
         f"Scoring commit `{commit}`; answers at commit `{S['meta']['commit']}`. Strict SAcc, 1,400 questions, McNemar exact (two-sided).", "",
         "| Comparison | Δ (points) | arm-only / reference-only | McNemar p |", "|---|---|---|---|"]
    for lab, x, y in (("Primary: MiniLM+BM25 (rank_bm25) vs MiniLM dense only", "minilm_dense", "minilm_bm25"),
                      ("Secondary: MiniLM+BM25 (rank_bm25) vs mxbai dense only", "mxbai_dense", "minilm_bm25"),
                      ("Secondary: MiniLM+bm25s vs MiniLM+rank_bm25", "minilm_bm25", "minilm_bm25s")):
        ao, do, p = mcn(x, y)
        I.append(f"| {lab} | {100 * (qual[y]['s'] - qual[x]['s']):+.1f} | {ao} / {do} | {p:.4f} |")
    d = np.array([R["minilm_bm25"][q]["s"] - R["mxbai_dense"][q]["s"] for q in qids], dtype=float)
    n = len(d); dm, se = d.mean(), d.std(ddof=1) / np.sqrt(n); marg = 0.03
    p_lo = 1 - tdist.cdf((dm + marg) / se, n - 1)
    p_hi = tdist.cdf((dm - marg) / se, n - 1)
    ci = (dm - tdist.ppf(0.95, n - 1) * se, dm + tdist.ppf(0.95, n - 1) * se)
    I += ["", "TOST equivalence, MiniLM+BM25 (rank_bm25) vs mxbai dense only, margin ±3 points strict SAcc (paired per-question differences, "
          "two one-sided paired t-tests, α = 0.05):", "",
          f"- mean difference {100 * dm:+.2f} points, SE {100 * se:.2f}; 90% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] points",
          f"- p (H0: Δ ≤ −3) = {p_lo:.4f}; p (H0: Δ ≥ +3) = {p_hi:.4f}; TOST p = {max(p_lo, p_hi):.4f} → "
          f"{'equivalent within ±3 points' if max(p_lo, p_hi) < 0.05 else 'equivalence NOT shown within ±3 points'}", ""]
    json.dump(dict(meta=dict(commit=commit, answers_commit=S["meta"]["commit"]), quality=qual, n_rouge_common=len(common), splits=splits,
                   perq={r: R[r] for r in RUNS}), xopen(f"{RD}/scores.json"))
    with xopen(f"{RD}/test_final_internal_stats.md") as f:
        f.write("\n".join(I) + "\n")
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L)); print("\n".join(I))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("seeds", "latency", "answers", "timing", "score", "timing_fill"), required=True)
    p.add_argument("--run")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    commit = git_commit()
    test = json.load(open(TEST))
    stage(f"test_final stage={a.stage} run={a.run} commit={commit}")
    {"seeds": stage_seeds, "latency": stage_latency, "answers": stage_answers, "timing": stage_timing, "score": stage_score, "timing_fill": stage_timing_fill}[a.stage](a, test, commit)


if __name__ == "__main__":
    main()
