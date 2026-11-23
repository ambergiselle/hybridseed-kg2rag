"""FINAL test, open retrieval (pre-declared; see output/bioasq/test_open/test_open.md). Branch test/open from test/final
dc2cf95. KG2RAG mode, PYTHONHASHSEED 0 in every stage, context-window fix, --overflow_fallback on, frozen reader, vLLM 0.72.
From code/ (vllm_test env):
    python tools/test_open.py --stage seeds          # GPU encoders, no vLLM: labels, seeds x2, shared pools, KG status, split bound
    [driver, vLLM: --stage extract_gold, then preprocess/extract_kg_bioasq_kg64.py (ce5ca3b) for the rag-mini passages]
    python tools/test_open.py --stage coverage       # GPU reranker, no vLLM: KG dict, coverage, exact split check (+ fallback)
    python tools/test_open.py --stage answers --run R   # vLLM; R in minilm_dense, minilm_bm25, mxbai_dense
    python tools/test_open.py --stage score          # CPU: table, internal statistics
Corpus = output/bioasq/open/corpus.jsonl (46,242 passages; dev open retrieval). Labels = open_step0.build_labels (the rule
of labels_dev.json; re-checked on dev), containment answer-bearing. Seeds, corpus level, as the dev open runs
(embedders_answers / embedders_extra): dense = E's cached corpus embeddings @ the query embedding (HFEnc, the pipeline's
loader), top by open_step0.ranked_top (score, MD5 tie-break), score = min-max of E over the shared pool; MiniLM+BM25 =
RRF k 60 over minrank(MiniLM) and minrank(rank_bm25 BM25Okapi, output/bioasq/open/bm25.pkl), score = the RRF sum. Shared
pool per question = MiniLM top-20, then the new MiniLM+BM25 top-20, then the new mxbai top-20. Answers: the unchanged
kg_rag_distractor.predict with get_candidates -> the shared pool and build_retriever -> the fixed seeds; args =
test_final.base_args (overflow_fallback=True, RERANK_BS 8). KG-64 lookup: extract_subkgs_hard -> extract_subkgs ->
extract_subkgs_open -> extract_subkgs_open2 (all read only) -> extract_subkgs_open_test (NEW; created by this run).
Outputs in output/bioasq/test_open/ (never overwritten); the commit hash is in every output file.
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
RD = f"{M}/output/bioasq/test_open"
REP = f"{RD}/test_open.md"
OPEN = f"{M}/output/bioasq/open"
EA = f"{M}/output/bioasq/embedders"
TEST, DEV = f"{M}/data/bioasq/test_1400.json", f"{M}/data/bioasq/dev_200.json"
KGD = f"{M}/data/bioasq/kgs"
OLD_KG = [f"{KGD}/{d}" for d in ("extract_subkgs_hard", "extract_subkgs", "extract_subkgs_open", "extract_subkgs_open2")]
NEW_KG = f"{KGD}/extract_subkgs_open_test"
RUNS = ("minilm_dense", "minilm_bm25", "mxbai_dense")
NAME = {"minilm_dense": "MiniLM dense only", "minilm_bm25": "MiniLM+BM25 (rank_bm25) RRF", "mxbai_dense": "mxbai dense only"}
DECL = '"Final pre-declared test. Developed on dev after the main test. Primary: MiniLM+BM25'
DEPTH = 20
stage, xopen = TF.stage, TF.xopen


def reenable_logging():
    logging.disable(logging.NOTSET)  # open_step0 disables WARNING on import; keep the OVERFLOW-FALLBACK lines visible


def load_corpus():
    with open(f"{OPEN}/corpus.jsonl") as f:
        f.readline()
        return [json.loads(l) for l in f]


def report(lines):
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


# ------------------------------------------------------------------ seeds
def corpus_lists(qs, enc_names, ids, rb):
    """Per question: dense scores of each embedder (cached corpus embeddings) and BM25; returns top-20 lists + raw scores."""
    from embedders_dev import EMB, HFEnc
    from lexical_dev import minrank
    from open_step0 import ranked_top
    from retrievers import tokenize
    P = {"minilm": np.load(f"{EA}/cache/open_minilm.npy"), "mxbai": np.load(f"{OPEN}/corpus_emb.npy")}
    Q = {}
    for e in enc_names:
        enc = HFEnc(EMB[e], None if e == "mxbai" else 64)
        Q[e] = enc.q([q["body"] for q in qs])
        del enc
    out = {}
    for j, q in enumerate(qs):
        qid = str(q["id"])
        dm, dx = P["minilm"] @ Q["minilm"][j], P["mxbai"] @ Q["mxbai"][j]
        bm = np.asarray(rb.get_scores(tokenize(q["body"])), dtype=np.float64)
        fuse = 1.0 / (60 + minrank(dm)) + 1.0 / (60 + minrank(bm))
        o = dict(minilm_dense=ranked_top(dm, ids, qid, DEPTH), minilm_bm25=ranked_top(fuse, ids, qid, DEPTH), mxbai_dense=ranked_top(dx, ids, qid, DEPTH))
        keep = sorted({i for r in RUNS for i in o[r]})  # scores kept for the pool passages only (memory)
        o["sc"] = {r: {i: float(v[i]) for i in keep} for r, v in (("minilm_dense", dm), ("minilm_bm25", fuse), ("mxbai_dense", dx))}
        out[qid] = o
    return out


def stage_seeds(a, test, commit):
    import pickle
    import torch
    from types import SimpleNamespace
    from llama_index.core import PromptTemplate, Settings
    import kg_rag_distractor as K
    from open_step0 import build_labels
    from retrievers import min_max_normalize
    reenable_logging()

    out = f"{RD}/seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    if DECL not in open(REP).read().split("\n")[2]:
        sys.exit("the declaration must be at the top of the report")
    if os.path.exists(NEW_KG):
        sys.exit(f"{NEW_KG} already exists; it must be new")
    corpus = load_corpus()
    ids = [c["id"] for c in corpus]
    by_id = {c["id"]: c for c in corpus}
    dev = json.load(open(DEV))

    # labels: the labels_dev.json rule, re-checked on dev first
    ldev, _ = build_labels(dev, corpus)
    old = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
    lab_dev_same = sum(ldev[q] == old[q] for q in old)
    stage(f"labels rule re-check on dev: {lab_dev_same}/{len(old)} questions identical to labels_dev.json")
    if lab_dev_same != len(old):
        sys.exit("the label rule does not reproduce labels_dev.json; stopping")
    labels, short = build_labels(test, corpus)
    n_ab = sum(bool(v["containment_ab"]) for v in labels.values())
    json.dump(dict(meta=dict(commit=commit, rule="open_step0.build_labels (= labels_dev.json)", n_containment_ab=n_ab, short=short),
                   labels=labels), xopen(f"{RD}/labels_test.json"))
    stage(f"test labels: {n_ab}/1400 questions with >= 1 containment answer-bearing passage")

    rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    # the seed rule re-checked on dev against the earlier dev open runs (top-10 ids; RRF scores exactly)
    d = corpus_lists(dev, ("minilm", "mxbai"), ids, rb)
    S0, SX = json.load(open(f"{EA}/answers/seeds.json"))["seedsO"], json.load(open(f"{EA}/answers/seeds_extra.json"))["seedsO"]
    dchk = dict(minilm_dense=sum([ids[i] for i in d[q]["minilm_dense"][:10]] == [c for c, _ in S0["minilm"]["alone"][q]] for q in d),
                mxbai_dense=sum([ids[i] for i in d[q]["mxbai_dense"][:10]] == [c for c, _ in S0["mxbai"]["alone"][q]] for q in d),
                minilm_bm25=sum([[ids[i], d[q]["sc"]["minilm_bm25"][i]] for i in d[q]["minilm_bm25"][:10]] == SX["minilm"]["bm25"][q] for q in d))
    stage(f"seed rule re-check on dev vs the earlier dev open runs: {dchk}")
    if any(v != 200 for v in dchk.values()):
        sys.exit("the seed rule does not reproduce the dev open seeds; stopping")
    del d

    passes = [corpus_lists(test, ("minilm", "mxbai"), ids, rb) for _ in (1, 2)]  # fresh encoders each pass
    det = {r: sum(passes[0][q][r] == passes[1][q][r] for q in passes[0]) for r in RUNS}
    stage(f"determinism (pass 1 = pass 2, top-20 lists): {det}")
    if any(v != 1400 for v in det.values()):
        sys.exit("seed lists not deterministic; stopping")
    L = passes[0]
    del passes
    pools, seeds = {}, {r: {} for r in RUNS}
    for q in test:
        qid = str(q["id"])
        pool = []
        for r in RUNS:
            pool += [i for i in L[qid][r] if i not in pool]
        pools[qid] = [ids[i] for i in pool]
        for r in RUNS:
            sc = L[qid]["sc"][r]
            if r == "minilm_bm25":
                seeds[r][qid] = [[ids[i], sc[i]] for i in L[qid][r][:10]]
            else:
                mm = dict(zip(pool, min_max_normalize([sc[i] for i in pool])))
                seeds[r][qid] = [[ids[i], float(mm[i])] for i in L[qid][r][:10]]
    differ = sum([c for c, _ in seeds["minilm_bm25"][q]] != [c for c, _ in seeds["minilm_dense"][q]] for q in pools)
    stage(f"shared pools: mean {np.mean([len(p) for p in pools.values()]):.1f} passages / q; MiniLM+BM25 seeds differ from MiniLM: {differ}/1400")

    # KG-64 status of every pool passage
    raw = raw_keys(dev + test)
    folders = [KGFolder(d) for d in OLD_KG]
    uniq = sorted({c for p in pools.values() for c in p})
    status, todo_r, todo_g = {}, [], []
    for cid in uniq:
        c = by_id[cid]
        dk, _ = node_of(c)
        hit, src = None, None
        for d, fo in zip(OLD_KG, folders):
            hit = lookup(c, dk, fo, raw)
            if hit is not None:
                src = os.path.basename(d)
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
    for q in test:
        texts = sorted((by_id[c]["text"] for c in pools[str(q["id"])]), key=lambda t: -len(tok(t)))[:10]
        try:
            synth._make_compact_text_chunks(q["body"], [t + "\n" for t in texts])
        except RuntimeError:
            at_risk.append(str(q["id"]))
    meta = dict(commit=commit, pythonhashseed=os.environ.get("PYTHONHASHSEED"), labels_dev_recheck=lab_dev_same, n_containment_ab=n_ab,
                dev_seed_recheck=dchk, determinism=det, seeds_differ_minilm_bm25_vs_minilm=differ,
                mean_pool=float(np.mean([len(p) for p in pools.values()])), n_unique_pool=len(uniq),
                src_counts={s: sum(v["src"] == s for v in status.values()) for s in sorted({v["src"] for v in status.values()})},
                todo_ragmini=len(todo_r), todo_gold=len(todo_g), gold_doc_files=len({g["doc_key"] for g in todo_g}),
                at_risk=at_risk, carrier=str(dev[0]["id"]))
    stage("seeds: " + json.dumps({k: v for k, v in meta.items() if k != "at_risk"}) + f"; at-risk questions (10-longest bound): {len(at_risk)}")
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
    reg = f"{RD}/extract_gold_newfiles.json"
    new_files = sorted({f"{NEW_KG}/{g['doc_key']}.json" for g in todo})
    if not os.path.exists(reg):  # first attempt: the folder must be new
        os.makedirs(NEW_KG)  # fails if it exists
        json.dump(new_files, xopen(reg))
    elif json.load(open(reg)) != new_files:
        sys.exit("gold todo changed between attempts; stopping")
    todo = [g for g in todo if g["chunk_key"] not in load_existing(NEW_KG, g["doc_key"])]
    stage(f"gold passages to extract: {len(todo)} -> {NEW_KG} (texts from corpus.jsonl)")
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
    corpus = load_corpus()
    by_id = {c["id"]: c for c in corpus}
    dev = json.load(open(DEV))
    raw = raw_keys(dev + test)
    folders = {os.path.basename(d): KGFolder(d) for d in OLD_KG}
    newf = KGFolder(NEW_KG)
    st, kg, missing, new = P["status"], {}, [], {"ragmini": [0, 0], "gold": [0, 0]}
    for cid, s in st.items():
        if s["src"] == "todo":
            hit = lookup(by_id[cid], s["doc_key"], newf, raw)
            if hit is None:
                missing.append(cid)
                continue
            new[by_id[cid]["source"]][0] += 1
            new[by_id[cid]["source"]][1] += not hit[1]
            s.update(src="open_test_new", key=hit[0], n_trip=len(hit[1]))
            trip = hit[1]
        else:
            trip = folders[s["src"]].get(s["doc_key"])[s["key"]]
        kg.setdefault(s["doc_key"], {})[cid] = trip
    if missing:
        sys.exit(f"{len(missing)} pool passages have no extraction record: {missing[:5]}")
    carrier_extra = sorted(set(os.listdir(NEW_KG)) - {f"{s['doc_key']}.json" for s in st.values() if s["src"] == "open_test_new"})
    has = lambda cid: bool(st[cid]["n_trip"])
    qids = [str(q["id"]) for q in test]
    m = P["meta"]
    L = ["## KG-64 coverage and prompt-split check (before the answer runs)", "",
         f"Code: `code/tools/test_open.py`, branch `test/open`, seeds at commit `{m['commit']}`, this stage at `{commit}`.", "",
         f"- Labels: the `labels_dev.json` rule (`open_step0.build_labels`) re-checked on dev: {m['labels_dev_recheck']}/200 identical. "
         f"Test questions with ≥ 1 containment answer-bearing passage: **n = {m['n_containment_ab']}** (retrieval metrics are over these).",
         f"- Seed rule re-checked on dev against the earlier dev open runs (top-10): {m['dev_seed_recheck']} of 200. Test seed lists "
         f"deterministic over two independent encodings: {m['determinism']} of 1400. MiniLM+BM25 seeds differ from MiniLM dense on "
         f"{m['seeds_differ_minilm_bm25_vs_minilm']}/1400 questions.",
         f"- Shared pools: {m['mean_pool']:.1f} passages / question on average ({m['n_unique_pool']:,} unique).",
         f"- KG-64 records before: " + ", ".join(f"{k} {v:,}" for k, v in m["src_counts"].items()) + ".",
         f"- New in `extract_subkgs_open_test/` (new folder): rag-mini {new['ragmini'][0]:,} (extractor ce5ca3b, byte-identical; "
         f"{new['ragmini'][1]} without triplets), gold {new['gold'][0]:,} (extract_triplets wrapper, text from corpus.jsonl; "
         f"{new['gold'][1]} without triplets). The extractor's carrier question (dev {m['carrier']}) also wrote its own gold snippets "
         f"there ({len(carrier_extra)} doc file(s), never used: those passages are found earlier in `extract_subkgs_open`). "
         "Existing KG files are unchanged (md5, see the driver log). Every pool passage has an extraction record.", "",
         "| Run | seeds with triplets / 10 | questions with all 10 seeds covered | pool passages with triplets / q |", "|---|---|---|---|"]
    for r in RUNS:
        sw = np.mean([sum(has(c) for c, _ in P["seeds"][r][q]) for q in qids])
        full = sum(all(has(c) for c, _ in P["seeds"][r][q]) for q in qids)
        L.append(f"| {NAME[r]} | {sw:.2f} | {full}/1400 | {np.mean([sum(has(c) for c in P['pools'][q]) for q in qids]):.1f} (of {m['mean_pool']:.1f}) |")

    # exact split check for the at-risk questions (each run's real KG chain, PYTHONHASHSEED 0), with the overflow fallback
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
          f"their actual final contexts were checked exactly for all 3 runs. Contexts that overflow (the overflow fallback drops the "
          f"lowest-reranked chunk(s); expected triggers in the answer runs): {len(exact)}" + (":" if exact else "."), ""]
    if exact:
        L += ["| Question | Run | chunks | context tokens | after fallback: chunks dropped → context tokens (budget) |", "|---|---|---|---|---|"]
        for k, v in sorted(exact.items()):
            qq, rr = k.split("|")
            fb = v.get("fallback")
            L.append(f"| {qq} | {NAME[rr]} | {v['n_chunks']} | {v['context_tokens']} | "
                     + (f"{len(fb['dropped'])} → {fb['after']['context_tokens']} ({fb['budget']})" if fb else f"FAILED: {v['fallback_error']}") + " |")
    json.dump(dict(meta=dict(commit=commit, seeds_commit=m["commit"], new=new, carrier_extra_files=carrier_extra,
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
    stage(f"START {a.run} ({NAME[a.run]}) on {len(test)} test questions, open retrieval, overflow_fallback={args.overflow_fallback} -> {path}")
    K.init_models(args)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = None
    K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    K.build_retriever = TF.fixed_retriever(seeds[a.run])
    t0 = time.time()
    pred = K.predict(args, test, G["kg"], reranker, lookup_hf, all_ids)
    pred["meta"] = dict(commit=commit, pythonhashseed=0, run=a.run, name=NAME[a.run], split="test_1400", setting="open",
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


# ------------------------------------------------------------------ score (CPU)
def stage_score(a, test, commit):
    from scipy.stats import binomtest, t as tdist
    if "## Results" in open(REP).read():
        sys.exit("results already present; refusing")
    gold = {str(q["id"]): q for q in test}
    qids = list(gold)
    P = json.load(open(f"{RD}/seeds.json"))
    G = json.load(open(f"{RD}/open_kg.json"))["meta"]
    labels = json.load(open(f"{RD}/labels_test.json"))["labels"]
    pos = {c["id"]: i for i, c in enumerate(load_corpus())}
    lab = [q for q in qids if labels[q]["containment_ab"]]
    R, info, trig = {}, {}, {}
    for r in RUNS:
        pred = json.load(open(f"{RD}/{r}_h0.json"))
        if pred["meta"]["pythonhashseed"] != 0 or set(pred["answer"]) != set(qids):
            sys.exit(f"{r}: hash seed / question set mismatch")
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
    obs = sorted(f"{t['qid']}|{r}" for r in RUNS for t in trig[r])
    L = ["## Results", "",
         f"Code: branch `test/open`; seeds / KG / answers at commits `{P['meta']['commit']}` / `{G['commit']}` / "
         + ", ".join(f"{r} `{info[r]['commit']}`" for r in RUNS) + f"; scoring at `{commit}`. Log: `output/logs/test_open.log`.", "",
         "### Checks", "",
         "- Runs (answers / empty / seed docs = seeds): " + "; ".join(f"{r} {info[r]['n']}/{info[r]['empty']}/{info[r]['seeds_match']}" for r in RUNS) + ".",
         f"- Overflow fallback: expected from the exact check {G['expected_fallbacks'] or 'none'}; triggered "
         + ("; ".join(f"{t['qid']} / {r}: dropped {len(t['dropped'])} chunk(s), context {t['before']['context_tokens']} → "
                      f"{t['after']['context_tokens']} tokens (budget {t['budget']})" for r in RUNS for t in trig[r]) or "none")
         + f" ({'as expected' if obs == G['expected_fallbacks'] else 'DIFFERS from the expectation'}).", "",
         "### Table — open retrieval, test, KG2RAG mode", "",
         f"Strict SAcc and LAcc over all 1,400 questions; ROUGE-2 F1 over the {len(common)} questions where all 3 runs have a justification; "
         f"Hit@5 / Hit@10 / MRR@10 of the seeds (passage level) over the {len(lab)} questions with ≥ 1 containment answer-bearing passage.", "",
         f"| Run | Strict SAcc | LAcc | ROUGE-2 F1 (n = {len(common)}) | Hit@5 | Hit@10 | MRR@10 |", "|---|---|---|---|---|---|---|"]
    for r in RUNS:
        x = qual[r]
        L.append(f"| {NAME[r]} | {x['s']:.3f} | {x['l']:.3f} | {x['r']:.3f} | {x['h5']:.3f} | {x['h10']:.3f} | {x['mrr']:.3f} |")
    L.append("")

    def mcn(ref, arm):
        ao = sum(R[arm][q]["s"] and not R[ref][q]["s"] for q in qids)
        ro = sum(R[ref][q]["s"] and not R[arm][q]["s"] for q in qids)
        return ao, ro, (binomtest(min(ao, ro), ao + ro, 0.5).pvalue if ao + ro else 1.0)
    I = ["# Internal statistics — final open-retrieval test (as declared)", "",
         f"Scoring commit `{commit}`. Strict SAcc, 1,400 questions; McNemar exact, two-sided.", "",
         "| Comparison | Δ (points) | arm-only / reference-only | McNemar p |", "|---|---|---|---|"]
    for labx, ref, arm in (("Primary: MiniLM+BM25 (rank_bm25) RRF vs MiniLM dense only", "minilm_dense", "minilm_bm25"),
                           ("Secondary: MiniLM dense only vs mxbai dense only", "mxbai_dense", "minilm_dense"),
                           ("Secondary: MiniLM+BM25 vs mxbai dense only (see TOST)", "mxbai_dense", "minilm_bm25")):
        ao, ro, p = mcn(ref, arm)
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
    json.dump(dict(meta=dict(commit=commit), quality=qual, n_rouge_common=len(common), n_ab=len(lab), perq=R), xopen(f"{RD}/scores.json"))
    with xopen(f"{RD}/test_open_internal_stats.md") as f:
        f.write("\n".join(I) + "\n")
    report(L)
    print("\n".join(I))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("seeds", "extract_gold", "coverage", "answers", "score"), required=True)
    p.add_argument("--run")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    commit = TF.git_commit()
    test = json.load(open(TEST))
    stage(f"test_open stage={a.stage} run={a.run} commit={commit}")
    {"seeds": stage_seeds, "extract_gold": stage_extract_gold, "coverage": stage_coverage, "answers": stage_answers,
     "score": stage_score}[a.stage](a, test, commit)


if __name__ == "__main__":
    main()
