"""Weak-embedder condition, Phase 2 (EXPLORATORY answer runs). KG2RAG mode, PYTHONHASHSEED 0, context-window fix. Dev only
(dev_200.json; never reads test_1400.json). From code/ (vllm_test env):
    python tools/embedders_answers.py --stage seeds                 # GPU encoders, no vLLM: seeds, open pools, KG status
    [driver: preprocess/extract_kg_bioasq_kg64.py (ce5ca3b, unchanged) on the rag-mini passages to extract]
    python tools/embedders_answers.py --stage extract_gold          # vLLM: gold passages (extract_triplets wrapper)
    python tools/embedders_answers.py --stage coverage              # CPU: coverage section, before answers
    PYTHONHASHSEED=0 python tools/embedders_answers.py --stage answers --run NAME
    python tools/embedders_answers.py --stage score                 # CPU
Runs NAME = <setting>_<E>_<arm>, setting in {B, open}, E in {minilm, bgesmall, medcpt, mxbai}, arm in {alone, q1s};
B_mxbai_* are reused from answers/ctxfix (post-fix) and never rerun.
Seeds (= Phase 1 lists, checked 200/200 against embedders_seeds.json) with the pipeline retrievers' scores:
  Setting B, HF embedders: the pipeline's own objects with Settings.embed_model = E: VectorStoreIndex over the pool,
    HybridAlphaRetriever(alpha 1) for E alone, Q1sRRF (pipeline RRFRetriever with the cached Q1-SPLADE pool scores of
    q1splade_full/seeds.json) for E+Q1-SPLADE; MedCPT: its inner products, min-max over the pool (E alone) / RRF k=60 over
    scores_to_ranks (hybrid), _top_k order.
  Open: as open_kg_dev: per E, pool = E top-20 then the E+Q1s top-20 passages not in it; seeds = the arm's own top-10;
    scores = min-max of E over the pool (E alone) / the corpus-level RRF sum (hybrid).
Answers: the unchanged kg_rag_distractor.predict / process_sample (with the e063e00 reader fix) with build_retriever ->
  fixed seeds (pool nodes, the scores above) and, in open retrieval, get_candidates -> the pool.
KG-64: Setting B = extract_subkgs_hard; open = extract_subkgs_hard (read only) then extract_subkgs_open, missing passages
  extracted into extract_subkgs_open as NEW files only (the seeds stage stops if a missing gold passage's doc file already
  exists there). Never overwrites outputs.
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
from open_kg_dev import KGFolder, lookup, md5_12, node_of, raw_keys  # noqa: E402

M = "/media/gsk/disk4t/amber/projects/KG2RAG"
A = f"{M}/output/bioasq/embedders"
RD = f"{A}/answers"
REP = f"{A}/embedders_answers_dev.md"
LEX, OPEN = f"{M}/output/bioasq/lexical", f"{M}/output/bioasq/open"
HARD_KG, BASE_KG, OPEN_KG, OPEN2_KG = (f"{M}/data/bioasq/kgs/{d}" for d in ("extract_subkgs_hard", "extract_subkgs", "extract_subkgs_open", "extract_subkgs_open2"))
# extract_subkgs_open2 (user decision 2026-11-23): gold passages whose PMID doc file already exists in extract_subkgs_open
# go to this NEW folder instead, so no existing KG file is ever edited; lookup order hard -> base -> open -> open2.
ES = ("minilm", "bgesmall", "medcpt", "mxbai")
ENAME = {"mxbai": "mxbai-embed-large-v1", "minilm": "all-MiniLM-L6-v2", "bgesmall": "bge-small-en-v1.5", "medcpt": "MedCPT"}
ARMS = ("alone", "q1s")
ANAME = {"alone": "E alone", "q1s": "E+Q1-SPLADE RRF"}
REUSE = {"B_mxbai_alone": f"{M}/output/bioasq/lexical/answers/ctxfix/B_kg_dense_h0.json",
         "B_mxbai_q1s": f"{M}/output/bioasq/lexical/answers/ctxfix/B_kg_q1s_h0.json"}
DECL = '"Primary per embedder: E+Q1-SPLADE RRF vs E alone, strict SAcc, McNemar; Holm over all comparisons.'


def hashseed():
    return os.environ.get("PYTHONHASHSEED", "unset")


def stage(msg):
    print(f"[{time.strftime('%F %T')}] [PYTHONHASHSEED={hashseed()}] {msg}", flush=True)


def git_commit():
    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/embedders_answers.py before producing results")
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def run_path(name):
    return REUSE.get(name, f"{RD}/{name}_h0.json")


# ------------------------------------------------------------------ seeds
def stage_seeds(a, dev, commit):
    import scipy.sparse as sp
    from llama_index.core import Settings, VectorStoreIndex
    import kg_rag_distractor as K
    from embedders_dev import EMB, HFEnc, MedCPT
    from lexical_dev import minrank
    from lexical_phase2 import Splade8
    from open_step0 import load_corpus, ranked_top
    from q1splade_full_dev import Q1sRRF
    from retrievers import HybridAlphaRetriever, dedup_chunks, min_max_normalize, scores_to_ranks, tie_break_key

    out = f"{RD}/seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    if DECL not in open(REP).read():
        sys.exit("the declaration must be at the top of the report")
    os.makedirs(RD, exist_ok=True)
    qids = [str(q["id"]) for q in dev]
    gen = json.load(open(f"{LEX}/q1_generations_dev.json"))["generations"]
    S = json.load(open(f"{M}/output/bioasq/lexical/answers/q1splade_full/seeds.json"))
    P1 = json.load(open(f"{A}/embedders_seeds.json"))["lists"]
    lookup_hf, all_ids = K.load_ragmini_corpus()
    dist = json.load(open("../data/bioasq/distractors_hard15.json"))
    pools = {}
    for q in dev:
        _, dc, _, _ = K.build_chunks(K.bioasq_candidates(q, lookup_hf, all_ids, 15, saved=dist), {})
        pools[str(q["id"])] = dict(raw=list(dc), dd=dedup_chunks(dc))
    uniq = sorted({n.text for p in pools.values() for n in p["dd"]})
    row = {t: i for i, t in enumerate(uniq)}
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    ids = [c["id"] for c in corpus]
    S_open = sp.load_npz(f"{LEX}/splade_open_csr.npz")
    splade = Splade8()
    Q1q = splade.encode([f"{q['body']} {gen[str(q['id'])]}" for q in dev])
    del splade
    q1o = {str(q["id"]): np.asarray((S_open @ Q1q[j].T).todense()).ravel() for j, q in enumerate(dev)}

    seedsB, seedsO, poolsO, chk = {}, {}, {}, {}
    for e in ES:
        stage(f"{e}: seeds")
        enc = MedCPT() if e == "medcpt" else HFEnc(EMB[e], None if e == "mxbai" else 64)
        Qe = enc.q([q["body"] for q in dev])
        sb = {"alone": {}, "q1s": {}}
        if e == "medcpt":
            Be = np.load(f"{A}/cache/settingB_medcpt.npy")
        else:
            Settings.embed_model = enc.m
        for j, q in enumerate(dev):
            qid, p = str(q["id"]), pools[str(q["id"])]
            lex = S["lex"][qid]
            if e == "medcpt":
                dd = p["dd"]
                raw = [float(x) for x in Be[[row[n.text] for n in dd]] @ Qe[j]]
                order = lambda sc: sorted(range(len(dd)), key=lambda i: (-sc[i], tie_break_key(q["id"], dd[i].id_)))[:10]
                dn = min_max_normalize(raw)
                sb["alone"][qid] = [[dd[i].id_, float(dn[i])] for i in order(dn)]
                rr = [1.0 / (60 + x) + 1.0 / (60 + y) for x, y in zip(scores_to_ranks(raw), scores_to_ranks([lex[n.id_] for n in dd]))]
                sb["q1s"][qid] = [[dd[i].id_, float(rr[i])] for i in order(rr)]
            else:
                idx = VectorStoreIndex(p["raw"], show_progress=False)
                sb["alone"][qid] = [[n.node.id_, float(n.score)] for n in HybridAlphaRetriever(idx, p["raw"], 10, alpha=1.0, qid=q["id"]).retrieve(q["body"])]
                sb["q1s"][qid] = [[n.node.id_, float(n.score)] for n in Q1sRRF(idx, p["raw"], 10, lex, k=60, qid=q["id"]).retrieve(q["body"])]
        Pe = np.load(f"{OPEN}/corpus_emb.npy") if e == "mxbai" else np.load(f"{A}/cache/open_{e}.npy")
        so, po = {"alone": {}, "q1s": {}}, {}
        for j, q in enumerate(dev):
            qid = str(q["id"])
            dO = Pe @ Qe[j]
            fuse = 1.0 / (60 + minrank(dO)) + 1.0 / (60 + minrank(q1o[qid]))
            D, Q = ranked_top(dO, ids, qid, 20), ranked_top(fuse, ids, qid, 20)
            pool = D + [i for i in Q if i not in set(D)]
            po[qid] = [ids[i] for i in pool]
            dsc = dict(zip(pool, min_max_normalize([float(dO[i]) for i in pool])))
            so["alone"][qid] = [[ids[i], dsc[i]] for i in D[:10]]
            so["q1s"][qid] = [[ids[i], float(fuse[i])] for i in Q[:10]]
        for arm in ARMS:
            chk[f"B_{e}_{arm}"] = sum([c for c, _ in sb[arm][q]] == P1["B"][f"{e}_{arm}"][q] for q in qids)
            chk[f"open_{e}_{arm}"] = sum([c for c, _ in so[arm][q]] == P1["open"][f"{e}_{arm}"][q] for q in qids)
        if e == "mxbai":  # = the seeds of the reused / earlier runs
            chk["B_mxbai_vs_q1splade_seeds"] = sum(sb["alone"][q] == S["lists"]["dense"][q] and sb["q1s"][q] == S["lists"]["q1s"][q] for q in qids)
            KP = json.load(open(f"{M}/output/bioasq/lexical/answers/kg_final/pool.json"))
            chk["open_mxbai_vs_kg_final_pool"] = sum(po[q] == KP["pools"][q] and so["alone"][q] == KP["seeds"]["dense"][q]
                                                     and so["q1s"][q] == KP["seeds"]["q1s"][q] for q in qids)
        seedsB[e], seedsO[e], poolsO[e] = sb, so, po
        del enc
        stage(f"{e}: checks so far {chk}")
    if any(v != 200 for v in chk.values()):
        sys.exit(f"seed checks failed: {chk}")

    # KG-64 records for every open pool passage (union over embedders)
    by_id = {c["id"]: c for c in corpus}
    raw = raw_keys(dev)
    devkeys = set(raw) | {k for v in raw.values() for k in v}
    hard, base, okg = KGFolder(HARD_KG), KGFolder(BASE_KG), KGFolder(OPEN_KG)
    uniqO = sorted({c for e in ES for p in poolsO[e].values() for c in p})
    status, todo_r, todo_g, coll = {}, [], [], []
    for cid in uniqO:
        c = by_id[cid]
        dk, _ = node_of(c)
        hit, src = lookup(c, dk, hard, raw), "hard"
        if hit is None:
            hit, src = lookup(c, dk, base, raw), "base"
        if hit is None:
            hit, src = lookup(c, dk, okg, raw), "open_existing"
        if hit is None:
            src = "todo"
            if c["source"] == "ragmini":
                todo_r.append(cid)
                if os.path.exists(f"{OPEN_KG}/{dk}.json"):
                    coll.append(cid)
            else:
                kd = OPEN2_KG if os.path.exists(f"{OPEN_KG}/{dk}.json") else OPEN_KG
                todo_g.append(dict(corpus_id=cid, doc_key=dk, chunk_key=md5_12(c["text"]), text=c["text"], dev_gold=cid[5:] in devkeys, kg_dir=kd))
        status[cid] = dict(src=src, doc_key=dk, key=hit[0] if hit else None, n_trip=len(hit[1]) if hit else None)
        if src == "todo":
            status[cid]["kg_dir"] = next((g["kg_dir"] for g in todo_g if g["corpus_id"] == cid), OPEN_KG)
    rid = lambda cid: int(cid.split("_", 1)[1])
    ws_bad = sum(lookup_hf[rid(c)].strip() != by_id[c]["text"] for c in todo_r)
    # one doc file per new gold passage group: a doc file may receive several new chunks, but only if it is new
    meta = dict(commit=commit, checks=chk, n_unique_open=len(uniqO), todo_ragmini=len(todo_r), todo_gold=len(todo_g),
                todo_gold_dev=sum(g["dev_gold"] for g in todo_g), todo_gold_open2=sum(g["kg_dir"] == OPEN2_KG for g in todo_g), collisions=len(coll), ragmini_text_mismatch=ws_bad,
                src_counts={s: sum(v["src"] == s for v in status.values()) for s in ("hard", "base", "open_existing", "todo")},
                mean_pool={e: float(np.mean([len(p) for p in poolsO[e].values()])) for e in ES})
    stage("seeds: " + json.dumps(meta))
    if coll or ws_bad:
        sys.exit(f"stopping: {len(coll)} passages to extract would have to be added to EXISTING files in {OPEN_KG} "
                 f"(first: {coll[:3]}), rag-mini text mismatches {ws_bad}")
    # the extractor's carrier question = dev index 0 (as open_kg_dev; its one gold snippet is already in extract_subkgs_open,
    # so the extractor skips it and only creates the new rag-mini files)
    json.dump({str(dev[0]["id"]): [rid(c) for c in todo_r]}, open(f"{RD}/extract_ragmini_distractors.json", "x"))
    json.dump(todo_g, open(f"{RD}/extract_gold_todo.json", "x"))
    json.dump(dict(meta=meta, seedsB=seedsB, seedsO=seedsO, poolsO=poolsO, status=status), open(out, "x"))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ extract_gold
def stage_extract_gold(a, dev, commit):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from llama_index.llms.openai_like import OpenAILike
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))
    from extract_kg_bioasq_kg64 import extract_triplets, load_existing  # unchanged (ce5ca3b)

    todo = json.load(open(f"{RD}/extract_gold_todo.json"))
    new_files = sorted({f"{g['kg_dir']}/{g['doc_key']}.json" for g in todo})
    done_before = json.load(open(f"{RD}/extract_gold_newfiles.json")) if os.path.exists(f"{RD}/extract_gold_newfiles.json") else None
    if done_before is None:  # first attempt: every target doc file must be new (and extract_subkgs_open2 a new folder)
        pre = [f for f in new_files if os.path.exists(f)]
        if pre:
            sys.exit(f"{len(pre)} target doc files already exist ({pre[:3]}); refusing (new files only)")
        if any(g["kg_dir"] == OPEN2_KG for g in todo):
            os.makedirs(OPEN2_KG)  # fails if it already exists
        json.dump(new_files, open(f"{RD}/extract_gold_newfiles.json", "x"))
    else:  # retry attempt: only files this stage created may be touched
        assert done_before == new_files
    todo = [g for g in todo if g["chunk_key"] not in load_existing(g["kg_dir"], g["doc_key"])]
    stage(f"gold passages to extract: {len(todo)} (texts from corpus.jsonl; new doc files only)")
    llm = OpenAILike(model="meta-llama/Llama-3.1-8B-Instruct", api_base="http://127.0.0.1:8000/v1", api_key="dummy",
                     is_chat_model=True, request_timeout=120, temperature=0.0, max_tokens=64)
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
            cur = load_existing(g["kg_dir"], g["doc_key"])
            cur[g["chunk_key"]] = trip
            with open(f"{g['kg_dir']}/{g['doc_key']}.json", "w") as f:
                json.dump(cur, f)
            done += 1
    stage(f"gold: extracted {done}, no triplets {empty}, failed {failed} in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ coverage
def stage_coverage(a, dev, commit):
    from open_step0 import load_corpus
    P = json.load(open(f"{RD}/seeds.json"))
    out = f"{RD}/open_kg.json"
    if os.path.exists(out) or "## Open KG-64 triplet coverage" in open(REP).read():
        sys.exit("coverage already done; refusing")
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    by_id = {c["id"]: c for c in corpus}
    raw = raw_keys(dev)
    okg, okg2 = KGFolder(OPEN_KG), KGFolder(OPEN2_KG)
    st, kg, missing, new = P["status"], {}, [], {"ragmini": [0, 0], "gold": [0, 0]}
    folders = {"hard": KGFolder(HARD_KG), "base": KGFolder(BASE_KG), "open_existing": okg}
    for cid, s in st.items():
        if s["src"] == "todo":
            hit = lookup(by_id[cid], s["doc_key"], okg if s.get("kg_dir", OPEN_KG) == OPEN_KG else okg2, raw)
            if hit is None:
                missing.append(cid)
                continue
            src = by_id[cid]["source"]
            new[src][0] += 1
            new[src][1] += not hit[1]
            s.update(src="open_new", key=hit[0], n_trip=len(hit[1]))
            trip = hit[1]
        else:
            trip = folders[s["src"]].get(s["doc_key"])[s["key"]]
        kg.setdefault(s["doc_key"], {})[cid] = trip
    if missing:
        sys.exit(f"{len(missing)} pool passages have no extraction record: {missing[:5]}")
    import kg_rag_distractor as K
    hardkg = K.read_kg(HARD_KG)
    qids = [str(q["id"]) for q in dev]
    has = lambda cid: bool(st[cid]["n_trip"])
    before = lambda cid: st[cid]["src"] != "open_new" and bool(st[cid]["n_trip"])
    mean = lambda xs: float(np.mean(xs))
    m = P["meta"]
    L = ["## Open KG-64 triplet coverage (before any answer run)", "",
         f"Code: `code/tools/embedders_answers.py` at commit `{commit}`. Seeds = Phase 1 lists for every (setting, embedder, arm) "
         f"(checks: {m['checks']}). Open pools: " + ", ".join(f"{ENAME[e]} {m['mean_pool'][e]:.1f}" for e in ES)
         + f" passages / q ({m['n_unique_open']} unique over all embedders).", "",
         f"- Records before: {m['src_counts']['hard']} in `extract_subkgs_hard`, {m['src_counts']['base']} only in `extract_subkgs`, "
         f"{m['src_counts']['open_existing']} in `extract_subkgs_open` (earlier open run), {m['src_counts']['todo']} with none.",
         f"- New in `extract_subkgs_open/` (new files only): rag-mini {new['ragmini'][0]} (extractor ce5ca3b, unchanged; {new['ragmini'][1]} empty), "
         f"gold {new['gold'][0]} (extract_triplets wrapper, corpus text; {new['gold'][1]} empty; {m['todo_gold_dev']} dev gold, "
         f"{m['todo_gold'] - m['todo_gold_dev']} non-dev gold; {m['todo_gold_open2']} of them in the new folder `extract_subkgs_open2/` because their "
         "PMID doc file already existed in `extract_subkgs_open/`, which is never edited). Every pool passage now has an extraction record.", "",
         "| Embedder | Arm | Setting B: seeds with triplets / 10 | open: seeds with triplets / 10, before → after | open: q with all 10 seeds covered | open pool: passages with triplets / q, before → after |",
         "|---|---|---|---|---|---|"]
    for e in ES:
        for arm in ARMS:
            sB = mean([sum(bool(hardkg.get(c.split("##")[0], {}).get(c.split("##")[1])) for c, _ in P["seedsB"][e][arm][q]) for q in qids])
            so = P["seedsO"][e][arm]
            bf, af = mean([sum(before(c) for c, _ in so[q]) for q in qids]), mean([sum(has(c) for c, _ in so[q]) for q in qids])
            full = sum(all(has(c) for c, _ in so[q]) for q in qids)
            pb, pa = mean([sum(before(c) for c in P["poolsO"][e][q]) for q in qids]), mean([sum(has(c) for c in P["poolsO"][e][q]) for q in qids])
            L.append(f"| {ENAME[e] if arm == 'alone' else ''} | {ANAME[arm]} | {sB:.2f} | {bf:.2f} → {af:.2f} | {full}/200 | {pb:.1f} → {pa:.1f} (of {m['mean_pool'][e]:.1f}) |")
    L.append("")
    json.dump(dict(meta=dict(commit=commit, new=new), kg=kg, status=st), open(out, "x"))
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------ answers
def stage_answers(a, dev, commit):
    from types import SimpleNamespace
    from FlagEmbedding import FlagReranker
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore
    import kg_rag_distractor as K
    from open_step0 import load_corpus
    from retrievers import dedup_chunks

    if hashseed() != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    setting, e, arm = a.run.split("_")
    if a.run in REUSE:
        sys.exit(f"{a.run} is reused from {REUSE[a.run]}; not rerun")
    path = run_path(a.run)
    if os.path.exists(path):
        stage(f"SKIP {a.run} (exists)")
        return
    if os.path.exists(path + ".partial"):
        sys.exit(f"{path}.partial exists from an earlier attempt; inspect it, then move it away")
    P = json.load(open(f"{RD}/seeds.json"))
    if setting == "B":
        seeds = P["seedsB"][e][arm]
        kg = K.read_kg(HARD_KG)
        cands = None
    else:
        G = json.load(open(f"{RD}/open_kg.json"))
        kg = G["kg"]
        corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
        by_id = {c["id"]: c for c in corpus}
        nid = lambda cid: "##".join(node_of(by_id[cid]))
        cands = {q: [(*node_of(by_id[c]), by_id[c]["text"]) for c in p] for q, p in P["poolsO"][e].items()}
        seeds = {q: [[nid(c), s] for c, s in v] for q, v in P["seedsO"][e][arm].items()}

    class FixedSeeds(BaseRetriever):
        def __init__(self, doc_chunks, items):
            by = {n.id_: n for n in dedup_chunks(doc_chunks)}
            self.items = [(by[i], s) for i, s in items]
            super().__init__()

        def _retrieve(self, query_bundle):
            return [NodeWithScore(node=n, score=float(s)) for n, s in self.items]

    args = SimpleNamespace(llm_model=a.llm_model, llm_api_base=a.llm_api_base, llm_timeout=200, max_tokens=256,
                           embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cuda", retriever=a.run, top_k=10,
                           alpha=0.5, rrf_k=60, use_tpt=False, no_kg=False, expansion="entity+siblings",
                           n_distractors=15, checkpoint_every=20, result_path=path, rerank_batch_size=8)
    stage(f"START {a.run} ({setting}, {ENAME[e]}, {ANAME[arm]}) RERANK_BS=8 -> {path}")
    K.init_models(args)  # the fixed seeds make the pipeline's own VectorStoreIndex embedding irrelevant to the ranking
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = json.load(open("../data/bioasq/distractors_hard15.json"))
    if cands is not None:
        K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    K.build_retriever = lambda name_, index, doc_chunks, top_k, *, qid, **kw: FixedSeeds(doc_chunks, seeds[str(qid)])
    t0 = time.time()
    pred = K.predict(args, dev, kg, reranker, lookup_hf, all_ids)
    pred["meta"] = dict(pythonhashseed=0, run=a.run, commit=commit, rerank_bs=8)
    K.write_json(pred, path)
    same = sum(pred["seed_docs"][str(q["id"])] == list(dict.fromkeys(i.split("##")[0] for i, _ in seeds[str(q["id"])])) for q in dev)
    info = dict(run=a.run, commit=commit, seconds=round(time.time() - t0), seeds_match=same, empty=sum(not v for v in pred["answer"].values()))
    json.dump(info, open(f"{RD}/{a.run}_h0.info.json", "x"))
    stage(f"DONE {a.run}: {info}")
    if same != 200:
        sys.exit(3)


# ------------------------------------------------------------------ score
def stage_score(a, dev, commit):
    from scipy.stats import binomtest, wilcoxon
    from normalised_sacc import sacc_normalised
    from k_sensitivity import ab_chunks
    rep = open(REP).read()
    if "## Open KG-64 triplet coverage" not in rep or "## Results" in rep:
        sys.exit("coverage must be present and results absent")
    out = f"{RD}/perq.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    P1 = json.load(open(f"{A}/embedders_seeds.json"))["perq"]
    P = json.load(open(f"{RD}/seeds.json"))
    labels = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
    from open_step0 import load_corpus
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    pos = {c["id"]: i for i, c in enumerate(corpus)}

    def per_q(path):
        pred = json.load(open(path))
        o = {}
        for q in qids:
            ents, just = E.parse_response(pred["answer"][q])
            s_, l_, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            r = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            o[q] = dict(s=s_, n=sacc_normalised(ents, gold[q]["exact_answer"]), l=l_, r=r, sp=["##".join(x) for x in pred["sp"][q]])
        return o, pred.get("meta", {})

    def ab_final(setting, q, sp):
        if setting == "B":
            return bool(set(sp) & ab_chunks(gold[q]))
        abl = set(labels[q]["containment_ab"])
        return any(pos[c.split("##")[1]] in abl for c in sp)

    def mcn(d, m):
        ao = sum(m[q] and not d[q] for q in d)
        do = sum(d[q] and not m[q] for q in d)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)

    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    R, T, rows, info = {}, [], {}, {}
    for st_ in ("B", "open"):
        for e in ES:
            for arm in ARMS:
                name = f"{st_}_{e}_{arm}"
                R[name], meta = per_q(run_path(name))
                if meta.get("pythonhashseed") != 0:
                    sys.exit(f"{name}: not PYTHONHASHSEED 0")
                info[name] = meta.get("commit")
            d, m = R[f"{st_}_{e}_alone"], R[f"{st_}_{e}_q1s"]
            ra, rh = P1[st_][f"{e}_alone"], P1[st_][f"{e}_q1s"]
            labq = list(ra)
            both = [q for q in qids if d[q]["r"] is not None and m[q]["r"] is not None]
            for arm, x, rr in (("alone", d, ra), ("q1s", m, rh)):
                rows[(st_, e, arm)] = dict(h1=mean([rr[q]["hit"]["1"] for q in labq]), h5=mean([rr[q]["hit"]["5"] for q in labq]),
                                           h10=mean([rr[q]["hit"]["10"] for q in labq]), mrr=mean([rr[q]["rr"] for q in labq]),
                                           s=mean([x[q]["s"] for q in qids]), n=mean([x[q]["n"] for q in qids]), l=mean([x[q]["l"] for q in qids]),
                                           r=mean([x[q]["r"] for q in both]), nr=len(both), nab=len(labq))
            for key, lab in (("s", "strict SAcc"), ("n", "normalised SAcc"), ("l", "LAcc")):
                ao, do, p = mcn({q: d[q][key] for q in qids}, {q: m[q][key] for q in qids})
                T.append(dict(st=st_, e=e, lab=lab, d=100 * (rows[(st_, e, "q1s")][key] - rows[(st_, e, "alone")][key]), ao=ao, do=do, test="McNemar (200)", p=p))
            diff = [m[q]["r"] - d[q]["r"] for q in both]
            T.append(dict(st=st_, e=e, lab="ROUGE-2 (paired)", d=100 * (rows[(st_, e, "q1s")]["r"] - rows[(st_, e, "alone")]["r"]),
                          ao=sum(x > 0 for x in diff), do=sum(x < 0 for x in diff), test=f"Wilcoxon ({len(both)})",
                          p=float(wilcoxon(diff).pvalue) if any(diff) else 1.0))
            for k, lab in (("5", "seed Hit@5"), ("10", "seed Hit@10")):
                ao, do, p = mcn({q: ra[q]["hit"][k] for q in labq}, {q: rh[q]["hit"][k] for q in labq})
                T.append(dict(st=st_, e=e, lab=lab, d=100 * (rows[(st_, e, "q1s")][f"h{k}"] - rows[(st_, e, "alone")][f"h{k}"]), ao=ao, do=do,
                              test=f"McNemar ({len(labq)})", p=p))
            rd = [rh[q]["rr"] - ra[q]["rr"] for q in labq]
            T.append(dict(st=st_, e=e, lab="seed MRR@10", d=100 * (rows[(st_, e, "q1s")]["mrr"] - rows[(st_, e, "alone")]["mrr"]),
                          ao=sum(x > 0 for x in rd), do=sum(x < 0 for x in rd), test=f"Wilcoxon ({sum(x != 0 for x in rd)} of {len(labq)})",
                          p=float(wilcoxon(rd).pvalue) if any(rd) else 1.0))
    order = sorted(range(len(T)), key=lambda i: T[i]["p"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(T) - rank) * T[i]["p"]))
        T[i]["holm"] = run
    STN = {"B": "Setting B (confounded by mxbai+BM25 mining)", "open": "Open retrieval (main setting)"}
    L = ["## Results (EXPLORATORY)", "",
         f"Scoring: `code/tools/embedders_answers.py` at commit `{commit}`. Run commits: " + ", ".join(sorted(set(info.values()))) +
         f" (B_mxbai_* = reused post-fix ctxfix runs). All runs PYTHONHASHSEED 0, KG2RAG mode, context-window fix. Holm over all {len(T)} tests.", "",
         "### Final table", "",
         "Seed metrics over the answer-bearing questions (Setting B doc-level, open containment labels); Hit@1 descriptive only. "
         "Paired ROUGE-2 = both arms of an embedder over the questions where both have a justification (n).", "",
         "| Setting | Embedder | Arm | seed Hit@1 | seed Hit@5 | seed Hit@10 | seed MRR@10 | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2 paired (n) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st_ in ("open", "B"):
        for e in ES:
            for arm in ARMS:
                r = rows[(st_, e, arm)]
                L.append(f"| {STN[st_].split(' (')[0] if (e, arm) == (ES[0], 'alone') else ''} | {ENAME[e] if arm == 'alone' else ''} | {ANAME[arm]} | "
                         f"{r['h1']:.3f} | {r['h5']:.3f} | {r['h10']:.3f} | {r['mrr']:.3f} | {r['s']:.3f} | {r['n']:.3f} | {r['l']:.3f} | {r['r']:.3f} ({r['nr']}) |")
    L.append("")
    for st_ in ("open", "B"):
        L += [f"### {STN[st_]}: E+Q1-SPLADE RRF vs E alone", "",
              "Δ in points (MRR ×100). arm-only / E-only = discordant questions (McNemar) or questions where the hybrid / E alone is higher (Wilcoxon).", "",
              "| Embedder | Metric | Δ | hybrid-only / E-only | test | p | Holm p (56) |", "|---|---|---|---|---|---|---|"]
        for e in ES:
            for t in [t for t in T if t["st"] == st_ and t["e"] == e]:
                L.append(f"| {ENAME[e] if t['lab'] == 'strict SAcc' else ''} | {'**strict SAcc (primary)**' if t['lab'] == 'strict SAcc' else t['lab']} | "
                         f"{t['d']:+.1f} | {t['ao']} / {t['do']} | {t['test']} | {t['p']:.3f} | {t['holm']:.3f} |")
        L.append("")
    L += ["### Conditional analysis (answer-bearing chunk in the FINAL reader context)", "",
          "(a) only the hybrid's final context has one; (b) only E alone's; (c) both; (d) neither. Strict SAcc / LAcc per arm.", "",
          "| Setting | Embedder | Group | n | E alone strict | hybrid strict | E alone LAcc | hybrid LAcc | strict hybrid-only / E-only |",
          "|---|---|---|---|---|---|---|---|---|"]
    for st_ in ("open", "B"):
        for e in ES:
            d, m = R[f"{st_}_{e}_alone"], R[f"{st_}_{e}_q1s"]
            fd = {q: ab_final(st_, q, d[q]["sp"]) for q in qids}
            fm = {q: ab_final(st_, q, m[q]["sp"]) for q in qids}
            G = {"(a) hybrid only": [q for q in qids if fm[q] and not fd[q]], "(b) E only": [q for q in qids if fd[q] and not fm[q]],
                 "(c) both": [q for q in qids if fd[q] and fm[q]], "(d) neither": [q for q in qids if not fd[q] and not fm[q]]}
            for gname, qs in G.items():
                f = lambda x, k: (f"{sum(x[q][k] for q in qs) / len(qs):.3f}" if qs else "–")
                ao = sum(m[q]["s"] and not d[q]["s"] for q in qs); do = sum(d[q]["s"] and not m[q]["s"] for q in qs)
                L.append(f"| {st_ if (e, gname) == (ES[0], '(a) hybrid only') else ''} | {ENAME[e] if gname.startswith('(a)') else ''} | {gname} | {len(qs)} | "
                         f"{f(d, 's')} | {f(m, 's')} | {f(d, 'l')} | {f(m, 'l')} | {ao} / {do} |")
    L.append("")
    json.dump(dict(meta=dict(commit=commit, run_commits=info), rows={"|".join(k): v for k, v in rows.items()}, tests=T,
                   perq={k: {q: {kk: vv for kk, vv in x.items() if kk != "sp"} for q, x in v.items()} for k, v in R.items()}), open(out, "x"))
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("seeds", "extract_gold", "coverage", "answers", "score"), required=True)
    p.add_argument("--run")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    commit = git_commit()
    dev = json.load(open("../data/bioasq/dev_200.json"))
    stage(f"embedders_answers stage={a.stage} run={a.run} commit={commit}")
    {"seeds": stage_seeds, "extract_gold": stage_extract_gold, "coverage": stage_coverage,
     "answers": stage_answers, "score": stage_score}[a.stage](a, dev, commit)


if __name__ == "__main__":
    main()
