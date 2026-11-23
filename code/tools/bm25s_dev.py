"""MiniLM + bm25s RRF, exploratory dev run (KG2RAG mode, PYTHONHASHSEED 0, context-window fix, frozen reader). Dev only
(dev_200.json; never reads test_1400.json). Uses the new lexical option retrievers.py lexical="bm25s" (default rank_bm25
unchanged). From code/ (vllm_test env):
    python tools/bm25s_dev.py --stage seeds          # GPU encoder, no vLLM: checks, seeds, open pool, KG status
    [driver: preprocess/extract_kg_bioasq_kg64.py (ce5ca3b) on the rag-mini passages to extract]
    python tools/bm25s_dev.py --stage extract_gold
    python tools/bm25s_dev.py --stage coverage
    PYTHONHASHSEED=0 python tools/bm25s_dev.py --stage answers --run {B,open}_minilm_bm25s
    python tools/bm25s_dev.py --stage score
Setting B seeds: the pipeline's own RRFRetriever(lexical="bm25s") with Settings.embed_model = MiniLM (loader as Phase 2).
Open: MiniLM over the cached corpus embeddings, bm25s (BM25sScorer) over the 46,242 passages, RRF k = 60 over min-ranks,
ranked_top tie-break; pool = MiniLM top-20 then the MiniLM+bm25s top-20 passages not in it; seeds = MiniLM+bm25s top-10.
Checks before anything is written: default path (rank_bm25) reproduces the Phase 2 MiniLM+rank_bm25 Setting B seeds
(ids and scores) and the Phase 1 lists; bm25s alone (open) = floor-zeroed rank_bm25 top-10 200/200 and the bm25s_check
aggregates. KG-64: hard -> base -> extract_subkgs_open -> open2 -> open3, missing passages as NEW files only.
"""
import argparse
import copy
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402
from open_kg_dev import KGFolder, lookup, md5_12, node_of, raw_keys  # noqa: E402
import embedders_answers as EA  # noqa: E402
import embedders_extra as EX  # noqa: E402

M = EA.M
A = EA.A
RD = f"{A}/bm25s"
REP = f"{RD}/bm25s_dev.md"
OPEN, LEX = EA.OPEN, EA.LEX
HARD_KG, BASE_KG, OPEN_DIRS = EA.HARD_KG, EA.BASE_KG, EX.OPEN_DIRS
RUNS = ("open_minilm_bm25s", "B_minilm_bm25s")
RULE = '"Decision rule for the test run: use bm25s instead of rank_bm25 in MiniLM+BM25 only if MiniLM+bm25s has strict SAcc'


def stage(msg):
    print(f"[{time.strftime('%F %T')}] [PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'unset')}] {msg}", flush=True)


def git_commit():
    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--").returncode:
        sys.exit("commit all changes (tool and pipeline option) before producing results")
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def run_path(name):
    if name in RUNS:
        return f"{RD}/{name}_h0.json"
    return EX.run_path(name)


# ------------------------------------------------------------------ seeds
def stage_seeds(a, dev, commit):
    from llama_index.core import Settings, VectorStoreIndex
    import kg_rag_distractor as K
    from embedders_dev import EMB, HFEnc
    from lexical_dev import minrank
    from open_step0 import load_corpus, ranked_top
    from retrievers import BM25sScorer, build_retriever, tokenize

    out = f"{RD}/seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    if RULE not in open(REP).read():
        sys.exit("the decision rule must be at the top of the report")
    qids = [str(q["id"]) for q in dev]
    P1 = json.load(open(f"{A}/embedders_seeds.json"))
    P1l, P1m = P1["lists"], P1["perq"]
    XS = json.load(open(f"{A}/answers/seeds_extra.json"))
    lookup_hf, all_ids = K.load_ragmini_corpus()
    dist = json.load(open("../data/bioasq/distractors_hard15.json"))
    enc = HFEnc(EMB["minilm"], 64)
    Settings.embed_model = enc.m
    Qe = enc.q([q["body"] for q in dev])
    abd = {str(q["id"]): E.answer_bearing_docs(q) for q in dev}
    doc_list = lambda cids: list(dict.fromkeys(c.split("##")[0] for c in cids))
    chk, sB, lexB = {"B_default_rrf_vs_extra_seeds": 0, "B_default_rrf_vs_P1": 0, "B_rank_bm25_alone_vs_P1": 0}, {}, {"rank_bm25": {}, "bm25s": {}}
    for q in dev:
        qid = str(q["id"])
        _, dc, _, _ = K.build_chunks(K.bioasq_candidates(q, lookup_hf, all_ids, 15, saved=dist), {})
        idx = VectorStoreIndex(dc, show_progress=False)
        dflt = [[n.node.id_, float(n.score)] for n in build_retriever("rrf", idx, dc, 10, qid=q["id"]).retrieve(q["body"])]
        chk["B_default_rrf_vs_extra_seeds"] += dflt == XS["seedsB"]["minilm"]["bm25"][qid]
        chk["B_default_rrf_vs_P1"] += [c for c, _ in dflt] == P1l["B"]["minilm_bm25"][qid]
        sB[qid] = [[n.node.id_, float(n.score)] for n in build_retriever("rrf", idx, dc, 10, qid=q["id"], lexical="bm25s").retrieve(q["body"])]
        for lx in ("rank_bm25", "bm25s"):
            lexB[lx][qid] = [n.node.id_ for n in build_retriever("bm25", idx, dc, 10, qid=q["id"], lexical=lx).retrieve(q["body"])]
        chk["B_rank_bm25_alone_vs_P1"] += lexB["rank_bm25"][qid] == P1l["B"]["lex_bm25"][qid]
    stage(f"Setting B: {chk}")

    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    ids = [c["id"] for c in corpus]
    toks = [tokenize(c["text"]) for c in corpus]
    bs = BM25sScorer(toks)
    rb = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    rb0 = copy.deepcopy(rb)
    floor = rb.epsilon * rb.average_idf
    for w, v in list(rb0.idf.items()):
        if abs(v - floor) < 1e-12:
            rb0.idf[w] = 0.0
    labels = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
    Pe = np.load(f"{A}/cache/open_minilm.npy")
    sO, poolO, lexO = {}, {}, {"rank_bm25": {}, "bm25s": {}}
    chk.update(open_bm25s_alone_vs_floor_zeroed_rank_bm25=0, open_rank_bm25_alone_vs_P1=0, open_minilm_alone_vs_P1=0)
    for j, q in enumerate(dev):
        qid = str(q["id"])
        qt = tokenize(q["body"])
        sbs = np.asarray(bs.get_scores(qt), dtype=np.float64)
        lexO["bm25s"][qid] = ranked_top(sbs, ids, qid, 10)
        lexO["rank_bm25"][qid] = ranked_top(rb.get_scores(qt), ids, qid, 10)
        chk["open_bm25s_alone_vs_floor_zeroed_rank_bm25"] += lexO["bm25s"][qid] == ranked_top(rb0.get_scores(qt), ids, qid, 10)
        chk["open_rank_bm25_alone_vs_P1"] += [ids[i] for i in lexO["rank_bm25"][qid]] == P1l["open"]["lex_bm25"][qid]
        dO = Pe @ Qe[j]
        D = ranked_top(dO, ids, qid, 20)
        chk["open_minilm_alone_vs_P1"] += [ids[i] for i in D[:10]] == P1l["open"]["minilm_alone"][qid]
        fuse = 1.0 / (60 + minrank(dO)) + 1.0 / (60 + minrank(sbs))
        H = ranked_top(fuse, ids, qid, 20)
        poolO[qid] = [ids[i] for i in D + [i for i in H if i not in set(D)]]
        sO[qid] = [[ids[i], float(fuse[i])] for i in H[:10]]
    lab = [q for q in qids if labels[q]["containment_ab"]]
    abO = {q: set(labels[q]["containment_ab"]) for q in qids}
    hitO = lambda T: sum(any(i in abO[q] for i in T[q]) for q in lab) / len(lab)
    ov = dict(identical_ordered=sum(lexO["bm25s"][q] == lexO["rank_bm25"][q] for q in qids),
              identical_set=sum(set(lexO["bm25s"][q]) == set(lexO["rank_bm25"][q]) for q in qids),
              jaccard=float(np.mean([len(set(lexO["bm25s"][q]) & set(lexO["rank_bm25"][q])) / len(set(lexO["bm25s"][q]) | set(lexO["rank_bm25"][q])) for q in qids])))
    labB = [q for q in qids if abd[q]]
    hitB = lambda T: sum(E.hit_rate_at_k(doc_list(T[q][:10]), abd[q], 10) for q in labB) / len(labB)
    bm25_alone = {"B": {lx: hitB(lexB[lx]) for lx in lexB}, "open": {lx: hitO(lexO[lx]) for lx in lexO}}
    check_agg = dict(hit10_open_bm25s=round(bm25_alone["open"]["bm25s"], 3) == 0.822, identical_ordered=ov["identical_ordered"] == 14,
                     identical_set=ov["identical_set"] == 20, jaccard=round(ov["jaccard"], 4) == 0.5882)
    stage(f"open: {chk}; bm25s vs rank_bm25 top-10 {ov}; bm25s_check aggregates reproduced: {check_agg}; BM25-alone Hit@10 {bm25_alone}")
    if any(v != 200 for v in chk.values()) or not all(check_agg.values()):
        sys.exit("checks failed; stopping before anything is written")
    # seed metrics of the new arm
    seedm = {"B": {}, "open": {}}
    for q in labB:
        seedm["B"][q] = dict(hit={str(k): E.hit_rate_at_k(doc_list([c for c, _ in sB[q]][:k]), abd[q], k) for k in (1, 5, 10)},
                             rr=E.retrieval_mrr(doc_list([c for c, _ in sB[q]]), abd[q]))
    pos = {c: i for i, c in enumerate(ids)}
    for q in lab:
        top = [pos[c] for c, _ in sO[q]]
        seedm["open"][q] = dict(hit={str(k): int(any(i in abO[q] for i in top[:k])) for k in (1, 5, 10)},
                                rr=next((1.0 / r for r, i in enumerate(top, 1) if i in abO[q]), 0.0))
    # KG-64 status of the open pool
    by_id = {c["id"]: c for c in corpus}
    raw = raw_keys(dev)
    devkeys = set(raw) | {k for v in raw.values() for k in v}
    folders = [("hard", KGFolder(HARD_KG)), ("base", KGFolder(BASE_KG))] + [(d, KGFolder(d)) for d in OPEN_DIRS if os.path.isdir(d)]
    status, todo_r, todo_g = {}, [], []
    for cid in sorted({c for p in poolO.values() for c in p}):
        c = by_id[cid]
        dk, _ = node_of(c)
        hit, src = None, "todo"
        for name, f in folders:
            hit = lookup(c, dk, f, raw)
            if hit is not None:
                src = name
                break
        kd = None
        if hit is None:
            if c["source"] == "ragmini":
                if os.path.exists(f"{OPEN_DIRS[0]}/{dk}.json"):
                    sys.exit(f"rag-mini {cid}: file exists but has no record; stopping")
                todo_r.append(cid)
                kd = OPEN_DIRS[0]
            else:
                kd = next((d for d in OPEN_DIRS if not os.path.exists(f"{d}/{dk}.json")), None)
                if kd is None:
                    sys.exit(f"gold {cid}: a file for {dk} exists in every open folder; stopping")
                todo_g.append(dict(corpus_id=cid, doc_key=dk, chunk_key=md5_12(c["text"]), text=c["text"], dev_gold=cid[5:] in devkeys, kg_dir=kd))
        status[cid] = dict(src=src, doc_key=dk, key=hit[0] if hit else None, n_trip=len(hit[1]) if hit else None, **({"kg_dir": kd} if kd else {}))
    rid = lambda cid: int(cid.split("_", 1)[1])
    ws_bad = sum(lookup_hf[rid(c)].strip() != by_id[c]["text"] for c in todo_r)
    if ws_bad:
        sys.exit("rag-mini text mismatch; stopping")
    meta = dict(commit=commit, checks=chk, bm25s_vs_rank_bm25_open=ov, bm25s_check_aggregates=check_agg, bm25_alone_hit10=bm25_alone,
                todo_ragmini=len(todo_r), todo_gold=len(todo_g), todo_gold_dev=sum(g["dev_gold"] for g in todo_g),
                todo_gold_by_dir={d: sum(g["kg_dir"] == d for g in todo_g) for d in OPEN_DIRS},
                src_counts={s: sum(v["src"] == s for v in status.values()) for s in {v["src"] for v in status.values()}},
                mean_pool=float(np.mean([len(p) for p in poolO.values()])))
    stage("seeds: " + json.dumps(meta))
    json.dump({str(dev[0]["id"]): [rid(c) for c in todo_r]}, open(f"{RD}/extract_ragmini_distractors.json", "x"))
    json.dump(todo_g, open(f"{RD}/extract_gold_todo.json", "x"))
    json.dump(dict(meta=meta, seedsB=sB, seedsO=sO, poolO=poolO, status=status, seedm=seedm), open(out, "x"))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ extract_gold
def stage_extract_gold(a, dev, commit):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from llama_index.llms.openai_like import OpenAILike
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))
    from extract_kg_bioasq_kg64 import extract_triplets, load_existing  # unchanged (ce5ca3b)

    todo = json.load(open(f"{RD}/extract_gold_todo.json"))
    new_files = sorted({f"{g['kg_dir']}/{g['doc_key']}.json" for g in todo})
    rec = f"{RD}/extract_gold_newfiles.json"
    if not os.path.exists(rec):
        pre = [f for f in new_files if os.path.exists(f)]
        if pre:
            sys.exit(f"{len(pre)} target doc files already exist ({pre[:3]}); refusing (new files only)")
        for d in sorted({g["kg_dir"] for g in todo}):
            os.makedirs(d, exist_ok=True)
        json.dump(new_files, open(rec, "x"))
    else:
        assert json.load(open(rec)) == new_files
    todo = [g for g in todo if g["chunk_key"] not in load_existing(g["kg_dir"], g["doc_key"])]
    stage(f"gold passages to extract: {len(todo)}")
    llm = OpenAILike(model="meta-llama/Llama-3.1-8B-Instruct", api_base="http://127.0.0.1:8000/v1", api_key="dummy",
                     is_chat_model=True, request_timeout=120, temperature=0.0, max_tokens=64)
    done = empty = failed = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(extract_triplets, llm, g["text"]): g for g in todo}
        for fut in as_completed(futs):
            g = futs[fut]
            try:
                trip = fut.result()
            except Exception as err:  # noqa: BLE001
                failed += 1
                stage(f"Failed {g['doc_key']}/{g['chunk_key']}: {err}")
                continue
            empty += not trip
            cur = load_existing(g["kg_dir"], g["doc_key"])
            cur[g["chunk_key"]] = trip
            with open(f"{g['kg_dir']}/{g['doc_key']}.json", "w") as f:
                json.dump(cur, f)
            done += 1
    stage(f"gold: extracted {done}, no triplets {empty}, failed {failed}")


# ------------------------------------------------------------------ coverage
def stage_coverage(a, dev, commit):
    from open_step0 import load_corpus
    import kg_rag_distractor as K
    P = json.load(open(f"{RD}/seeds.json"))
    out = f"{RD}/open_kg.json"
    if os.path.exists(out) or "## Checks and coverage" in open(REP).read():
        sys.exit("coverage already done; refusing")
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    by_id = {c["id"]: c for c in corpus}
    raw = raw_keys(dev)
    F = {"hard": KGFolder(HARD_KG), "base": KGFolder(BASE_KG), **{d: KGFolder(d) for d in OPEN_DIRS}}
    st, kg, missing, new = P["status"], {}, [], {"ragmini": [0, 0], "gold": [0, 0]}
    for cid, s in st.items():
        if s["src"] == "todo":
            hit = lookup(by_id[cid], s["doc_key"], F[s["kg_dir"]], raw)
            if hit is None:
                missing.append(cid)
                continue
            new[by_id[cid]["source"]][0] += 1
            new[by_id[cid]["source"]][1] += not hit[1]
            s.update(src="new:" + os.path.basename(s["kg_dir"]), key=hit[0], n_trip=len(hit[1]))
            trip = hit[1]
        else:
            trip = F[s["src"]].get(s["doc_key"])[s["key"]]
        kg.setdefault(s["doc_key"], {})[cid] = trip
    if missing:
        sys.exit(f"{len(missing)} pool passages have no extraction record")
    hardkg = K.read_kg(HARD_KG)
    qids = [str(q["id"]) for q in dev]
    has = lambda cid: bool(st[cid]["n_trip"])
    before = lambda cid: not st[cid]["src"].startswith("new:") and bool(st[cid]["n_trip"])
    m = P["meta"]
    mean = lambda xs: float(np.mean(xs))
    so, po = P["seedsO"], P["poolO"]
    bh = m["bm25_alone_hit10"]
    L = ["## Checks and coverage (before the answer runs)", "",
         f"Code: `code/tools/bm25s_dev.py` at commit `{commit}` (branch feat/bm25s; `retrievers.py` lexical option in the same commit).", "",
         "### Checks", "",
         f"- Default path unchanged (rank_bm25): Setting B MiniLM+rank_bm25 RRF seeds through the modified `build_retriever` = the Phase 2 "
         f"extra-arm seeds (ids and scores) {m['checks']['B_default_rrf_vs_extra_seeds']}/200, = Phase 1 lists {m['checks']['B_default_rrf_vs_P1']}/200; "
         f"rank_bm25 alone = Phase 1 lists: Setting B {m['checks']['B_rank_bm25_alone_vs_P1']}/200, open {m['checks']['open_rank_bm25_alone_vs_P1']}/200; "
         f"MiniLM alone (open) = Phase 1 {m['checks']['open_minilm_alone_vs_P1']}/200.",
         f"- bm25s alone (open) reproduces `bm25s_check.md`: top-10 = floor-zeroed rank_bm25 {m['checks']['open_bm25s_alone_vs_floor_zeroed_rank_bm25']}/200; "
         f"vs rank_bm25: identical ordered {m['bm25s_vs_rank_bm25_open']['identical_ordered']}/200, identical set {m['bm25s_vs_rank_bm25_open']['identical_set']}/200, "
         f"mean Jaccard {m['bm25s_vs_rank_bm25_open']['jaccard']:.4f}; Hit@10 {bh['open']['bm25s']:.3f} (all as in bm25s_check.md: {m['bm25s_check_aggregates']}).", "",
         "### BM25 alone, Hit@10 (answer-bearing questions)", "",
         "| Setting | rank_bm25 | bm25s robertson |", "|---|---|---|",
         f"| Setting B (per-question pool index; 145 q) | {bh['B']['rank_bm25']:.3f} | {bh['B']['bm25s']:.3f} |",
         f"| Open retrieval (46,242-passage index; 146 q) | {bh['open']['rank_bm25']:.3f} | {bh['open']['bm25s']:.3f} |", "",
         "In Setting B both libraries index only the question's ~27-passage pool, so the common-word rule is applied within the pool "
         "(bm25s: IDF 0 for terms in more than half of the pool's passages; rank_bm25: epsilon × the pool's mean IDF).", "",
         "### Open KG-64 coverage (MiniLM+bm25s RRF)", "",
         f"Pool = MiniLM top-20 ∪ MiniLM+bm25s top-20: {m['mean_pool']:.1f} passages / q. Records before: {m['src_counts']}. New (new files only): "
         f"rag-mini {new['ragmini'][0]} ({new['ragmini'][1]} empty) into `extract_subkgs_open/`; gold {new['gold'][0]} ({new['gold'][1]} empty; "
         f"{m['todo_gold_dev']} dev gold), by folder " + ", ".join(f"`{os.path.basename(d)}` {n}" for d, n in m["todo_gold_by_dir"].items()) + ".", "",
         "| Seeds | Setting B: seeds with triplets / 10 | open: seeds with triplets / 10, before → after | open: q with all 10 covered | open pool: passages with triplets / q, before → after |",
         "|---|---|---|---|---|",
         f"| MiniLM+bm25s RRF | {mean([sum(bool(hardkg.get(c.split('##')[0], {}).get(c.split('##')[1])) for c, _ in P['seedsB'][q]) for q in qids]):.2f} | "
         f"{mean([sum(before(c) for c, _ in so[q]) for q in qids]):.2f} → {mean([sum(has(c) for c, _ in so[q]) for q in qids]):.2f} | "
         f"{sum(all(has(c) for c, _ in so[q]) for q in qids)}/200 | {mean([sum(before(c) for c in po[q]) for q in qids]):.1f} → "
         f"{mean([sum(has(c) for c in po[q]) for q in qids]):.1f} (of {m['mean_pool']:.1f}) |", ""]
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

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    if a.run not in RUNS:
        sys.exit(f"unknown run {a.run}")
    path = run_path(a.run)
    if os.path.exists(path):
        stage(f"SKIP {a.run} (exists)")
        return
    if os.path.exists(path + ".partial"):
        sys.exit(f"{path}.partial exists; inspect it, then move it away")
    P = json.load(open(f"{RD}/seeds.json"))
    if a.run.startswith("B_"):
        seeds, kg, cands = P["seedsB"], K.read_kg(HARD_KG), None
    else:
        kg = json.load(open(f"{RD}/open_kg.json"))["kg"]
        corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
        by_id = {c["id"]: c for c in corpus}
        cands = {q: [(*node_of(by_id[c]), by_id[c]["text"]) for c in p] for q, p in P["poolO"].items()}
        seeds = {q: [["##".join(node_of(by_id[c])), s] for c, s in v] for q, v in P["seedsO"].items()}

    class FixedSeeds(BaseRetriever):
        def __init__(self, doc_chunks, items):
            by = {n.id_: n for n in dedup_chunks(doc_chunks)}
            self.items = [(by[i], s) for i, s in items]
            super().__init__()

        def _retrieve(self, query_bundle):
            return [NodeWithScore(node=n, score=float(s)) for n, s in self.items]

    args = SimpleNamespace(llm_model=a.llm_model, llm_api_base=a.llm_api_base, llm_timeout=200, max_tokens=256,
                           embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cuda", retriever="rrf", lexical="bm25s", top_k=10,
                           alpha=0.5, rrf_k=60, use_tpt=False, no_kg=False, expansion="entity+siblings",
                           n_distractors=15, checkpoint_every=20, result_path=path, rerank_batch_size=8)
    stage(f"START {a.run} RERANK_BS=8 -> {path}")
    K.init_models(args)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = json.load(open("../data/bioasq/distractors_hard15.json"))
    if cands is not None:
        K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    K.build_retriever = lambda name_, index, doc_chunks, top_k, *, qid, **kw: FixedSeeds(doc_chunks, seeds[str(qid)])
    t0 = time.time()
    pred = K.predict(args, dev, kg, reranker, lookup_hf, all_ids)
    pred["meta"] = dict(pythonhashseed=0, run=a.run, commit=commit, rerank_bs=8, lexical="bm25s", exploratory=True)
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
    from open_step0 import load_corpus
    rep = open(REP).read()
    if "## Checks and coverage" not in rep or "## Results" in rep:
        sys.exit("coverage must be present and results absent")
    out = f"{RD}/perq.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    P1 = json.load(open(f"{A}/embedders_seeds.json"))["perq"]
    S = json.load(open(f"{RD}/seeds.json"))
    labels = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    pos = {c["id"]: i for i, c in enumerate(corpus)}
    ARMS = [("mxbai_alone", "mxbai alone"), ("minilm_alone", "MiniLM alone"), ("minilm_bm25", "MiniLM+rank_bm25 RRF"), ("minilm_bm25s", "MiniLM+bm25s RRF")]

    def per_q(path):
        pred = json.load(open(path))
        if pred.get("meta", {}).get("pythonhashseed") != 0:
            sys.exit(f"{path}: not PYTHONHASHSEED 0")
        o = {}
        for q in qids:
            ents, just = E.parse_response(pred["answer"][q])
            s_, l_, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            r = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            o[q] = dict(s=s_, n=sacc_normalised(ents, gold[q]["exact_answer"]), l=l_, r=r, sp=["##".join(x) for x in pred["sp"][q]])
        return o, pred.get("meta", {}).get("commit")

    def seedm(st_, arm):
        return S["seedm"][st_] if arm == "minilm_bm25s" else P1[st_][arm]

    def mcn(d, m):
        ao = sum(m[q] and not d[q] for q in d)
        do = sum(d[q] and not m[q] for q in d)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)

    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    R, RC = {}, {}
    for st_ in ("open", "B"):
        for arm, _ in ARMS:
            R[(st_, arm)], RC[(st_, arm)] = per_q(run_path(f"{st_}_{arm}"))
    L = ["## Results (EXPLORATORY)", "",
         f"Scoring: `code/tools/bm25s_dev.py` at commit `{commit}`. Run commits: " + ", ".join(f"{s}_{a} {c}" for (s, a), c in RC.items()) +
         ". All PYTHONHASHSEED 0, KG2RAG mode, context-window fix. Seed metrics over the answer-bearing questions (Setting B doc-level, "
         "145 q; open containment, 146 q). Paired ROUGE-2 = all four rows of a setting over the questions where all four have a justification.", "",
         "### Final table", "",
         "| Setting | Run | seed Hit@1 | seed Hit@5 | seed Hit@10 | seed MRR@10 | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2 paired (n) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    strict = {}
    for st_ in ("open", "B"):
        common = [q for q in qids if all(R[(st_, a_)][q]["r"] is not None for a_, _ in ARMS)]
        for arm, nm in ARMS:
            sm, x = seedm(st_, arm), R[(st_, arm)]
            strict[(st_, arm)] = mean([x[q]["s"] for q in qids])
            L.append(f"| {'Open retrieval' if st_ == 'open' else 'Setting B'} | {nm} | {mean([sm[q]['hit']['1'] for q in sm]):.3f} | "
                     f"{mean([sm[q]['hit']['5'] for q in sm]):.3f} | {mean([sm[q]['hit']['10'] for q in sm]):.3f} | {mean([sm[q]['rr'] for q in sm]):.3f} | "
                     f"{strict[(st_, arm)]:.3f} | {mean([x[q]['n'] for q in qids]):.3f} | {mean([x[q]['l'] for q in qids]):.3f} | "
                     f"{mean([x[q]['r'] for q in common]):.3f} ({len(common)}) |")
    L.append("")
    T = []
    for st_ in ("open", "B"):
        m = R[(st_, "minilm_bm25s")]
        sm = seedm(st_, "minilm_bm25s")
        for base, bname in (("minilm_alone", "MiniLM alone"), ("minilm_bm25", "MiniLM+rank_bm25 RRF"), ("mxbai_alone", "mxbai alone")):
            d, sb = R[(st_, base)], seedm(st_, base)
            for key, lab in (("s", "strict SAcc"), ("n", "normalised SAcc"), ("l", "LAcc")):
                ao, do, p = mcn({q: d[q][key] for q in qids}, {q: m[q][key] for q in qids})
                T.append(dict(st=st_, vs=bname, lab=lab, d=100 * (mean([m[q][key] for q in qids]) - mean([d[q][key] for q in qids])), ao=ao, do=do, test="McNemar (200)", p=p))
            both = [q for q in qids if d[q]["r"] is not None and m[q]["r"] is not None]
            diff = [m[q]["r"] - d[q]["r"] for q in both]
            T.append(dict(st=st_, vs=bname, lab="ROUGE-2 (paired)", d=100 * mean(diff), ao=sum(x > 0 for x in diff), do=sum(x < 0 for x in diff),
                          test=f"Wilcoxon ({len(both)})", p=float(wilcoxon(diff).pvalue) if any(diff) else 1.0))
            labq = list(sm)
            for k, lab in (("5", "seed Hit@5"), ("10", "seed Hit@10")):
                ao, do, p = mcn({q: sb[q]["hit"][k] for q in labq}, {q: sm[q]["hit"][k] for q in labq})
                T.append(dict(st=st_, vs=bname, lab=lab, d=100 * (mean([sm[q]["hit"][k] for q in labq]) - mean([sb[q]["hit"][k] for q in labq])), ao=ao, do=do,
                              test=f"McNemar ({len(labq)})", p=p))
            rd = [sm[q]["rr"] - sb[q]["rr"] for q in labq]
            T.append(dict(st=st_, vs=bname, lab="seed MRR@10", d=100 * mean(rd), ao=sum(x > 0 for x in rd), do=sum(x < 0 for x in rd),
                          test=f"Wilcoxon ({sum(x != 0 for x in rd)} of {len(labq)})", p=float(wilcoxon(rd).pvalue) if any(rd) else 1.0))
    order = sorted(range(len(T)), key=lambda i: T[i]["p"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(T) - rank) * T[i]["p"]))
        T[i]["holm"] = run
    L += [f"### MiniLM+bm25s RRF vs MiniLM alone, vs MiniLM+rank_bm25 RRF, vs mxbai alone (Holm within these {len(T)} tests; own family)", "",
          "Δ = MiniLM+bm25s − comparison, points (MRR ×100). bm25s-only / other-only = discordant questions (McNemar) or questions where it is higher (Wilcoxon).", "",
          "| Setting | vs | Metric | Δ | bm25s-only / other-only | test | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for t in T:
        L.append(f"| {t['st']} | {t['vs']} | {t['lab']} | {t['d']:+.1f} | {t['ao']} / {t['do']} | {t['test']} | {t['p']:.3f} | {t['holm']:.3f} |")
    L.append("")

    def abf(st_, q, sp):
        if st_ == "B":
            return bool(set(sp) & ab_chunks(gold[q]))
        abl = set(labels[q]["containment_ab"])
        return any(pos[c.split("##")[1]] in abl for c in sp)
    L += ["### Conditional analysis: MiniLM+bm25s RRF vs MiniLM alone (answer-bearing chunk in the FINAL reader context)", "",
          "(a) only MiniLM+bm25s's final context has one; (b) only MiniLM alone's; (c) both; (d) neither.", "",
          "| Setting | Group | n | MiniLM alone strict | MiniLM+bm25s strict | MiniLM alone LAcc | MiniLM+bm25s LAcc | strict bm25s-only / alone-only |",
          "|---|---|---|---|---|---|---|---|"]
    for st_ in ("open", "B"):
        d, m = R[(st_, "minilm_alone")], R[(st_, "minilm_bm25s")]
        fd, fm = {q: abf(st_, q, d[q]["sp"]) for q in qids}, {q: abf(st_, q, m[q]["sp"]) for q in qids}
        G = {"(a) bm25s only": [q for q in qids if fm[q] and not fd[q]], "(b) alone only": [q for q in qids if fd[q] and not fm[q]],
             "(c) both": [q for q in qids if fd[q] and fm[q]], "(d) neither": [q for q in qids if not fd[q] and not fm[q]]}
        for g, qs in G.items():
            f = lambda x, k: f"{sum(x[q][k] for q in qs) / len(qs):.3f}" if qs else "–"
            L.append(f"| {st_} | {g} | {len(qs)} | {f(d, 's')} | {f(m, 's')} | {f(d, 'l')} | {f(m, 'l')} | "
                     f"{sum(m[q]['s'] and not d[q]['s'] for q in qs)} / {sum(d[q]['s'] and not m[q]['s'] for q in qs)} |")
    ok = {st_: strict[(st_, "minilm_bm25s")] >= strict[(st_, "minilm_bm25")] for st_ in ("open", "B")}
    L += ["", "### Decision rule outcome", "",
          f"MiniLM+bm25s vs MiniLM+rank_bm25 strict SAcc: open {strict[('open', 'minilm_bm25s')]:.3f} vs {strict[('open', 'minilm_bm25')]:.3f} "
          f"({'≥' if ok['open'] else '<'}); Setting B {strict[('B', 'minilm_bm25s')]:.3f} vs {strict[('B', 'minilm_bm25')]:.3f} ({'≥' if ok['B'] else '<'}). "
          f"**{'Use bm25s' if all(ok.values()) else 'Keep rank_bm25'}** in MiniLM+BM25 for the test run (the rule requires ≥ in both settings).", ""]
    json.dump(dict(meta=dict(commit=commit, decision="bm25s" if all(ok.values()) else "rank_bm25", strict={f"{a}|{b}": v for (a, b), v in strict.items()}),
                   tests=T, perq={f"{a}|{b}": {q: {k: v for k, v in x.items() if k != "sp"} for q, x in R[(a, b)].items()} for a, b in R}), open(out, "x"))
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
    stage(f"bm25s_dev stage={a.stage} run={a.run} commit={commit}")
    {"seeds": stage_seeds, "extract_gold": stage_extract_gold, "coverage": stage_coverage, "answers": stage_answers, "score": stage_score}[a.stage](a, dev, commit)


if __name__ == "__main__":
    main()
