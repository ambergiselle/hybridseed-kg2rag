"""Weak-embedder condition, EXTRA arms (EXPLORATORY): MiniLM+BM25 RRF, MiniLM+S1 SPLADE RRF, bge-small+BM25 RRF,
bge-small+S1 SPLADE RRF, Setting B and open retrieval; KG2RAG mode, PYTHONHASHSEED 0, context-window fix (e063e00), frozen
reader. Plus the cost table. Dev only (dev_200.json; never reads test_1400.json). From code/ (vllm_test env):
    python tools/embedders_extra.py --stage cost       # GPU free (no vLLM): parameters, dims, index size, encode times, latency
    python tools/embedders_extra.py --stage seeds      # GPU encoders, no vLLM: seeds, open pools, KG status
    [driver: preprocess/extract_kg_bioasq_kg64.py (ce5ca3b, unchanged) on the rag-mini passages to extract]
    python tools/embedders_extra.py --stage extract_gold
    python tools/embedders_extra.py --stage coverage
    PYTHONHASHSEED=0 python tools/embedders_extra.py --stage answers --run NAME     # NAME = <B|open>_<minilm|bgesmall>_<bm25|s1>
    python tools/embedders_extra.py --stage score      # combined tables (with the 16 runs of embedders_answers.py)
Seeds = Phase 1 lists (embedders_seeds.json, checked 200/200) with the pipeline retrievers' scores: Setting B via the
pipeline's own objects with Settings.embed_model = E (E+BM25 = retrievers.RRFRetriever = build_retriever("rrf"); E+S1 =
the pipeline RRFRetriever with the S1 SPLADE pool scores as lexical side, as q1splade_full_dev.Q1sRRF); open: pool per arm
= E top-20 then the arm's top-20 not in it, seeds = the arm's top-10 with the corpus-level RRF sums. KG-64: Setting B =
extract_subkgs_hard; open = hard -> base -> extract_subkgs_open -> extract_subkgs_open2 -> (new) extract_subkgs_open3;
missing passages are extracted as NEW files only (rag-mini into extract_subkgs_open via the ce5ca3b extractor; gold into
the first of open / open2 / open3 that has no file for its PMID yet). Never overwrites outputs.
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
import embedders_answers as EA  # noqa: E402  (constants, run paths of the 16 Phase 2 runs)

M, A, RD, REP, LEX, OPEN = EA.M, EA.A, EA.RD, EA.REP, EA.LEX, EA.OPEN
HARD_KG, BASE_KG = EA.HARD_KG, EA.BASE_KG
OPEN_DIRS = [f"{M}/data/bioasq/kgs/extract_subkgs_open{s}" for s in ("", "2", "3")]
XE = ("minilm", "bgesmall")
XARMS = ("bm25", "s1")
ANAME = {"alone": "E alone", "q1s": "E+Q1-SPLADE RRF", "bm25": "E+BM25 RRF (extra)", "s1": "E+S1 SPLADE RRF (extra)"}
ENAME = EA.ENAME
XRUNS = [f"{s}_{e}_{a}" for s in ("open", "B") for e in XE for a in XARMS]


def stage(msg):
    print(f"[{time.strftime('%F %T')}] [PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'unset')}] {msg}", flush=True)


def git_commit():
    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/embedders_extra.py before producing results")
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def run_path(name):
    return f"{RD}/{name}_h0.json" if name in XRUNS else EA.run_path(name)


# ------------------------------------------------------------------ cost
def stage_cost(a, dev, commit):
    import torch
    import scipy.sparse as sp
    import pickle
    from embedders_dev import EMB, HFEnc, MedCPT
    from lexical_dev import minrank
    from lexical_phase2 import Splade8
    from open_step0 import load_corpus, ranked_top
    from retrievers import tokenize

    out = f"{RD}/cost.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    ids, texts = [c["id"] for c in corpus], [c["text"] for c in corpus]
    rng = np.random.RandomState(0)
    samp = [texts[i] for i in rng.choice(len(texts), 1000, replace=False)]
    qs = [q["body"] for q in dev]
    sync = lambda dev_: torch.cuda.synchronize() if dev_ == "cuda" else None
    C = {}
    for e in ("mxbai", "minilm", "bgesmall", "medcpt"):
        row = {}
        P = np.load(f"{OPEN}/corpus_emb.npy") if e == "mxbai" else np.load(f"{A}/cache/open_{e}.npy")
        row["dim"] = int(P.shape[1])
        row["index_mb"] = P.shape[0] * P.shape[1] * 4 / 2 ** 20
        for device in ("cuda", "cpu"):
            if e == "medcpt":
                enc = MedCPT()
                if device == "cpu":  # same encoders on the CPU (MedCPT._run moves inputs to cuda)
                    enc.qm, enc.am = enc.qm.cpu(), enc.am.cpu()
                    enc._run = lambda tok, mdl, batch, **kw: _cpu_run(tok, mdl, batch, **kw)
                params = sum(p.numel() for p in enc.qm.parameters()) + sum(p.numel() for p in enc.am.parameters())
            else:
                enc = HFEnc(EMB[e], None if e == "mxbai" else 64)
                if device == "cpu":
                    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
                    enc.m = HuggingFaceEmbedding(model_name=EMB[e], device="cpu", **({} if e == "mxbai" else {"embed_batch_size": 64}))
                params = sum(p.numel() for p in enc.m._model.parameters())
            row["params_m"] = params / 1e6
            n = 1000 if device == "cuda" else 200
            enc.p(samp[:20]); sync(device)  # warm-up
            t0 = time.time(); enc.p(samp[:n]); sync(device)
            row[f"enc_{device}_per_passage_ms"] = 1000 * (time.time() - t0) / n
            row[f"enc_{device}_corpus_min_extrap"] = row[f"enc_{device}_per_passage_ms"] * len(texts) / 60000
            lat = []
            enc.q(qs[:3])
            for qq in qs:
                t0 = time.time(); enc.q([qq]); sync(device); lat.append(time.time() - t0)
            row[f"qenc_{device}_ms"] = 1000 * float(np.median(lat))
            del enc
            torch.cuda.empty_cache()
        Qv = np.random.RandomState(1).randn(P.shape[1]).astype(np.float32)
        lat = []
        for _ in range(50):
            t0 = time.time(); s = P @ Qv; ranked_top(s, ids, "x", 10); lat.append(time.time() - t0)
        row["search_cpu_ms"] = 1000 * float(np.median(lat))
        C[e] = row
        stage(f"cost {e}: {row}")
    # lexical sides and fusion (embedder-independent), per query, median over the 200 dev questions
    bm25 = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    S_open = sp.load_npz(f"{LEX}/splade_open_csr.npz")
    lexc = {}
    lat = []
    for qq in qs[:50]:
        t0 = time.time(); bm25.get_scores(tokenize(qq)); lat.append(time.time() - t0)
    lexc["bm25_cpu_ms"] = 1000 * float(np.median(lat))
    spl = Splade8()
    lat = []
    for qq in qs[:50]:
        t0 = time.time(); v = spl.encode([qq]); sync("cuda"); _ = S_open @ v[0].T; lat.append(time.time() - t0)
    lexc["splade_cuda_ms"] = 1000 * float(np.median(lat))
    mdl = spl.model.cpu()  # same SPLADE query encoding (log1p(relu) max-pool, max_length 256) on the CPU
    lat = []
    for qq in qs[:50]:
        t0 = time.time()
        with torch.no_grad():
            x = spl.tok([qq], max_length=256, truncation=True, padding=True, return_tensors="pt")
            w = (torch.log1p(torch.relu(mdl(**x).logits)) * x["attention_mask"].unsqueeze(-1)).amax(dim=1)[0].numpy()
        nz = np.nonzero(w)[0]
        _ = S_open @ sp.csr_matrix((w[nz], (np.zeros(len(nz), int), nz)), shape=(1, w.shape[0])).T
        lat.append(time.time() - t0)
    lexc["splade_cpu_ms"] = 1000 * float(np.median(lat))
    del spl, mdl
    s1, s2 = np.random.RandomState(2).rand(len(ids)), np.random.RandomState(3).rand(len(ids))
    lat = []
    for _ in range(20):
        t0 = time.time(); ranked_top(1.0 / (60 + minrank(s1)) + 1.0 / (60 + minrank(s2)), ids, "x", 20); lat.append(time.time() - t0)
    lexc["rrf_fusion_cpu_ms"] = 1000 * float(np.median(lat))
    json.dump(dict(meta=dict(commit=commit, n_passages=len(texts), torch_threads=torch.get_num_threads(),
                             gpu=torch.cuda.get_device_name(0)), embedders=C, lexical=lexc), open(out, "x"))
    stage(f"cost lexical: {lexc}; wrote {out}")


def _cpu_run(tok, mdl, batch, **kw):
    import torch
    with torch.no_grad():
        x = tok(*batch, truncation=True, padding=True, return_tensors="pt", **kw)
        return mdl(**x).last_hidden_state[:, 0, :].float().numpy()


# ------------------------------------------------------------------ seeds
def stage_seeds(a, dev, commit):
    import pickle
    import scipy.sparse as sp
    from llama_index.core import Settings, VectorStoreIndex
    import kg_rag_distractor as K
    from embedders_dev import EMB, HFEnc
    from lexical_dev import minrank
    from lexical_phase2 import Splade8
    from open_step0 import load_corpus, ranked_top
    from q1splade_full_dev import Q1sRRF
    from retrievers import RRFRetriever, dedup_chunks, tokenize

    out = f"{RD}/seeds_extra.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    qids = [str(q["id"]) for q in dev]
    P1 = json.load(open(f"{A}/embedders_seeds.json"))["lists"]
    lookup_hf, all_ids = K.load_ragmini_corpus()
    dist = json.load(open("../data/bioasq/distractors_hard15.json"))
    pools = {}
    for q in dev:
        _, dc, _, _ = K.build_chunks(K.bioasq_candidates(q, lookup_hf, all_ids, 15, saved=dist), {})
        pools[str(q["id"])] = dict(raw=list(dc), dd=dedup_chunks(dc))
    uniq = sorted({n.text for p in pools.values() for n in p["dd"]})
    row = {t: i for i, t in enumerate(uniq)}
    splade = Splade8()
    Mp = splade.encode(uniq, desc="splade pools")
    S1q = splade.encode([q["body"] for q in dev])
    del splade
    s1B = {}
    for j, q in enumerate(dev):
        dd = pools[str(q["id"])]["dd"]
        sc = np.asarray((Mp[[row[n.text] for n in dd]] @ S1q[j].T).todense()).ravel()
        s1B[str(q["id"])] = {n.id_: float(x) for n, x in zip(dd, sc)}
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    ids = [c["id"] for c in corpus]
    bm25 = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    S_open = sp.load_npz(f"{LEX}/splade_open_csr.npz")
    lexO = {str(q["id"]): dict(bm25=np.asarray(bm25.get_scores(tokenize(q["body"])), dtype=np.float64),
                               s1=np.asarray((S_open @ S1q[j].T).todense()).ravel()) for j, q in enumerate(dev)}
    seedsB, seedsO, poolsO, chk = {}, {}, {}, {}
    for e in XE:
        enc = HFEnc(EMB[e], 64)
        Settings.embed_model = enc.m
        Qe = enc.q([q["body"] for q in dev])
        sb = {arm: {} for arm in XARMS}
        for q in dev:
            qid, p = str(q["id"]), pools[str(q["id"])]
            idx = VectorStoreIndex(p["raw"], show_progress=False)
            sb["bm25"][qid] = [[n.node.id_, float(n.score)] for n in RRFRetriever(idx, p["raw"], 10, k=60, qid=q["id"]).retrieve(q["body"])]
            sb["s1"][qid] = [[n.node.id_, float(n.score)] for n in Q1sRRF(idx, p["raw"], 10, s1B[qid], k=60, qid=q["id"]).retrieve(q["body"])]
        Pe = np.load(f"{A}/cache/open_{e}.npy")
        so, po = {arm: {} for arm in XARMS}, {arm: {} for arm in XARMS}
        for j, q in enumerate(dev):
            qid = str(q["id"])
            dO = Pe @ Qe[j]
            rd = minrank(dO)
            D = ranked_top(dO, ids, qid, 20)
            for arm in XARMS:
                fuse = 1.0 / (60 + rd) + 1.0 / (60 + minrank(lexO[qid][arm]))
                H = ranked_top(fuse, ids, qid, 20)
                po[arm][qid] = [ids[i] for i in D + [i for i in H if i not in set(D)]]
                so[arm][qid] = [[ids[i], float(fuse[i])] for i in H[:10]]
        for arm in XARMS:
            chk[f"B_{e}_{arm}"] = sum([c for c, _ in sb[arm][q]] == P1["B"][f"{e}_{arm}"][q] for q in qids)
            chk[f"open_{e}_{arm}"] = sum([c for c, _ in so[arm][q]] == P1["open"][f"{e}_{arm}"][q] for q in qids)
        seedsB[e], seedsO[e], poolsO[e] = sb, so, po
        del enc
        stage(f"{e}: checks so far {chk}")
    if any(v != 200 for v in chk.values()):
        sys.exit(f"seed checks failed: {chk}")
    by_id = {c["id"]: c for c in corpus}
    raw = raw_keys(dev)
    devkeys = set(raw) | {k for v in raw.values() for k in v}
    folders = [("hard", KGFolder(HARD_KG)), ("base", KGFolder(BASE_KG))] + [(d, KGFolder(d)) for d in OPEN_DIRS if os.path.isdir(d)]
    uniqO = sorted({c for e in XE for arm in XARMS for p in poolsO[e][arm].values() for c in p})
    status, todo_r, todo_g = {}, [], []
    for cid in uniqO:
        c = by_id[cid]
        dk, _ = node_of(c)
        hit, src = None, "todo"
        for name, f in folders:
            hit = lookup(c, dk, f, raw)
            if hit is not None:
                src = name
                break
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
        status[cid] = dict(src=src, doc_key=dk, key=hit[0] if hit else None, n_trip=len(hit[1]) if hit else None,
                           **({"kg_dir": kd} if hit is None else {}))
    rid = lambda cid: int(cid.split("_", 1)[1])
    ws_bad = sum(lookup_hf[rid(c)].strip() != by_id[c]["text"] for c in todo_r)
    meta = dict(commit=commit, checks=chk, n_unique_open=len(uniqO), todo_ragmini=len(todo_r), todo_gold=len(todo_g),
                todo_gold_dev=sum(g["dev_gold"] for g in todo_g), todo_gold_by_dir={d: sum(g["kg_dir"] == d for g in todo_g) for d in OPEN_DIRS},
                ragmini_text_mismatch=ws_bad, src_counts={s: sum(v["src"] == s for v in status.values()) for s in {v["src"] for v in status.values()}},
                mean_pool={f"{e}_{arm}": float(np.mean([len(p) for p in poolsO[e][arm].values()])) for e in XE for arm in XARMS})
    stage("seeds: " + json.dumps(meta))
    if ws_bad:
        sys.exit("rag-mini text mismatch; stopping")
    json.dump({str(dev[0]["id"]): [rid(c) for c in todo_r]}, open(f"{RD}/extract_ragmini_distractors_extra.json", "x"))
    json.dump(todo_g, open(f"{RD}/extract_gold_todo_extra.json", "x"))
    json.dump(dict(meta=meta, seedsB=seedsB, seedsO=seedsO, poolsO=poolsO, status=status), open(out, "x"))
    stage(f"wrote {out}")


# ------------------------------------------------------------------ extract_gold
def stage_extract_gold(a, dev, commit):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from llama_index.llms.openai_like import OpenAILike
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))
    from extract_kg_bioasq_kg64 import extract_triplets, load_existing  # unchanged (ce5ca3b)

    todo = json.load(open(f"{RD}/extract_gold_todo_extra.json"))
    new_files = sorted({f"{g['kg_dir']}/{g['doc_key']}.json" for g in todo})
    rec = f"{RD}/extract_gold_newfiles_extra.json"
    if not os.path.exists(rec):
        pre = [f for f in new_files if os.path.exists(f)]
        if pre:
            sys.exit(f"{len(pre)} target doc files already exist ({pre[:3]}); refusing (new files only)")
        for d in sorted({g["kg_dir"] for g in todo}):
            os.makedirs(d, exist_ok=True)  # open / open2 exist; open3 is created new if needed
        json.dump(new_files, open(rec, "x"))
    else:
        assert json.load(open(rec)) == new_files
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
    stage(f"gold: extracted {done}, no triplets {empty}, failed {failed} in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ coverage
def stage_coverage(a, dev, commit):
    from open_step0 import load_corpus
    P = json.load(open(f"{RD}/seeds_extra.json"))
    out = f"{RD}/open_kg_extra.json"
    if os.path.exists(out) or "## EXTRA arms" in open(REP).read():
        sys.exit("extra coverage already done; refusing")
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
        sys.exit(f"{len(missing)} pool passages have no extraction record: {missing[:5]}")
    import kg_rag_distractor as K
    hardkg = K.read_kg(HARD_KG)
    qids = [str(q["id"]) for q in dev]
    has = lambda cid: bool(st[cid]["n_trip"])
    before = lambda cid: not st[cid]["src"].startswith("new:") and bool(st[cid]["n_trip"])
    mean = lambda xs: float(np.mean(xs))
    m = P["meta"]
    L = ["## EXTRA arms (EXPLORATORY): MiniLM / bge-small + BM25 RRF and + S1 SPLADE RRF", "",
         "Requested after the Phase 2 runs; EXPLORATORY, not part of any pre-declared bar or the 56-test family. Same settings "
         "(KG2RAG mode, PYTHONHASHSEED 0, context-window fix e063e00, frozen reader, vLLM 0.72). Open pool per arm = E top-20 ∪ "
         "that arm's top-20.", "",
         "### Open KG-64 triplet coverage, extra arms (before their answer runs)", "",
         f"Code: `code/tools/embedders_extra.py` at commit `{commit}` (branch feat/embedders-extra). Seed checks vs Phase 1: {m['checks']}. "
         f"Records before: {m['src_counts']}. New (new files only): rag-mini {new['ragmini'][0]} ({new['ragmini'][1]} empty) into "
         f"`extract_subkgs_open/`; gold {new['gold'][0]} ({new['gold'][1]} empty; {m['todo_gold_dev']} dev gold), by folder "
         + ", ".join(f"`{os.path.basename(d)}` {n}" for d, n in m["todo_gold_by_dir"].items()) + ". Every pool passage has an extraction record.", "",
         "| Embedder | Arm | Setting B: seeds with triplets / 10 | open: seeds with triplets / 10, before → after | open: q with all 10 covered | open pool: passages with triplets / q, before → after |",
         "|---|---|---|---|---|---|"]
    for e in XE:
        for arm in XARMS:
            sB = mean([sum(bool(hardkg.get(c.split("##")[0], {}).get(c.split("##")[1])) for c, _ in P["seedsB"][e][arm][q]) for q in qids])
            so, po = P["seedsO"][e][arm], P["poolsO"][e][arm]
            L.append(f"| {ENAME[e]} | {ANAME[arm]} | {sB:.2f} | {mean([sum(before(c) for c, _ in so[q]) for q in qids]):.2f} → "
                     f"{mean([sum(has(c) for c, _ in so[q]) for q in qids]):.2f} | {sum(all(has(c) for c, _ in so[q]) for q in qids)}/200 | "
                     f"{mean([sum(before(c) for c in po[q]) for q in qids]):.1f} → {mean([sum(has(c) for c in po[q]) for q in qids]):.1f} (of {m['mean_pool'][f'{e}_{arm}']:.1f}) |")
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

    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("run with PYTHONHASHSEED=0")
    if a.run not in XRUNS:
        sys.exit(f"unknown extra run {a.run}")
    setting, e, arm = a.run.split("_")
    path = run_path(a.run)
    if os.path.exists(path):
        stage(f"SKIP {a.run} (exists)")
        return
    if os.path.exists(path + ".partial"):
        sys.exit(f"{path}.partial exists; inspect it, then move it away")
    P = json.load(open(f"{RD}/seeds_extra.json"))
    if setting == "B":
        seeds, kg, cands = P["seedsB"][e][arm], K.read_kg(HARD_KG), None
    else:
        kg = json.load(open(f"{RD}/open_kg_extra.json"))["kg"]
        corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
        by_id = {c["id"]: c for c in corpus}
        nid = lambda cid: "##".join(node_of(by_id[cid]))
        cands = {q: [(*node_of(by_id[c]), by_id[c]["text"]) for c in p] for q, p in P["poolsO"][e][arm].items()}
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
    K.init_models(args)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)
    lookup_hf, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = json.load(open("../data/bioasq/distractors_hard15.json"))
    if cands is not None:
        K.get_candidates = lambda args_, sample, *_: cands[str(sample["id"])]
    K.build_retriever = lambda name_, index, doc_chunks, top_k, *, qid, **kw: FixedSeeds(doc_chunks, seeds[str(qid)])
    t0 = time.time()
    pred = K.predict(args, dev, kg, reranker, lookup_hf, all_ids)
    pred["meta"] = dict(pythonhashseed=0, run=a.run, commit=commit, rerank_bs=8, exploratory_extra=True)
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
    if "## Results (EXPLORATORY)" not in rep or "## EXTRA arms" not in rep or "### Combined final table" in rep:
        sys.exit("needs the Phase 2 results and the extra coverage section, and no combined tables yet")
    out = f"{RD}/perq_extra.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    P1 = json.load(open(f"{A}/embedders_seeds.json"))["perq"]
    labels = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    pos = {c["id"]: i for i, c in enumerate(corpus)}
    cost = json.load(open(f"{RD}/cost.json"))
    ARMS_OF = {"minilm": ("alone", "q1s", "bm25", "s1"), "bgesmall": ("alone", "q1s", "bm25", "s1"), "medcpt": ("alone", "q1s"), "mxbai": ("alone", "q1s")}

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
        return o, pred

    R, PRED = {}, {}
    for st_ in ("open", "B"):
        for e, arms in ARMS_OF.items():
            for arm in arms:
                n = f"{st_}_{e}_{arm}"
                R[n], PRED[n] = per_q(run_path(n))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    seedm = lambda st_, e, arm: P1[st_][f"{e}_{arm}"]

    def mcn(d, m):
        ao = sum(m[q] and not d[q] for q in d)
        do = sum(d[q] and not m[q] for q in d)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)

    def holm(T):
        order = sorted(range(len(T)), key=lambda i: T[i]["p"])
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(T) - rank) * T[i]["p"]))
            T[i]["holm"] = run

    def compare(st_, nb, nm, sb, sm, retrieval=True):
        d, m = R[nb], R[nm]
        out_, both = [], [q for q in qids if d[q]["r"] is not None and m[q]["r"] is not None]
        for key, lab in (("s", "strict SAcc"), ("n", "normalised SAcc"), ("l", "LAcc")):
            ao, do, p = mcn({q: d[q][key] for q in qids}, {q: m[q][key] for q in qids})
            out_.append(dict(lab=lab, d=100 * (mean([m[q][key] for q in qids]) - mean([d[q][key] for q in qids])), ao=ao, do=do, test="McNemar (200)", p=p))
        if not retrieval:
            return out_
        diff = [m[q]["r"] - d[q]["r"] for q in both]
        out_.append(dict(lab="ROUGE-2 (paired)", d=100 * (mean([m[q]["r"] for q in both]) - mean([d[q]["r"] for q in both])),
                         ao=sum(x > 0 for x in diff), do=sum(x < 0 for x in diff), test=f"Wilcoxon ({len(both)})", p=float(wilcoxon(diff).pvalue) if any(diff) else 1.0))
        labq = list(sb)
        for k, lab in (("5", "seed Hit@5"), ("10", "seed Hit@10")):
            ao, do, p = mcn({q: sb[q]["hit"][k] for q in labq}, {q: sm[q]["hit"][k] for q in labq})
            out_.append(dict(lab=lab, d=100 * (mean([sm[q]["hit"][k] for q in labq]) - mean([sb[q]["hit"][k] for q in labq])), ao=ao, do=do, test=f"McNemar ({len(labq)})", p=p))
        rd = [sm[q]["rr"] - sb[q]["rr"] for q in labq]
        out_.append(dict(lab="seed MRR@10", d=100 * mean(rd), ao=sum(x > 0 for x in rd), do=sum(x < 0 for x in rd),
                         test=f"Wilcoxon ({sum(x != 0 for x in rd)} of {len(labq)})", p=float(wilcoxon(rd).pvalue) if any(rd) else 1.0))
        return out_

    STN = {"open": "Open retrieval (main setting)", "B": "Setting B (confounded by mxbai+BM25 mining)"}
    L = ["### Combined final table (Phase 2 runs + EXTRA arms)", "",
         f"Scoring: `code/tools/embedders_extra.py` at commit `{commit}`. Extra arms marked (extra) are EXPLORATORY. Seed metrics over the "
         "answer-bearing questions (Hit@1 descriptive). ROUGE-2 paired = the arm and E alone over the questions where both have a "
         "justification (E alone row: its own mean over its questions with a justification, skip rule).", "",
         "| Setting | Embedder | Arm | seed Hit@1 | seed Hit@5 | seed Hit@10 | seed MRR@10 | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2: arm / E alone, paired (n) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st_ in ("open", "B"):
        for e, arms in ARMS_OF.items():
            for arm in arms:
                n, nb = f"{st_}_{e}_{arm}", f"{st_}_{e}_alone"
                sm = seedm(st_, e, arm)
                x, b = R[n], R[nb]
                if arm == "alone":
                    rs = [x[q]["r"] for q in qids if x[q]["r"] is not None]
                    rcell = f"{mean(rs):.3f} (skip rule, {len(rs)})"
                else:
                    both = [q for q in qids if x[q]["r"] is not None and b[q]["r"] is not None]
                    rcell = f"{mean([x[q]['r'] for q in both]):.3f} / {mean([b[q]['r'] for q in both]):.3f} ({len(both)})"
                L.append(f"| {st_ if (e, arm) == ('minilm', 'alone') else ''} | {ENAME[e] if arm == 'alone' else ''} | {ANAME[arm]} | "
                         f"{mean([sm[q]['hit']['1'] for q in sm]):.3f} | {mean([sm[q]['hit']['5'] for q in sm]):.3f} | {mean([sm[q]['hit']['10'] for q in sm]):.3f} | "
                         f"{mean([sm[q]['rr'] for q in sm]):.3f} | {mean([x[q]['s'] for q in qids]):.3f} | {mean([x[q]['n'] for q in qids]):.3f} | "
                         f"{mean([x[q]['l'] for q in qids]):.3f} | {rcell} |")
    L.append("")
    # extra arms vs E alone (own exploratory family)
    TX = []
    for st_ in ("open", "B"):
        for e in XE:
            for arm in XARMS:
                for t in compare(st_, f"{st_}_{e}_alone", f"{st_}_{e}_{arm}", seedm(st_, e, "alone"), seedm(st_, e, arm)):
                    TX.append(dict(st=st_, e=e, arm=arm, **t))
    holm(TX)
    L += [f"### EXTRA arms vs E alone (EXPLORATORY; Holm within these {len(TX)} tests, a family separate from the 56 pre-declared)", "",
          "| Setting | Embedder | Arm | Metric | Δ (points) | arm-only / E-only | test | p | Holm p |", "|---|---|---|---|---|---|---|---|---|"]
    for t in TX:
        L.append(f"| {t['st']} | {ENAME[t['e']]} | {ANAME[t['arm']]} | {t['lab']} | {t['d']:+.1f} | {t['ao']} / {t['do']} | {t['test']} | {t['p']:.3f} | {t['holm']:.3f} |")
    L.append("")
    # each MiniLM / bge-small arm vs mxbai alone (same setting)
    TM = []
    for st_ in ("open", "B"):
        for e in XE:
            for arm in ARMS_OF[e]:
                for t in compare(st_, f"{st_}_mxbai_alone", f"{st_}_{e}_{arm}", None, None, retrieval=False):
                    TM.append(dict(st=st_, e=e, arm=arm, **t))
    holm(TM)
    L += [f"### Each MiniLM / bge-small arm vs mxbai alone (same setting; EXPLORATORY; Holm within these {len(TM)} tests)", "",
          "Δ = arm − mxbai alone; arm-only / mxbai-only = discordant questions.", "",
          "| Setting | Embedder | Arm | Metric | Δ (points) | arm-only / mxbai-only | p (McNemar) | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for t in TM:
        L.append(f"| {t['st']} | {ENAME[t['e']]} | {ANAME[t['arm']]} | {t['lab']} | {t['d']:+.1f} | {t['ao']} / {t['do']} | {t['p']:.3f} | {t['holm']:.3f} |")
    L.append("")
    # conditional analysis, extra arms vs E alone
    def abf(st_, q, sp):
        if st_ == "B":
            return bool(set(sp) & ab_chunks(gold[q]))
        abl = set(labels[q]["containment_ab"])
        return any(pos[c.split("##")[1]] in abl for c in sp)
    L += ["### Conditional analysis, EXTRA arms vs E alone (answer-bearing chunk in the FINAL reader context)", "",
          "(a) only the hybrid's final context has one; (b) only E alone's; (c) both; (d) neither.", "",
          "| Setting | Embedder | Arm | Group | n | E alone strict | hybrid strict | E alone LAcc | hybrid LAcc | strict hybrid-only / E-only |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for st_ in ("open", "B"):
        for e in XE:
            for arm in XARMS:
                d, m = R[f"{st_}_{e}_alone"], R[f"{st_}_{e}_{arm}"]
                fd, fm = {q: abf(st_, q, d[q]["sp"]) for q in qids}, {q: abf(st_, q, m[q]["sp"]) for q in qids}
                G = {"(a) hybrid only": [q for q in qids if fm[q] and not fd[q]], "(b) E only": [q for q in qids if fd[q] and not fm[q]],
                     "(c) both": [q for q in qids if fd[q] and fm[q]], "(d) neither": [q for q in qids if not fd[q] and not fm[q]]}
                for g, qs in G.items():
                    f = lambda x, k: f"{sum(x[q][k] for q in qs) / len(qs):.3f}" if qs else "–"
                    L.append(f"| {st_} | {ENAME[e] if g.startswith('(a)') else ''} | {ANAME[arm] if g.startswith('(a)') else ''} | {g} | {len(qs)} | "
                             f"{f(d, 's')} | {f(m, 's')} | {f(d, 'l')} | {f(m, 'l')} | {sum(m[q]['s'] and not d[q]['s'] for q in qs)} / {sum(d[q]['s'] and not m[q]['s'] for q in qs)} |")
    L.append("")
    # cost table
    C, lx = cost["embedders"], cost["lexical"]
    secs = {}
    for n in R:
        ip = run_path(n).replace(".json", ".info.json")
        if os.path.exists(ip):
            secs[n] = json.load(open(ip))["seconds"]
    ans_s = mean(list(secs.values())) / 200 if secs else float("nan")
    fmt = lambda v, f="{:.1f}": "–" if v is None else f.format(v)
    L += ["### Cost table", "",
          f"Measured {time.strftime('%F')} on this machine ({cost['meta']['gpu']}, torch CPU threads {cost['meta']['torch_threads']}), no other GPU job. "
          f"Corpus = {cost['meta']['n_passages']:,} passages. Encoding: GPU = 1,000 sampled passages, CPU = 200 (same sample), the pipeline's loaders "
          "and batch sizes; full-corpus times are extrapolated from that per-passage rate. Per-query latency = median over the 200 dev questions, "
          "batch 1. Dense search = float32 dot product over the whole index + top-k on the CPU (numpy), as in these experiments.", "",
          "| Embedder | parameters (M) | dim | index size (MB, float32) | encode corpus GPU (min) | encode corpus CPU (min, extrap.) | query encode GPU / CPU (ms) | dense search CPU (ms) |",
          "|---|---|---|---|---|---|---|---|"]
    for e in ("minilm", "bgesmall", "medcpt", "mxbai"):
        c = C[e]
        L.append(f"| {ENAME[e]} | {c['params_m']:.1f} | {c['dim']} | {c['index_mb']:.0f} | {c['enc_cuda_corpus_min_extrap']:.1f} | "
                 f"{c['enc_cpu_corpus_min_extrap']:.0f} | {c['qenc_cuda_ms']:.1f} / {c['qenc_cpu_ms']:.1f} | {c['search_cpu_ms']:.1f} |")
    L += ["", f"Lexical side and fusion per query (embedder-independent): BM25 over the corpus {fmt(lx['bm25_cpu_ms'])} ms (CPU, rank_bm25); "
          f"SPLADE query encode + sparse dot {fmt(lx.get('splade_cuda_ms'))} ms GPU / {fmt(lx.get('splade_cpu_ms'))} ms CPU; RRF fusion over the "
          f"corpus {fmt(lx['rrf_fusion_cpu_ms'])} ms (CPU). SPLADE corpus index (`splade_open_csr.npz`) is shared by all embedders.", "",
          "| Arm | retrieval latency per query (GPU query encoders) | extra index | LLM calls per query |", "|---|---|---|---|",
          "| E alone | E query encode + dense search | E dense index | 1 (reader; 0 refine splits after the fix) |",
          "| E+BM25 RRF | + BM25 + RRF fusion | + BM25 (pickled rank_bm25) | 1 |",
          "| E+S1 SPLADE RRF | + SPLADE query encode + sparse dot + RRF | + SPLADE CSR | 1 |",
          "| E+Q1-SPLADE RRF | + Q1 pseudo-passage generation + SPLADE + RRF | + SPLADE CSR | 2 (Q1 generation, max_tokens 128, + reader); Q1 was cached here, not timed |", "",
          f"KG2RAG answer stage (all runs, Setting B and open): {ans_s:.2f} s per question on average (reranker + graph filter + one reader call; "
          f"from the runs' info files). KG-64 extraction is offline (one LLM call per passage that lacks triplets): for the open pools it was "
          "504 (mxbai pools, earlier run) + 654 (Phase 2 pools) + the extra arms' passages listed in the extra coverage section above.", ""]
    json.dump(dict(meta=dict(commit=commit), tests_extra=TX, tests_vs_mxbai=TM,
                   perq={k: {q: {kk: vv for kk, vv in x.items() if kk != "sp"} for q, x in v.items()} for k, v in R.items()}), open(out, "x"))
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("cost", "seeds", "extract_gold", "coverage", "answers", "score"), required=True)
    p.add_argument("--run")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    commit = git_commit()
    dev = json.load(open("../data/bioasq/dev_200.json"))
    stage(f"embedders_extra stage={a.stage} run={a.run} commit={commit}")
    {"cost": stage_cost, "seeds": stage_seeds, "extract_gold": stage_extract_gold, "coverage": stage_coverage,
     "answers": stage_answers, "score": stage_score}[a.stage](a, dev, commit)


if __name__ == "__main__":
    main()
