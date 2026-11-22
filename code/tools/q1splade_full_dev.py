"""dense+Q1-SPLADE RRF vs dense, full dev evaluation (Setting B KG2RAG + plain; open plain reused). Dev only
(dev_200.json; never reads test_1400.json). From code/ (vllm_test env):
    python tools/q1splade_full_dev.py --stage seeds  ...           # GPU (mxbai + SPLADE), no vLLM, no LLM
    python tools/q1splade_full_dev.py --stage answers --run NAME   # vLLM on :8000 + bge-reranker-large
    python tools/q1splade_full_dev.py --stage score  ...           # CPU

Pre-declared bar (top of <out_dir>/q1splade_full_dev.md, written before anything was run):
    "Primary: dense+Q1-SPLADE RRF vs dense, strict SAcc, Setting B KG2RAG mode. Secondary: normalised SAcc,
    LAcc, ROUGE-2 in all settings/modes; McNemar + Holm over all answer comparisons. Seed metrics reported in full."

Setting B (hard distractors: gold + distractors_hard15.json; KG-64 extract_subkgs_hard, entity+siblings):
  answers run through the UNCHANGED kg_rag_distractor.predict / process_sample (pipeline files = 52a0132),
  with kg_rag_distractor.build_retriever wrapped so that the name "q1s_rrf" returns Q1sRRF below: the
  pipeline RRFRetriever (k = 60, scores_to_ranks min-rank ties, MD5 tie-break, pool dedup) whose BM25 side is
  replaced by Q1-SPLADE pool scores. Any other name falls through to the pipeline build_retriever.
  Q1-SPLADE = SPLADE (naver/splade-cocondenser-ensembledistil, max_length 256, batch 8 = lexical_phase2.Splade8)
  on "question pseudo-passage" with the cached q1_generations_dev.json (no new generations); pool passages
  encoded as in lexical_phase2 (sorted unique pool texts, batch 8) so the lists equal Phase 2's.
  Runs: B_kg_dense / B_plain_dense = wrapper checks, compared with the saved thesis2 dev hardB runs (must be
  identical answer text 200/200, else exit 4); B_kg_q1s / B_plain_q1s = the method.
Open retrieval plain mode: answers reused from open_answer_dev (dense.json = arm 1, rrf_Q1s.json = arm 5).
Seed metrics (seeds stage, appended before any answer run): Setting B doc-level answer-bearing Hit@1/3/5/10
  (+gains/-losses vs dense), MRR@10, mean gold / answer-bearing chunks in the top-10 (gold = the question's own
  snippet chunks; answer-bearing = gold chunk containing an exact answer, k_sensitivity.ab_chunks); KG2RAG
  entity+siblings candidate set (seeds + expansion, before GraphFilter) gold / answer-bearing recall as in
  tools/expansion_stats.py. Open: passage-level Hit@k / MRR@10 over containment answer-bearing labels (146 q),
  mean containment-gold / answer-bearing passages in the top-10.
Scoring: strict SAcc / LAcc / ROUGE-2 = evaluate.py; normalised SAcc = normalised_sacc.py (c0d9ce8).
  Holm family = 12 tests: per context McNemar exact on strict / normalised SAcc / LAcc, and paired Wilcoxon
  signed-rank on per-question ROUGE-2 (questions where both arms have a justification).
Hash seed (protocol amendment 2026-11-22): KG2RAG context selection depends on PYTHONHASHSEED (set iteration in
  the KG postprocessors), so the answers stage requires it set and records it (file name _h<seed>, meta, info,
  log lines). KG mode: both arms under seeds 0-4, seed 0 = the primary / Holm-family comparison; plain mode at
  seed 0, its dense run must still equal the saved plain run 200/200. The score stage also writes the
  "Hash-seed non-determinism in KG2RAG mode" section (diagnostics in <run_dir>/hashseed_diag/).
Never overwrites: refuses existing seeds / run / perq files; a leftover .partial stops a run.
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
from retrievers import RRFRetriever  # noqa: E402

RUNS = {"B_kg_dense": dict(mode="kg", retr="dense", saved="dev_kg_dense_hardB_entsib.json"),
        "B_kg_q1s": dict(mode="kg", retr="q1s_rrf"),
        "B_plain_dense": dict(mode="plain", retr="dense", saved="dev_plain_dense_hardB.json"),
        "B_plain_q1s": dict(mode="plain", retr="q1s_rrf")}
KS = (1, 3, 5, 10)
BAR_LINE = ('**Pre-declared bar (written before running anything):** "Primary: dense+Q1-SPLADE RRF vs dense, strict SAcc, '
            'Setting B KG2RAG mode. Secondary: normalised SAcc, LAcc, ROUGE-2 in all settings/modes; McNemar + Holm over all '
            'answer comparisons. Seed metrics reported in full."')


def hashseed():
    return os.environ.get("PYTHONHASHSEED", "unset")


def stage(msg):
    print(f"[{time.strftime('%F %T')}] [PYTHONHASHSEED={hashseed()}] {msg}", flush=True)


def git_commit(here):
    git = lambda *c: subprocess.run(["git", *c], cwd=here, capture_output=True, text=True)
    me = os.path.abspath(__file__)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/q1splade_full_dev.py before producing results")
    return git("rev-parse", "--short", "HEAD").stdout.strip()


class Q1sRRF(RRFRetriever):
    """Pipeline RRFRetriever; the lexical side is the given chunk-id -> Q1-SPLADE score map (BM25 unused)."""

    def __init__(self, index, doc_chunks, top_k, lex, k=60, qid=""):
        super().__init__(index, doc_chunks, top_k, k=k, qid=qid)
        self.lex = lex

    def bm25_scores(self, query_str):
        return [float(self.lex[n.id_]) for n in self.doc_chunks]


def doc_list(chunk_ids):
    return list(dict.fromkeys(c.split("##")[0] for c in chunk_ids))


# ------------------------------------------------------------------ stage: seeds
def stage_seeds(a, dev, commit):
    from llama_index.core import Settings, VectorStoreIndex
    import kg_rag_distractor as K
    from k_sensitivity import ab_chunks
    from lexical_phase2 import Splade8
    from open_step0 import get_embed, load_corpus
    from retrievers import build_retriever
    from util.kg_post_processor import KGRetrievePostProcessor

    seeds_path, md = f"{a.run_dir}/seeds.json", a.report
    if os.path.exists(seeds_path):
        sys.exit(f"refusing to overwrite {seeds_path}")
    rep = open(md).read()
    if BAR_LINE not in rep or "## Seed metrics" in rep:
        sys.exit(f"{md}: must contain the bar and no seed section yet")
    os.makedirs(a.run_dir, exist_ok=True)
    gen = json.load(open(f"{a.lex_dir}/q1_generations_dev.json"))["generations"]
    P2 = json.load(open(f"{a.lex_dir}/lexical_dev_phase2_perq.json"))
    qids = [str(q["id"]) for q in dev]

    embed = get_embed("cuda")
    Settings.embed_model = embed
    lookup, all_ids = K.load_ragmini_corpus()
    dist = json.load(open(f"{a.data_dir}/distractors_hard15.json"))
    kg = K.read_kg(a.kg_dir)
    saved = {r: json.load(open(f"{a.saved_dir}/{RUNS[r]['saved']}"))["seed_docs"] for r in ("B_kg_dense", "B_plain_dense")}

    stage("Setting B: building the 200 pools (pipeline build_chunks / VectorStoreIndex)")
    pools = {}
    for q in dev:
        qid = str(q["id"])
        ents, dc, ci, subkg = K.build_chunks(K.bioasq_candidates(q, lookup, all_ids, 15, saved=dist), kg)
        idx = VectorStoreIndex(dc, show_progress=False)
        ret = build_retriever("rrf", idx, dc, top_k=10, qid=q["id"])
        pools[qid] = dict(ents=ents, dc=dc, ci=ci, subkg=subkg, idx=idx, ret=ret,
                          ids=[n.id_ for n in ret.doc_chunks], texts=[n.text for n in ret.doc_chunks])

    splade = Splade8()
    q1s_q = splade.encode([f"{q['body']} {gen[str(q['id'])]}" for q in dev])
    uniq = sorted({t for p in pools.values() for t in p["texts"]})
    row = {t: i for i, t in enumerate(uniq)}
    stage(f"SPLADE: {len(uniq)} unique pool passages (batch 8, as Phase 2)")
    Mp = splade.encode(uniq, desc="splade pools (Q1)")
    del splade

    chk = dict(dense_vs_saved_kg=0, dense_vs_saved_plain=0, dense_vs_P2=0, q1s_vs_P2=0, injection_L0=0)
    n_p2 = len(P2["closed"]["rrf_Q1s"])
    lists, lex, exp, seedm = {"dense": {}, "q1s": {}}, {}, {"dense": {}, "q1s": {}}, {"dense": {}, "q1s": {}}
    for j, q in enumerate(dev):
        qid, p = str(q["id"]), pools[str(q["id"])]
        lex[qid] = {cid: float(s) for cid, s in zip(p["ids"], np.asarray((Mp[[row[t] for t in p["texts"]]] @ q1s_q[j].T).todense()).ravel())}
        dense = build_retriever("dense", p["idx"], p["dc"], top_k=10, qid=q["id"]).retrieve(q["body"])
        q1s = Q1sRRF(p["idx"], p["dc"], 10, lex[qid], k=60, qid=q["id"]).retrieve(q["body"])
        # injection check: Q1sRRF fed the pipeline L0 BM25 scores == pipeline rrf (ids and scores)
        l0 = dict(zip(p["ids"], p["ret"].bm25_scores(q["body"])))
        mine = Q1sRRF(p["idx"], p["dc"], 10, l0, k=60, qid=q["id"]).retrieve(q["body"])
        pipe = p["ret"].retrieve(q["body"])
        chk["injection_L0"] += [(n.node.id_, n.score) for n in mine] == [(n.node.id_, n.score) for n in pipe]
        for arm, nodes in (("dense", dense), ("q1s", q1s)):
            lists[arm][qid] = [[n.node.id_, float(n.score)] for n in nodes]
        d_ids, q_ids = [n.node.id_ for n in dense], [n.node.id_ for n in q1s]
        chk["dense_vs_saved_kg"] += doc_list(d_ids) == saved["B_kg_dense"][qid]
        chk["dense_vs_saved_plain"] += doc_list(d_ids) == saved["B_plain_dense"][qid]
        if qid in P2["closed"]["rrf_Q1s"]:
            chk["dense_vs_P2"] += d_ids == P2["closed"]["dense"][qid]["top10"]
            chk["q1s_vs_P2"] += q_ids == P2["closed"]["rrf_Q1s"][qid]["top10"]
        # seed metrics + entity+siblings expansion
        gold = {c for c in p["ids"] if not c.startswith("ragmini_")}
        abc = ab_chunks(q) & set(p["ids"])
        abd = E.answer_bearing_docs(q)
        for arm, nodes in (("dense", dense), ("q1s", q1s)):
            top = [n.node.id_ for n in nodes]
            m = dict(n_gold=len(set(top) & gold), n_ab=len(set(top) & abc),
                     kg_seeds=sum(bool(p["subkg"].get(c.split("##")[0], {}).get(c.split("##")[1])) for c in top))
            if abd:
                m["hit"] = {k: E.hit_rate_at_k(doc_list(top[:k]), abd, k) for k in KS}
                m["rr"] = E.retrieval_mrr(doc_list(top), abd)
            seedm[arm][qid] = m
            pp = KGRetrievePostProcessor(dataset="bioasq", ents=p["ents"], doc2kg=p["subkg"], chunks_index=p["ci"],
                                         expansion="entity+siblings")
            out = pp._postprocess_nodes(list(nodes))
            cand = set(top) | {n.node.id_ for n in out[len(nodes):]}
            exp[arm][qid] = dict(n_add=len(out) - len(nodes), n_cand=len(cand),
                                 rec_seed=len(set(top) & gold) / len(gold), rec_cand=len(cand & gold) / len(gold),
                                 ab_seed=len(set(top) & abc) / len(abc) if abc else None,
                                 ab_cand=len(cand & abc) / len(abc) if abc else None)
    stage(f"Setting B checks: {chk} (P2 lists cover {n_p2} questions)")
    bad = [k for k, v in chk.items() if v != (n_p2 if k.endswith("P2") else 200)]
    if bad:
        sys.exit(f"Setting B seed checks failed: {bad}; stopping")

    # ---- open retrieval (lists from open_answer_dev's open_seeds_dev.json; labels from open_step0)
    corpus, _ = load_corpus(f"{a.open_dir}/corpus.jsonl")
    pos = {c["id"]: i for i, c in enumerate(corpus)}
    labels = json.load(open(f"{a.open_dir}/labels_dev.json"))["labels"]
    oseeds = json.load(open(f"{a.ans_dir}/open_seeds_dev.json"))["seeds"]
    oseedm, ochk = {"dense": {}, "q1s": {}}, {"dense": 0, "q1s": 0}
    for arm, src in (("dense", "dense"), ("q1s", "rrf_Q1s")):
        for qid in qids:
            top = [pos[i.split("##")[1]] for i, _ in oseeds[src][qid]]
            ab, gold = set(labels[qid]["containment_ab"]), set(labels[qid]["containment"])
            m = dict(n_gold=len(set(top) & gold), n_ab=len(set(top) & ab), top10=[corpus[i]["id"] for i in top])
            if ab:
                m["hit"] = {k: int(any(i in ab for i in top[:k])) for k in KS}
                m["rr"] = next((1.0 / r for r, i in enumerate(top, 1) if i in ab), 0.0)
                ochk[arm] += m["hit"] == {k: P2["open"][src][qid]["hit"][str(k)] for k in KS}
            oseedm[arm][qid] = m
    stage(f"open: Hit@k identical to Phase 2 for {ochk} (of 146)")
    if any(v != 146 for v in ochk.values()):
        sys.exit("open seed metrics do not reproduce Phase 2; stopping")

    # ---- report section
    def seed_table(sm, n_ab_q, unit):
        qs = [q for q in qids if "hit" in sm["dense"][q]]
        L = [f"| Seeds | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | gold {unit} in top-10 (200 q) | answer-bearing {unit} in top-10 ({len(qs)} q) |",
             "|---|---|---|---|---|---|---|---|"]
        for arm, name in (("dense", "dense"), ("q1s", "dense+Q1-SPLADE RRF")):
            cells = []
            for k in KS:
                h = sum(sm[arm][q]["hit"][k] for q in qs) / len(qs)
                if arm == "dense":
                    cells.append(f"{h:.3f}")
                else:
                    g = sum(sm[arm][q]["hit"][k] > sm["dense"][q]["hit"][k] for q in qs)
                    l = sum(sm[arm][q]["hit"][k] < sm["dense"][q]["hit"][k] for q in qs)
                    cells.append(f"{h:.3f} (+{g}/−{l})")
            mrr = sum(sm[arm][q]["rr"] for q in qs) / len(qs)
            ng = sum(sm[arm][q]["n_gold"] for q in qids) / len(qids)
            na = sum(sm[arm][q]["n_ab"] for q in qs) / len(qs)
            L.append(f"| {name} | " + " | ".join(cells) + f" | {mrr:.3f} | {ng:.2f} | {na:.2f} |")
        return L, len(qs)

    tb, nb = seed_table(seedm, None, "chunks")
    to, no = seed_table(oseedm, None, "passages")
    mean = lambda xs: sum(xs) / len(xs)
    L = ["## Seed metrics (no LLM; computed before any answer run)", "",
         f"Code: `code/tools/q1splade_full_dev.py` at commit `{commit}`. Q1 = cached `q1_generations_dev.json` (no new generations).", "",
         "### Checks", "",
         f"- Setting B dense top-10 vs the saved dev hardB seed docs: KG run {chk['dense_vs_saved_kg']}/200, plain run "
         f"{chk['dense_vs_saved_plain']}/200; vs Phase 2 chunk lists {chk['dense_vs_P2']}/{n_p2}.",
         f"- Setting B dense+Q1-SPLADE RRF top-10 vs Phase 2 (`lexical_dev_phase2_perq.json`) chunk lists: {chk['q1s_vs_P2']}/{n_p2}.",
         f"- Retriever injection: `Q1sRRF` fed the pipeline's own L0 BM25 scores = pipeline `rrf` retriever (ids and scores): "
         f"{chk['injection_L0']}/200.",
         f"- Open: Hit@k of dense / dense+Q1-SPLADE RRF (`open_seeds_dev.json`) identical to Phase 2: {ochk['dense']} / {ochk['q1s']} of 146.", "",
         f"### Setting B (doc-level answer-bearing Hit@k over {nb} q; cells: Hit@k (+gains/−losses vs dense))", "", *tb, "",
         f"### Open retrieval (46,242 passages; passage-level, containment answer-bearing labels, {no} q; gold = containment)", "", *to, "",
         "### Setting B KG2RAG: candidate set after entity+siblings expansion (before GraphFilter / rerank)", "",
         "Same definitions as `tools/expansion_stats.py`. Gold recall = |candidates ∩ gold chunks| / |gold chunks| (mean over 200 q). "
         "Answer-bearing recall is over the questions with an answer-bearing gold chunk.", "",
         "| Seeds | seed chunks with KG-64 triplets / 10 | added / q | candidate set / q | gold recall: seeds → cand | answer-bearing recall: seeds → cand |",
         "|---|---|---|---|---|---|"]
    for arm, name in (("dense", "dense"), ("q1s", "dense+Q1-SPLADE RRF")):
        x = exp[arm]
        abq = [q for q in qids if x[q]["ab_seed"] is not None]
        L.append(f"| {name} | {mean([seedm[arm][q]['kg_seeds'] for q in qids]):.2f} | {mean([x[q]['n_add'] for q in qids]):.1f} | "
                 f"{mean([x[q]['n_cand'] for q in qids]):.1f} | {mean([x[q]['rec_seed'] for q in qids]):.3f} → "
                 f"{mean([x[q]['rec_cand'] for q in qids]):.3f} | {mean([x[q]['ab_seed'] for q in abq]):.3f} → "
                 f"{mean([x[q]['ab_cand'] for q in abq]):.3f} (n = {len(abq)}) |")
    L.append("")
    json.dump(dict(meta=dict(commit=commit, checks=chk, open_checks=ochk), lists=lists, lex=lex, seed_metrics=seedm,
                   expansion=exp, open_seed_metrics=oseedm), open(seeds_path, "x"))
    with open(md, "a") as f:
        f.write("\n".join(L) + "\n")
    stage(f"wrote {seeds_path}; seed section appended")
    print("\n".join(L))


# ------------------------------------------------------------------ stage: answers
def stage_answers(a, dev, commit):
    from types import SimpleNamespace
    from FlagEmbedding import FlagReranker
    import kg_rag_distractor as K

    run = RUNS[a.run]
    hs = hashseed()
    if not hs.isdigit():
        sys.exit("set PYTHONHASHSEED to an integer (KG2RAG context selection depends on it)")
    name = f"{a.run}_h{hs}"
    path = f"{a.run_dir}/{name}.json"
    if os.path.exists(path):
        stage(f"SKIP {name} (exists)")
        return
    if os.path.exists(path + ".partial"):
        sys.exit(f"{path}.partial exists from an earlier attempt; inspect it, then move it away")
    S = json.load(open(f"{a.run_dir}/seeds.json"))
    args = SimpleNamespace(llm_model=a.llm_model, llm_api_base=a.llm_api_base, llm_timeout=200, max_tokens=256,
                           embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cuda", retriever=run["retr"], top_k=10,
                           alpha=0.5, rrf_k=60, use_tpt=False, no_kg=run["mode"] == "plain", expansion="entity+siblings",
                           n_distractors=15, checkpoint_every=20, result_path=path, rerank_batch_size=a.rerank_bs)
    stage(f"START {name} mode={run['mode']} retriever={run['retr']} RERANK_BS={a.rerank_bs} kg={a.kg_dir} -> {path}")
    K.init_models(args)
    kg = K.read_kg(a.kg_dir)
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=a.rerank_bs)
    lookup, all_ids = K.load_ragmini_corpus()
    args.saved_distractors = K.read_data(f"{a.data_dir}/distractors_hard15.json")
    orig = K.build_retriever

    def build(name, index, doc_chunks, top_k, *, qid, **kw):
        if name == "q1s_rrf":
            return Q1sRRF(index, doc_chunks, top_k, S["lex"][str(qid)], k=kw.get("rrf_k", 60), qid=qid)
        return orig(name, index, doc_chunks, top_k, qid=qid, **kw)

    K.build_retriever = build
    t0 = time.time()
    pred = K.predict(args, dev, kg, reranker, lookup, all_ids)
    pred["meta"] = dict(pythonhashseed=int(hs), run=a.run, commit=commit, rerank_bs=a.rerank_bs, kg_dir=a.kg_dir)
    K.write_json(pred, path)
    arm = "dense" if run["retr"] == "dense" else "q1s"
    same_seeds = sum(pred["seed_docs"][str(q["id"])] == doc_list([c for c, _ in S["lists"][arm][str(q["id"])]]) for q in dev)
    empty = sum(not v for v in pred["answer"].values())
    info = dict(run=a.run, name=name, pythonhashseed=int(hs), commit=commit, rerank_bs=a.rerank_bs, seconds=round(time.time() - t0), seeds_match=same_seeds, empty=empty)
    if "saved" in run:
        sv = json.load(open(f"{a.saved_dir}/{run['saved']}"))
        info["identical_answers"] = sum(pred["answer"][str(q["id"])] == sv["answer"][str(q["id"])] for q in dev)
        info["identical_sp"] = sum(pred["sp"][str(q["id"])] == sv["sp"][str(q["id"])] for q in dev)
    json.dump(info, open(f"{a.run_dir}/{name}.info.json", "x"))
    stage(f"DONE {name}: {info}")
    if same_seeds != 200:
        sys.exit(3)
    if run["mode"] == "plain" and info.get("identical_answers", 200) != 200:  # KG mode depends on the hash seed
        stage(f"wrapper check FAILED for {name}: {info['identical_answers']}/200 identical answers; stopping")
        sys.exit(4)


# ------------------------------------------------------------------ stage: score
def stage_score(a, dev, commit):
    import statistics as st
    from scipy.stats import binomtest, wilcoxon
    from normalised_sacc import sacc_normalised
    md = a.report
    rep = open(md).read()
    if "## Seed metrics" not in rep or "## Answer-level results" in rep or "Protocol amendment" not in rep:
        sys.exit(f"{md}: seed section and protocol amendment must be present and results absent")
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    HS = (0, 1, 2, 3, 4)
    names = [f"B_kg_{arm}_h{h}" for h in HS for arm in ("dense", "q1s")] + ["B_plain_dense_h0", "B_plain_q1s_h0"]
    info = {n: json.load(open(f"{a.run_dir}/{n}.info.json")) for n in names}
    for n in names:
        meta = json.load(open(f"{a.run_dir}/{n}.json"))["meta"]
        if meta["pythonhashseed"] != int(n.rsplit("_h", 1)[1]):
            sys.exit(f"{n}: recorded hash seed {meta['pythonhashseed']} does not match the file name")

    def per_q(path):
        pred = json.load(open(path))["answer"]
        out = {}
        for q in qids:
            ents, just = E.parse_response(pred[q])
            s, l, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            ideal = E.ideal_answer_text(gold[q].get("ideal_answer"))
            r = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            out[q] = dict(s=s, n=sacc_normalised(ents, gold[q]["exact_answer"]), l=l, r=r, empty=not pred[q])
        return out

    def mean_of(pq, key):
        xs = [pq[q][key] for q in qids if pq[q][key] is not None]
        return sum(xs) / len(xs), len(xs)

    def mcnemar(d, m, key):
        ao = sum(m[q][key] and not d[q][key] for q in qids)
        do = sum(d[q][key] and not m[q][key] for q in qids)
        return ao, do, (binomtest(min(ao, do), ao + do, 0.5).pvalue if ao + do else 1.0)

    KG = {h: {arm: per_q(f"{a.run_dir}/B_kg_{arm}_h{h}.json") for arm in ("dense", "q1s")} for h in HS}
    CTX = [("B_kg", "Setting B, KG2RAG mode (KG-64 entity+siblings), PYTHONHASHSEED = 0 — PRIMARY",
            f"{a.run_dir}/B_kg_dense_h0.json", f"{a.run_dir}/B_kg_q1s_h0.json"),
           ("B_plain", "Setting B, plain mode (PYTHONHASHSEED = 0)", f"{a.saved_dir}/dev_plain_dense_hardB.json",
            f"{a.run_dir}/B_plain_q1s_h0.json"),
           ("open_plain", "Open retrieval, plain mode (reused from open_answer_dev)", f"{a.ans_dir}/dense.json",
            f"{a.ans_dir}/rrf_Q1s.json")]
    R, tests = {}, []
    for c, _, dpath, apath in CTX:
        R[c] = {"dense": per_q(dpath), "q1s": per_q(apath)}
        d, m = R[c]["dense"], R[c]["q1s"]
        for key in ("s", "n", "l"):
            ao, do, p = mcnemar(d, m, key)
            tests.append(dict(ctx=c, metric=key, a_only=ao, d_only=do, p=p))
        both = [q for q in qids if d[q]["r"] is not None and m[q]["r"] is not None]
        diff = [m[q]["r"] - d[q]["r"] for q in both]
        p = float(wilcoxon(diff).pvalue) if any(diff) else 1.0
        tests.append(dict(ctx=c, metric="r", a_only=sum(x > 0 for x in diff), d_only=sum(x < 0 for x in diff), p=p, n_pairs=len(both)))
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(tests) - rank) * tests[i]["p"]))
        tests[i]["holm"] = run_max

    MET = {"s": "strict SAcc", "n": "normalised SAcc", "l": "LAcc", "r": "ROUGE-2 F1"}
    seeds_commit = json.load(open(f"{a.run_dir}/seeds.json"))["meta"]["commit"]
    L = ["## Answer-level results", "",
         f"Code: `code/tools/q1splade_full_dev.py` at commit `{commit}` (seeds stage `{seeds_commit}`). Reader: frozen pipeline "
         "(52a0132; Llama-3.1-8B-Instruct via vLLM 0.72, temperature 0, max_tokens 256, QA_PROMPT, bge-reranker-large). "
         "200 dev questions. The hash seed is in each file name (`_h<seed>`), in its `meta.pythonhashseed` and in its `.info.json`.", "",
         "### Checks", ""]
    for n in names:
        i = info[n]
        s = (f"- `{n}`: PYTHONHASHSEED {i['pythonhashseed']}, RERANK_BS {i['rerank_bs']}, {i['seconds']} s, "
             f"seed docs = seeds stage {i['seeds_match']}/200, empty answers {i['empty']}")
        if "identical_answers" in i:
            s += (f"; vs saved `{RUNS[i['run']]['saved']}`: identical answers {i['identical_answers']}/200, "
                  f"identical supporting chunks {i['identical_sp']}/200")
            s += " (wrapper check, must be 200/200)" if i["run"].startswith("B_plain") else " (for the record; KG mode depends on the hash seed)"
        L.append(s + ".")
    L += ["- Open plain: `dense.json` / `rrf_Q1s.json` from open_answer_dev (ca16640), not rerun.", ""]
    for c, title, dpath, apath in CTX:
        L += [f"### {title}", "", f"dense = `{os.path.basename(dpath)}`, dense+Q1-SPLADE RRF = `{os.path.basename(apath)}`.", "",
              "| Seeds | Strict SAcc | Normalised SAcc | LAcc | ROUGE-2 F1 (n with justification) |", "|---|---|---|---|---|"]
        for arm, nm in (("dense", "dense"), ("q1s", "dense+Q1-SPLADE RRF")):
            r_, nr = mean_of(R[c][arm], "r")
            L.append(f"| {nm} | {mean_of(R[c][arm], 's')[0]:.3f} | {mean_of(R[c][arm], 'n')[0]:.3f} | {mean_of(R[c][arm], 'l')[0]:.3f} | {r_:.3f} ({nr}) |")
        L += ["", "| Metric | Δ (points) | arm-only / dense-only | test | p | Holm p (12 tests) |", "|---|---|---|---|---|---|"]
        for t in [t for t in tests if t["ctx"] == c]:
            dlt = 100 * (mean_of(R[c]["q1s"], t["metric"])[0] - mean_of(R[c]["dense"], t["metric"])[0])
            test = "McNemar exact" if t["metric"] != "r" else f"Wilcoxon ({t['n_pairs']} pairs)"
            L.append(f"| {MET[t['metric']]} | {dlt:+.1f} | {t['a_only']} / {t['d_only']} | {test} | {t['p']:.3f} | {t['holm']:.3f} |")
        L.append("")
        if c == "B_kg":
            L += ["#### Setting B KG2RAG mode across PYTHONHASHSEED 0–4", "",
                  "Per seed: both arms run under the same hash seed. p = McNemar exact on strict SAcc for that seed, "
                  "descriptive and unadjusted (only seed 0 is in the Holm family).", "",
                  "| PYTHONHASHSEED | dense strict | Q1s strict | Δ strict | arm-only / dense-only | p | dense norm. | Q1s norm. | dense LAcc | Q1s LAcc | dense ROUGE-2 | Q1s ROUGE-2 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            V = {k: {arm: [] for arm in ("dense", "q1s")} for k in "snlr"}
            for h in HS:
                d, m = KG[h]["dense"], KG[h]["q1s"]
                for k in "snlr":
                    for arm in ("dense", "q1s"):
                        V[k][arm].append(mean_of(KG[h][arm], k)[0])
                ao, do, p = mcnemar(d, m, "s")
                L.append(f"| {h} | {V['s']['dense'][-1]:.3f} | {V['s']['q1s'][-1]:.3f} | {100 * (V['s']['q1s'][-1] - V['s']['dense'][-1]):+.1f} | "
                         f"{ao} / {do} | {p:.3f} | {V['n']['dense'][-1]:.3f} | {V['n']['q1s'][-1]:.3f} | {V['l']['dense'][-1]:.3f} | "
                         f"{V['l']['q1s'][-1]:.3f} | {V['r']['dense'][-1]:.3f} | {V['r']['q1s'][-1]:.3f} |")
            L += ["", "| Metric | dense mean ± SD (min–max) | Q1s mean ± SD (min–max) | Δ mean ± SD (min–max), points | seeds with Δ > 0 / = 0 / < 0 |",
                  "|---|---|---|---|---|"]
            for k in "snlr":
                dd, qq = V[k]["dense"], V[k]["q1s"]
                dl = [100 * (x - y) for x, y in zip(qq, dd)]
                f3 = lambda xs: f"{st.mean(xs):.3f} ± {st.stdev(xs):.3f} ({min(xs):.3f}–{max(xs):.3f})"
                L.append(f"| {MET[k]} | {f3(dd)} | {f3(qq)} | {st.mean(dl):+.1f} ± {st.stdev(dl):.1f} ({min(dl):+.1f} to {max(dl):+.1f}) | "
                         f"{sum(x > 1e-9 for x in dl)} / {sum(abs(x) <= 1e-9 for x in dl)} / {sum(x < -1e-9 for x in dl)} |")
            L.append("")
            KGV = V
    pr = next(t for t in tests if t["ctx"] == "B_kg" and t["metric"] == "s")
    pd_, pm_ = mean_of(R["B_kg"]["dense"], "s")[0], mean_of(R["B_kg"]["q1s"], "s")[0]
    L += ["### Primary comparison (pre-declared; PYTHONHASHSEED = 0 per the protocol amendment)", "",
          f"Setting B KG2RAG mode, strict SAcc: dense+Q1-SPLADE RRF {pm_:.3f} vs dense {pd_:.3f} (Δ {100 * (pm_ - pd_):+.1f} points; "
          f"{pr['a_only']} arm-only / {pr['d_only']} dense-only; McNemar p = {pr['p']:.3f}, Holm p = {pr['holm']:.3f}).", ""]

    # ---- hash-seed limitation section
    H = f"{a.run_dir}/hashseed_diag"
    dq = json.load(open(f"{H}/diff_questions.json"))["diff"]
    saved_kg = json.load(open(f"{a.saved_dir}/dev_kg_dense_hardB_entsib.json"))
    rerun = json.load(open(f"{a.run_dir}/B_kg_dense.json"))
    ctrl = [q for q in qids if q not in dq][:20]
    chk = json.load(open(f"{a.run_dir}/B_kg_dense.info.json"))
    G = ["## Hash-seed non-determinism in KG2RAG mode", "",
         "For the thesis limitations. The KG2RAG postprocessors (KG expansion, GraphFilter) iterate Python sets of strings, "
         "so the chunks they select depend on the per-process string-hash seed (PYTHONHASHSEED; random per process unless set). "
         "The pipeline code is unchanged; the seed was never recorded for the earlier runs.", "",
         f"- Wrapper check (unrecorded, random hash seed): the dense KG rerun `B_kg_dense.json` vs saved `dev_kg_dense_hardB_entsib.json`: "
         f"identical seed docs {chk['seeds_match']}/200, identical answers **{chk['identical_answers']}/200**, identical supporting chunks "
         f"{chk['identical_sp']}/200. The KG files of the dev pools were unchanged (0 of 4,213 modified after the dev run).",
         f"- Frozen KG chain only (`tools/kg_hashseed_check.py`, no LLM; dense seeds → entity+siblings → GraphFilter → Naive), "
         f"on the {len(dq)} questions whose supporting chunks differed plus {len(ctrl)} control questions:", "",
         f"| PYTHONHASHSEED | differing q: = saved run (of {len(dq)}) | differing q: = unrecorded-seed rerun (of {len(dq)}) | controls: = saved run (of {len(ctrl)}) |",
         "|---|---|---|---|"]
    for s in (0, 1, 2):
        o = json.load(open(f"{H}/kgchain_h{s}.json"))
        G.append(f"| {s} | {sum(o[q] == saved_kg['sp'][q] for q in dq)} | {sum(o[q] == rerun['sp'][q] for q in dq)} | "
                 f"{sum(o[q] == saved_kg['sp'][q] for q in ctrl)} |")
    o0, o0b = json.load(open(f"{H}/kgchain_h0.json")), json.load(open(f"{H}/kgchain_h0_repeat.json"))
    G += ["", f"- Same seed twice (PYTHONHASHSEED = 0, two processes): identical on {sum(o0[q] == o0b[q] for q in o0)}/{len(o0)} questions, "
          "so a fixed seed makes KG mode deterministic.", ""]
    G += ["- Full dense KG2RAG answer runs under PYTHONHASHSEED 0–4 (this report):", "",
          "| PYTHONHASHSEED | strict SAcc | normalised SAcc | LAcc | ROUGE-2 F1 | identical answers vs saved run |", "|---|---|---|---|---|---|"]
    for j, h in enumerate(HS):
        G.append(f"| {h} | {KGV['s']['dense'][j]:.3f} | {KGV['n']['dense'][j]:.3f} | {KGV['l']['dense'][j]:.3f} | {KGV['r']['dense'][j]:.3f} | "
                 f"{info[f'B_kg_dense_h{h}']['identical_answers']}/200 |")
    sv = per_q(f"{a.saved_dir}/dev_kg_dense_hardB_entsib.json")
    ru = per_q(f"{a.run_dir}/B_kg_dense.json")
    G.append(f"| saved run (unrecorded) | {mean_of(sv, 's')[0]:.3f} | {mean_of(sv, 'n')[0]:.3f} | {mean_of(sv, 'l')[0]:.3f} | {mean_of(sv, 'r')[0]:.3f} | — |")
    G.append(f"| rerun 2026-11-22 (unrecorded) | {mean_of(ru, 's')[0]:.3f} | {mean_of(ru, 'n')[0]:.3f} | {mean_of(ru, 'l')[0]:.3f} | {mean_of(ru, 'r')[0]:.3f} | {chk['identical_answers']}/200 |")
    ds = KGV["s"]["dense"]
    ans = {h: json.load(open(f"{a.run_dir}/B_kg_dense_h{h}.json"))["answer"] for h in HS}
    pair = [sum(ans[x][q] == ans[y][q] for q in qids) for i, x in enumerate(HS) for y in HS[i + 1:]]
    G += ["", f"Dense strict SAcc across seeds 0–4: mean {st.mean(ds):.3f}, SD {st.stdev(ds):.3f}, range {min(ds):.3f}–{max(ds):.3f} "
          f"({100 * (max(ds) - min(ds)):.1f} points). Identical answers between seed pairs: {min(pair)}–{max(pair)}/200. "
          "Plain mode has no such sets and reproduces the saved runs 200/200, so the effect is confined to KG mode. The earlier "
          "KG-mode dev and test runs are single draws from this spread.", ""]
    with open(md, "a") as f:
        f.write("\n".join(L + G) + "\n")
    json.dump(dict(meta=dict(commit=commit, info=info), perq=R, kg_by_seed=KG, tests=tests), open(f"{a.run_dir}/perq.json", "x"))
    stage("score written")
    print("\n".join(L + G))


def main():
    M = "/media/gsk/disk4t/amber/projects/KG2RAG"
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("seeds", "answers", "score"), required=True)
    p.add_argument("--run", choices=tuple(RUNS))
    p.add_argument("--rerank_bs", type=int, default=8)
    p.add_argument("--report", default=f"{M}/output/bioasq/lexical/answers/q1splade_full_dev.md")
    p.add_argument("--run_dir", default=f"{M}/output/bioasq/lexical/answers/q1splade_full")
    p.add_argument("--ans_dir", default=f"{M}/output/bioasq/lexical/answers")
    p.add_argument("--lex_dir", default=f"{M}/output/bioasq/lexical")
    p.add_argument("--open_dir", default=f"{M}/output/bioasq/open")
    p.add_argument("--saved_dir", default=f"{M}/output/bioasq/thesis2")
    p.add_argument("--kg_dir", default=f"{M}/data/bioasq/kgs/extract_subkgs_hard")
    p.add_argument("--data_dir", default="../data/bioasq")
    p.add_argument("--reranker", default=f"{M}/model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    if a.stage == "answers" and not a.run:
        p.error("--run is required for --stage answers")
    commit = git_commit(os.path.dirname(os.path.abspath(__file__)))
    dev = json.load(open(f"{a.data_dir}/dev_200.json"))
    stage(f"q1splade_full_dev stage={a.stage} run={a.run} commit={commit}")
    {"seeds": stage_seeds, "answers": stage_answers, "score": stage_score}[a.stage](a, dev, commit)


if __name__ == "__main__":
    main()
