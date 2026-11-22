"""Weak-embedder condition, Phase 1 (seed level only; GPU encoders, no LLM, no vLLM). Dev only (dev_200.json; never
reads test_1400.json). From code/:
    python tools/embedders_dev.py            # writes output/bioasq/embedders/{embedders_seeds.json, cache/}, appends tables

Pre-declared bar (top of output/bioasq/embedders/embedders_dev.md, written before computing):
    "An embedder E earns an answer run if, on Setting B AND open retrieval, the best hybrid (E+BM25 RRF, E+S1 SPLADE RRF,
    or E+Q1-SPLADE RRF) beats E alone on answer-bearing Hit@10 by >= 3 points with gains > losses in both settings."

Embedders E:
  mxbai    mixedbread-ai/mxbai-embed-large-v1 (reference; = KG2RAG's mxbai-embed-large) via the pipeline's loader
           (llama_index HuggingFaceEmbedding as kg_rag_distractor.init_models: no query instruction, normalised, cosine)
  minilm   sentence-transformers/all-MiniLM-L6-v2, same loader (no instruction; max_seq_length 256 from the model)
  bgesmall BAAI/bge-small-en-v1.5, same loader (llama_index adds its BGE query instruction
           "Represent this question for searching relevant passages: " automatically, exactly as an answer run with
           --embed_model BAAI/bge-small-en-v1.5 would)
  medcpt   ncbi/MedCPT-Query-Encoder (questions, max_length 64) / ncbi/MedCPT-Article-Encoder (passages as
           [title, text] with an empty title, max_length 512), [CLS] embeddings, inner product (model-card usage)
Lexical sides (unchanged from Phase 1/2): BM25 = L0 (rank_bm25 BM25Okapi over retrievers.tokenize; open: the cached
  output/bioasq/open/bm25.pkl), S1 = SPLADE on the question, Q1-SPLADE = SPLADE on "question pseudo-passage" with the
  cached q1_generations_dev.json (lexical_phase2.Splade8; pool texts encoded as in Phase 2; open: splade_open_csr.npz).
Ranking: Setting B = the pipeline's per-question pools; HF embedders' dense scores via the pipeline's own VectorStoreIndex +
  HybridAlphaRetriever.dense_scores (MedCPT: inner product of its encoders); (bioasq_candidates + build_chunks with distractors_hard15.json,
  dedup_chunks), order (-score, tie_break_key(qid, chunk id)) as retrievers._top_k, RRF k = 60 over scores_to_ranks
  (min ranks) as RRFRetriever; doc-level answer-bearing Hit@k / MRR@10 as the seed tables (evaluate.answer_bearing_docs,
  145 q). Open = the 46,242-passage corpus (MD5-de-duplicated), ranked_top (-score, tie_break_key(qid, passage id)),
  RRF over minrank; containment answer-bearing labels (146 q). E alone needs no normalisation (min-max is monotone).
Checks before any table is written: mxbai rows reproduce the Phase 2 per-question top-10s (closed: dense, rrf_L0,
  rrf_S1, rrf_Q1s; open: the same) and Q1-SPLADE pool scores reproduce q1splade_full/seeds.json.
Never overwrites (outputs opened with "x"; caches are only written if absent).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402

M = "/media/gsk/disk4t/amber/projects/KG2RAG"
O = f"{M}/output/bioasq/embedders"
REP = f"{O}/embedders_dev.md"
LEX = f"{M}/output/bioasq/lexical"
OPEN = f"{M}/output/bioasq/open"
EMB = {"mxbai": "mixedbread-ai/mxbai-embed-large-v1", "minilm": "sentence-transformers/all-MiniLM-L6-v2",
       "bgesmall": "BAAI/bge-small-en-v1.5", "medcpt": "ncbi/MedCPT-Query-Encoder + ncbi/MedCPT-Article-Encoder"}
ENAME = {"mxbai": "mxbai-embed-large-v1 (reference)", "minilm": "all-MiniLM-L6-v2", "bgesmall": "bge-small-en-v1.5", "medcpt": "MedCPT"}
METH = ("alone", "bm25", "s1", "q1s")
MNAME = {"alone": "E alone", "bm25": "E+BM25 RRF", "s1": "E+S1 SPLADE RRF", "q1s": "E+Q1-SPLADE RRF"}
KS = (1, 5, 10)


def stage(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


class HFEnc:
    """The pipeline's own loader (kg_rag_distractor.init_models)."""

    def __init__(self, name, bs):
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        self.m = HuggingFaceEmbedding(model_name=name, device="cuda", **({"embed_batch_size": bs} if bs else {}))

    def q(self, texts):
        return np.asarray([self.m.get_query_embedding(t) for t in texts], dtype=np.float32)

    def p(self, texts):
        return np.asarray(self.m.get_text_embedding_batch(texts, show_progress=False), dtype=np.float32)


class MedCPT:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.t = torch
        self.qt, self.qm = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder"), AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").cuda().eval()
        self.at, self.am = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder"), AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder").cuda().eval()

    def _run(self, tok, mdl, batch, **kw):
        with self.t.no_grad():
            enc = tok(*batch, truncation=True, padding=True, return_tensors="pt", **kw).to("cuda")
            return mdl(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()

    def q(self, texts, bs=64):
        return np.concatenate([self._run(self.qt, self.qm, ([*texts[i:i + bs]],), max_length=64) for i in range(0, len(texts), bs)])

    def p(self, texts, bs=64):
        return np.concatenate([self._run(self.at, self.am, ([["", x] for x in texts[i:i + bs]],), max_length=512)
                               for i in range(0, len(texts), bs)])


def encoder(e):
    if e == "medcpt":
        return MedCPT()
    return HFEnc(EMB[e], None if e == "mxbai" else 64)  # open corpus batch; Setting B uses the pipeline's VectorStoreIndex path


def main():
    import pickle
    import scipy.sparse as sp
    import kg_rag_distractor as K
    from lexical_dev import minrank
    from lexical_phase2 import Splade8
    from open_step0 import load_corpus, ranked_top
    from retrievers import dedup_chunks, scores_to_ranks, tie_break_key, tokenize
    from rank_bm25 import BM25Okapi

    me = os.path.abspath(__file__)
    git = lambda *c: subprocess.run(["git", *c], cwd=os.path.dirname(me), capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/embedders_dev.py before producing results")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    out = f"{O}/embedders_seeds.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    rep = open(REP).read()
    if "Pre-declared bar" not in rep or "## Results" in rep:
        sys.exit("report must hold the bar and no results")
    os.makedirs(f"{O}/cache", exist_ok=True)
    dev = json.load(open("../data/bioasq/dev_200.json"))
    qids = [str(q["id"]) for q in dev]
    gen = json.load(open(f"{LEX}/q1_generations_dev.json"))["generations"]
    P2 = json.load(open(f"{LEX}/lexical_dev_phase2_perq.json"))
    S = json.load(open(f"{M}/output/bioasq/lexical/answers/q1splade_full/seeds.json"))

    # ---------------- Setting B pools + lexical sides
    stage("Setting B: pools (pipeline bioasq_candidates / build_chunks / dedup_chunks)")
    lookup, all_ids = K.load_ragmini_corpus()
    dist = json.load(open("../data/bioasq/distractors_hard15.json"))
    pools = {}
    for q in dev:
        _, dc, _, _ = K.build_chunks(K.bioasq_candidates(q, lookup, all_ids, 15, saved=dist), {})
        raw = list(dc)  # as process_sample: VectorStoreIndex gets the un-deduplicated chunks
        dc = dedup_chunks(dc)
        pools[str(q["id"])] = dict(ids=[n.id_ for n in dc], texts=[n.text for n in dc], raw=raw)
    splade = Splade8()
    uniq = sorted({t for p in pools.values() for t in p["texts"]})
    row = {t: i for i, t in enumerate(uniq)}
    Mp = splade.encode(uniq, desc="splade pools")
    S1q = splade.encode([q["body"] for q in dev])
    Q1q = splade.encode([f"{q['body']} {gen[str(q['id'])]}" for q in dev])
    lexB = {}
    q1chk = 0
    for j, q in enumerate(dev):
        qid, p = str(q["id"]), pools[str(q["id"])]
        Mq = Mp[[row[t] for t in p["texts"]]]
        lexB[qid] = dict(bm25=list(BM25Okapi([tokenize(t) for t in p["texts"]]).get_scores(tokenize(q["body"]))),
                         s1=np.asarray((Mq @ S1q[j].T).todense()).ravel().tolist(),
                         q1s=np.asarray((Mq @ Q1q[j].T).todense()).ravel().tolist())
        ref = S["lex"][qid]
        q1chk += np.allclose([ref[c] for c in p["ids"]], lexB[qid]["q1s"], rtol=1e-5, atol=1e-6)
    stage(f"Setting B Q1-SPLADE pool scores = q1splade_full seeds.json: {q1chk}/200")

    # ---------------- open lexical sides
    stage("open: corpus, BM25 (bm25.pkl), SPLADE (splade_open_csr.npz)")
    corpus, _ = load_corpus(f"{OPEN}/corpus.jsonl")
    ids, texts = [c["id"] for c in corpus], [c["text"] for c in corpus]
    bm25 = pickle.load(open(f"{OPEN}/bm25.pkl", "rb"))
    S_open = sp.load_npz(f"{LEX}/splade_open_csr.npz")
    labels = json.load(open(f"{OPEN}/labels_dev.json"))["labels"]
    lexO = {}
    for j, q in enumerate(dev):
        qid = str(q["id"])
        lexO[qid] = dict(bm25=np.asarray(bm25.get_scores(tokenize(q["body"])), dtype=np.float64),
                         s1=np.asarray((S_open @ S1q[j].T).todense()).ravel(), q1s=np.asarray((S_open @ Q1q[j].T).todense()).ravel())
    del splade

    def topB(qid, scores):
        p = pools[qid]
        return [p["ids"][i] for i in sorted(range(len(scores)), key=lambda i: (-scores[i], tie_break_key(qid, p["ids"][i])))[:10]]

    def rrfB(a, b):
        ra, rb = scores_to_ranks(list(a)), scores_to_ranks(list(b))
        return [1.0 / (60 + x) + 1.0 / (60 + y) for x, y in zip(ra, rb)]

    abd = {str(q["id"]): E.answer_bearing_docs(q) for q in dev}
    labB = [q for q in qids if abd[q]]
    labO = [q for q in qids if labels[q]["containment_ab"]]
    abO = {q: set(labels[q]["containment_ab"]) for q in qids}

    def doc_list(cids):
        return list(dict.fromkeys(c.split("##")[0] for c in cids))

    def metB(qid, top):
        return dict(hit={k: E.hit_rate_at_k(doc_list(top[:k]), abd[qid], k) for k in KS}, rr=E.retrieval_mrr(doc_list(top), abd[qid]))

    def metO(qid, top):
        return dict(hit={k: int(any(i in abO[qid] for i in top[:k])) for k in KS},
                    rr=next((1.0 / r for r, i in enumerate(top, 1) if i in abO[qid]), 0.0))

    R = {"B": {}, "open": {}}
    lists = {"B": {}, "open": {}}
    # lexical alone (embedder-independent)
    for lx in ("bm25", "s1", "q1s"):
        lists["B"][f"lex_{lx}"] = {q: topB(q, lexB[q][lx]) for q in qids}
        lists["open"][f"lex_{lx}"] = {q: ranked_top(lexO[q][lx], ids, q, 10) for q in qids}
    chk = {}
    for e in ("mxbai", "minilm", "bgesmall", "medcpt"):
        stage(f"{e}: encoding ({EMB[e]})")
        enc = encoder(e)
        Qe = enc.q([q["body"] for q in dev])
        cpath = f"{O}/cache/open_{e}.npy"
        if e == "mxbai":
            Pe = np.load(f"{OPEN}/corpus_emb.npy")
        elif os.path.exists(cpath):
            Pe = np.load(cpath)
        else:
            t0 = time.time()
            Pe = enc.p(texts)
            np.save(cpath, Pe)
            stage(f"{e}: encoded the open corpus {Pe.shape} in {time.time() - t0:.0f} s -> {cpath}")
        if e == "medcpt":
            bpath = f"{O}/cache/settingB_{e}.npy"
            if os.path.exists(bpath):
                Be = np.load(bpath)
            else:
                Be = enc.p(uniq)
                np.save(bpath, Be)
            denseB = {str(q["id"]): [float(x) for x in Be[[row[t] for t in pools[str(q["id"])]["texts"]]] @ Qe[j]] for j, q in enumerate(dev)}
        else:  # the pipeline's own dense path: VectorStoreIndex over the pool + HybridAlpha (alpha 1) dense_scores
            from llama_index.core import Settings, VectorStoreIndex
            from retrievers import HybridAlphaRetriever
            Settings.embed_model = enc.m
            denseB = {}
            for q in dev:
                p = pools[str(q["id"])]
                r = HybridAlphaRetriever(VectorStoreIndex(p["raw"], show_progress=False), p["raw"], 10, alpha=1.0, qid=q["id"])
                assert [n.id_ for n in r.doc_chunks] == p["ids"]
                denseB[str(q["id"])] = r.dense_scores(q["body"])
        del enc
        for meth in METH:
            lists["B"][f"{e}_{meth}"], lists["open"][f"{e}_{meth}"] = {}, {}
        for j, q in enumerate(dev):
            qid = str(q["id"])
            dB = denseB[qid]
            lists["B"][f"{e}_alone"][qid] = topB(qid, dB)
            for lx in ("bm25", "s1", "q1s"):
                lists["B"][f"{e}_{lx}"][qid] = topB(qid, rrfB(dB, lexB[qid][lx]))
            dO = Pe @ Qe[j]
            lists["open"][f"{e}_alone"][qid] = ranked_top(dO, ids, qid, 10)
            rd = minrank(dO)
            for lx in ("bm25", "s1", "q1s"):
                lists["open"][f"{e}_{lx}"][qid] = ranked_top(1.0 / (60 + rd) + 1.0 / (60 + minrank(lexO[qid][lx])), ids, qid, 10)
        if e == "mxbai":  # reproduce Phase 2 per-question top-10s
            for mine, p2 in (("alone", "dense"), ("bm25", "rrf_L0"), ("s1", "rrf_S1"), ("q1s", "rrf_Q1s")):
                c = P2["closed"][p2]; o = P2["open"][p2]
                chk[f"B_{mine}"] = (sum(lists["B"][f"mxbai_{mine}"][q] == c[q]["top10"] for q in c), len(c))
                chk[f"open_{mine}"] = (sum([ids[i] for i in lists["open"][f"mxbai_{mine}"][q]] == o[q]["top10"] for q in o), len(o))
            stage(f"mxbai vs Phase 2 top-10s: {chk}")
            if any(a != b for a, b in chk.values()) or q1chk != 200:
                sys.exit("mxbai reference does not reproduce Phase 2; stopping before any table")
    for name, L_ in lists["B"].items():
        R["B"][name] = {q: metB(q, L_[q]) for q in labB}
    for name, L_ in lists["open"].items():
        R["open"][name] = {q: metO(q, L_[q]) for q in labO}

    # ---------------- tables
    def agg(st, name, base=None):
        r = R[st][name]; qs = list(r)
        cells = []
        for k in KS:
            h = sum(r[q]["hit"][k] for q in qs) / len(qs)
            if base:
                b = R[st][base]
                g = sum(r[q]["hit"][k] > b[q]["hit"][k] for q in qs); l = sum(r[q]["hit"][k] < b[q]["hit"][k] for q in qs)
                cells.append(f"{h:.3f} (+{g}/−{l})")
            else:
                cells.append(f"{h:.3f}")
        return cells, sum(r[q]["rr"] for q in qs) / len(qs)

    L = ["## Results", "",
         f"Code: `code/tools/embedders_dev.py` at commit `{commit}` (branch feat/embedders). Encoders on the GPU, no LLM. "
         f"Checks: mxbai rows = Phase 2 per-question top-10s: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in chk.items())
         + f"; Setting B Q1-SPLADE pool scores = q1splade_full/seeds.json {q1chk}/200. Embedding caches: `output/bioasq/embedders/cache/` "
         "(open corpus, 46,242 × d, and the 5,026 unique Setting B pool passages; mxbai open = `output/bioasq/open/corpus_emb.npy`).", ""]
    oracle = {}
    for st, title, n in (("B", "Setting B (hard distractors; doc-level answer-bearing", len(labB)), ("open", "Open retrieval (46,242 passages; containment answer-bearing", len(labO))):
        L += [f"### {title}, {n} questions)", "",
              "Cells: Hit@k (+gains / −losses vs E alone). Oracle = per question, E alone OR BM25 alone hits at 10.", "",
              "| Embedder | Seeds | Hit@1 | Hit@5 | Hit@10 | MRR@10 | oracle E-or-BM25 Hit@10 |", "|---|---|---|---|---|---|---|"]
        for e in ("mxbai", "minilm", "bgesmall", "medcpt"):
            for meth in METH:
                cells, mrr = agg(st, f"{e}_{meth}", None if meth == "alone" else f"{e}_alone")
                orc = ""
                if meth == "alone":
                    a, b = R[st][f"{e}_alone"], R[st]["lex_bm25"]
                    oracle[(st, e)] = sum(max(a[q]["hit"][10], b[q]["hit"][10]) for q in a) / len(a)
                    orc = f"{oracle[(st, e)]:.3f}"
                L.append(f"| {ENAME[e] if meth == 'alone' else ''} | {MNAME[meth]} | {' | '.join(cells)} | {mrr:.3f} | {orc} |")
        for lx, nm in (("bm25", "BM25 alone"), ("s1", "S1 SPLADE alone"), ("q1s", "Q1-SPLADE alone")):
            cells, mrr = agg(st, f"lex_{lx}")
            L.append(f"| (lexical) | {nm} | {' | '.join(cells)} | {mrr:.3f} | |")
        L.append("")

    L += ["### Bar check (pre-declared)", "",
          "Δ = hybrid − E alone, Hit@10 points; g / l = gains / losses. Passes = Δ ≥ 3 and g > l in BOTH settings.", "",
          "| Embedder | Hybrid | Setting B Δ (g / l) | Open Δ (g / l) | passes |", "|---|---|---|---|---|"]
    verdict = {}
    for e in ("mxbai", "minilm", "bgesmall", "medcpt"):
        best = None
        for meth in ("bm25", "s1", "q1s"):
            res = []
            for st in ("B", "open"):
                a, h = R[st][f"{e}_alone"], R[st][f"{e}_{meth}"]
                d = 100 * (sum(h[q]["hit"][10] for q in h) - sum(a[q]["hit"][10] for q in a)) / len(a)
                g = sum(h[q]["hit"][10] > a[q]["hit"][10] for q in a); l = sum(h[q]["hit"][10] < a[q]["hit"][10] for q in a)
                res.append((d, g, l))
            ok = all(d >= 3 and g > l for d, g, l in res)
            if ok and (best is None or min(r[0] for r in res) > best[1]):
                best = (meth, min(r[0] for r in res))
            L.append(f"| {ENAME[e]} | {MNAME[meth]} | {res[0][0]:+.1f} ({res[0][1]} / {res[0][2]}) | {res[1][0]:+.1f} ({res[1][1]} / {res[1][2]}) | {'yes' if ok else 'no'} |")
        verdict[e] = best
    L += ["", "**Verdict:** " + "; ".join(f"{ENAME[e]}: " + (f"earns an answer run with {MNAME[v[0]]}" if v else "does not earn an answer run")
                                         for e, v in verdict.items()) + ".", "",
          "### Mining confound (read before interpreting Setting B)", "",
          "Setting B's 15 hard distractors per question were mined (`preprocess/make_hard_distractors.py`, f481455) from rag-mini-bioasq "
          "with the pipeline's own two rankers on the question body: BM25 (L0) and mxbai-embed-large-v1 (7–8 picks each), after the "
          "leakage / answerability filters. So in Setting B the distractors are, by construction, the passages mxbai and BM25 rank "
          "highest: mxbai and BM25 face their own hardest negatives, while MiniLM, bge-small and MedCPT face negatives chosen "
          "against other rankers. Their Setting B scores are therefore not on equal terms with mxbai's (they are favoured), and every "
          "E+BM25 hybrid inherits BM25's adversarial distractors. SPLADE (S1 / Q1-SPLADE) was not used in mining. The open-retrieval "
          "corpus is not mined (all rag-mini + all gold snippets), so open retrieval is the cleaner comparison across embedders; the "
          "bar requires both settings, so a hybrid gain that only appears in Setting B does not pass.", ""]
    json.dump(dict(meta=dict(commit=commit, checks={k: list(v) for k, v in chk.items()}, q1chk=q1chk, oracle={f"{a}_{b}": v for (a, b), v in oracle.items()},
                             verdict=verdict), lists={st: {k: ({q: (v if st == "B" else [ids[i] for i in v]) for q, v in L_.items()}) for k, L_ in lists[st].items()} for st in lists},
                   perq=R), open(out, "x"))
    with open(REP, "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
