"""Plain-mode answer-level dev run in OPEN retrieval (k = 10). Dev only (dev_200.json). From code/:
    python tools/open_answer_dev.py --stage seeds    # GPU (mxbai + SPLADE), no vLLM
    python tools/open_answer_dev.py --stage answers  # vLLM on :8000 + bge-reranker-large
    python tools/open_answer_dev.py --stage score    # CPU

Pre-declared bar (top of <out_dir>/open_answer_dev.md, written before anything was computed):
    "Primary comparison: arm 5 vs arm 1 on strict SAcc; also normalised SAcc and LAcc; McNemar + Holm
    over arms 2-6 vs dense. Seed Hit@10 gains alone are not sufficient."

Arms (top-10 from the shared open corpus of tools/open_step0.py; ranking, fusion, (k1, b) and SPLADE
exactly as tools/lexical_phase2.py, incl. SPLADE query batches of 8):
  1 dense   2 dense+S1 RRF   3 S1   4 DAT dense/S1 (cached judge_open_S1.json, DAT rule)
  5 dense+Q1-SPLADE RRF (primary)   6 dense+Q1-BM25 RRF   (Q1 = cached q1_generations_dev.json)
  check: closed Setting B dense seeds (pipeline), through the same wrapper -> compared with the saved
         dev_plain_dense_hardB.json answers (equivalence check of the wrapper, not an arm).
Reader: the frozen plain path of kg_rag_distractor.py, unchanged objects: init_models (Llama-3.1-8B-Instruct
via vLLM, temperature 0, max_tokens 256, timeout 200), FlagReranker bge-reranker-large (batch 8),
RerankPostProcessor(top-10) -> NaivePostprocessor('bioasq') -> util.kg_response_synthesizer COMPACT with
QA_PROMPT, RetrieverQueryEngine; a fixed retriever returns the arm's 10 seed passages. Node ids keep the
pipeline's "doc_key##chunk_key" form so NaivePostprocessor groups passages of one article as in the
pipeline: rag-mini passages "ragmini_<pmid>##ragmini_<pmid>", gold passages
"http___www.ncbi.nlm.nih.gov_pubmed_<pmid>##<corpus id>".
Scoring: strict SAcc / LAcc = evaluate.py (factoid_scores on parse_response); normalised SAcc =
tools/normalised_sacc.py (c0d9ce8, strict OR the two rules), over all 200 questions; McNemar exact,
Holm over arms 2-6 vs dense separately per metric.
Pre-answer analysis (seeds stage, appended before any answer exists): Q1 pseudo-passages containing a
gold exact answer (evaluate.normalize on both sides, substring, any synonym), and arms 5 / 6 open
Hit@10 gains / losses vs dense split by contains-answer.
Never overwrites: seeds file, answer files (a leftover .partial stops the run), report sections.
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

ARMS = ("dense", "rrf_S1", "S1", "dat_S1", "rrf_Q1s", "rrf_Q1b")
ARM_NAME = {"dense": "1 dense", "rrf_S1": "2 dense+S1 RRF", "S1": "3 S1 alone", "dat_S1": "4 DAT dense/S1",
            "rrf_Q1s": "5 dense+Q1-SPLADE RRF (primary)", "rrf_Q1b": "6 dense+Q1-BM25 RRF", "check": "check: closed B dense"}
BAR_LINE = ('**Pre-declared bar (written before computing anything):** "Primary comparison: arm 5 vs arm 1 on strict SAcc; '
            'also normalised SAcc and LAcc; McNemar + Holm over arms 2–6 vs dense. Seed Hit@10 gains alone are not sufficient."')


def stage(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def git_commit(here):
    git = lambda *c: subprocess.run(["git", *c], cwd=here, capture_output=True, text=True)
    me = os.path.abspath(__file__)
    if git("diff", "--quiet", "HEAD", "--", me).returncode or git("ls-files", "--error-unmatch", me).returncode:
        sys.exit("commit tools/open_answer_dev.py before producing results")
    return git("rev-parse", "--short", "HEAD").stdout.strip()


def contains_answer(text, q):
    t = E.normalize(text)
    return any(E.normalize(a) and E.normalize(a) in t for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g]))


# ------------------------------------------------------------------ stage: seeds
def stage_seeds(a, dev, commit):
    import pickle
    from collections import Counter
    import scipy.sparse as sp
    import lexical_dev as LD
    from lexical_dev import SparseBM25, bio_tokens, minrank
    from lexical_phase2 import Splade8, decide
    from open_step0 import get_embed, load_corpus, ranked_top
    from retrievers import tokenize  # noqa: F401
    from pools import doc_key_from_url

    seeds_path, md = f"{a.out_dir}/open_seeds_dev.json", f"{a.out_dir}/open_answer_dev.md"
    if os.path.exists(seeds_path):
        sys.exit(f"refusing to overwrite {seeds_path}")
    rep = open(md).read()
    if BAR_LINE not in rep or "## Pre-answer analysis" in rep:
        sys.exit(f"{md}: must contain the bar and no pre-answer section yet")
    P2 = json.load(open(f"{a.lex_dir}/lexical_dev_phase2_perq.json"))
    K1, B = P2["meta"]["k1"], P2["meta"]["b"]
    gen = json.load(open(f"{a.lex_dir}/q1_generations_dev.json"))["generations"]
    judge = json.load(open(f"{a.lex_dir}/judge_open_S1.json"))["scores"]
    choice = decide(judge)
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)

    # ---- pre-answer analysis (Q1 contains-answer; arms 5/6 Hit@10 split)
    ca = {q: contains_answer(gen[q], gold[q]) for q in qids}
    op = P2["open"]
    lab = list(op["dense"])  # 146 questions with containment answer-bearing labels
    L = ["## Pre-answer analysis (seed level; computed before any answer run)", "",
         f"Code: `code/tools/open_answer_dev.py` at commit `{commit}`; inputs from `lexical_dev_phase2_perq.json` "
         f"(Phase 2, 597b003) and `q1_generations_dev.json`.", "",
         "### Q1 pseudo-passages that contain the gold exact answer", "",
         "Match = `evaluate.normalize` on both sides, gold synonym is a substring of the pseudo-passage.", "",
         f"- All 200 dev questions: **{sum(ca.values())}/200 ({100 * sum(ca.values()) / 200:.1f}%)**.",
         f"- The {len(lab)} open-labelled questions: {sum(ca[q] for q in lab)}/{len(lab)} "
         f"({100 * sum(ca[q] for q in lab) / len(lab):.1f}%).", "",
         "### Open Hit@10 gains / losses vs dense, split by contains-answer", "",
         f"Over the {len(lab)} open-labelled questions (containment answer-bearing). Gain = arm hits, dense misses.", "",
         "| Arm | Subset | n | dense Hit@10 | arm Hit@10 | gains | losses | net |", "|---|---|---|---|---|---|---|---|"]
    split = {}
    for arm in ("rrf_Q1s", "rrf_Q1b"):
        for name, sub in (("contains answer", [q for q in lab if ca[q]]), ("no answer", [q for q in lab if not ca[q]]), ("all", lab)):
            d = {q: op["dense"][q]["hit"]["10"] for q in sub}
            m = {q: op[arm][q]["hit"]["10"] for q in sub}
            g, l = sum(m[q] > d[q] for q in sub), sum(m[q] < d[q] for q in sub)
            split[f"{arm}/{name}"] = dict(n=len(sub), gains=g, losses=l)
            L.append(f"| {ARM_NAME[arm]} | {name} | {len(sub)} | {sum(d.values()) / max(len(sub), 1):.3f} | "
                     f"{sum(m.values()) / max(len(sub), 1):.3f} | {g} | {l} | {g - l:+d} |")
    L.append("")
    stage("pre-answer analysis computed: " + json.dumps(split))

    # ---- open seeds for all 200 questions
    embed = get_embed("cuda")
    splade = Splade8()
    corpus, _ = load_corpus(f"{a.open_dir}/corpus.jsonl")
    ids, texts = [x["id"] for x in corpus], [x["text"] for x in corpus]
    P = np.load(f"{a.open_dir}/corpus_emb.npy")
    S_open = sp.load_npz(f"{a.lex_dir}/splade_open_csr.npz")
    stage("building L2 index over the open corpus")
    bm_l2 = SparseBM25([bio_tokens(t) for t in texts], k1=K1, b=B)
    S_q = splade.encode([q["body"] for q in dev])
    Q1s_q = splade.encode([f"{q['body']} {gen[str(q['id'])]}" for q in dev])
    lists = {arm: {} for arm in ARMS}
    for j, q in enumerate(dev):
        qid = str(q["id"])
        dense = P @ np.asarray(embed.get_query_embedding(q["body"]), dtype=np.float32)
        rd = minrank(dense)
        s1 = np.asarray((S_open @ S_q[j].T).todense()).ravel()
        q1s = np.asarray((S_open @ Q1s_q[j].T).todense()).ravel()
        q1b = bm_l2.scores(Counter(bio_tokens(q["body"], query=True) + bio_tokens(gen[qid], query=True)))
        fuse = lambda s: 1.0 / (60 + rd) + 1.0 / (60 + minrank(s))
        lists["dense"][qid] = ranked_top(dense, ids, qid, 10)
        lists["S1"][qid] = ranked_top(s1, ids, qid, 10)
        lists["rrf_S1"][qid] = ranked_top(fuse(s1), ids, qid, 10)
        lists["rrf_Q1s"][qid] = ranked_top(fuse(q1s), ids, qid, 10)
        lists["rrf_Q1b"][qid] = ranked_top(fuse(q1b), ids, qid, 10)
        lists["dat_S1"][qid] = lists["S1"][qid] if choice[qid] == "lex" else lists["dense"][qid]
    chk = {arm: sum([ids[i] for i in lists[arm][q]] == op[arm][q]["top10"] for q in lab) for arm in ARMS}
    stage(f"open seeds vs Phase 2 top-10 (of {len(lab)}): {chk}")
    if any(v != len(lab) for v in chk.values()):
        sys.exit("open seeds do not reproduce Phase 2; stopping")

    def node(i):
        c = corpus[i]
        dk = c["id"] if c["source"] == "ragmini" or c.get("pmid") is None else doc_key_from_url(f"http://www.ncbi.nlm.nih.gov/pubmed/{c['pmid']}")
        return [f"{dk}##{c['id']}", texts[i]]
    out = {arm: {q: [node(i) for i in lists[arm][q]] for q in qids} for arm in ARMS}

    # ---- closed Setting B dense seeds for the wrapper equivalence check
    from llama_index.core import Settings, VectorStoreIndex
    from kg_rag_distractor import bioasq_candidates, build_chunks, load_ragmini_corpus, ordered_unique_doc_keys
    from retrievers import build_retriever
    Settings.embed_model = embed
    lookup, all_ids = load_ragmini_corpus()
    dist = json.load(open(f"{LD.D}/distractors_hard15.json"))
    saved = json.load(open(f"{a.saved_dir}/dev_plain_dense_hardB.json"))["seed_docs"]
    out["check"], same = {}, 0
    for q in dev:
        _, dc, _, _ = build_chunks(bioasq_candidates(q, lookup, all_ids, 15, saved=dist), {})
        seeds = build_retriever("dense", VectorStoreIndex(dc, show_progress=False), dc, top_k=10, qid=q["id"]).retrieve(q["body"])
        out["check"][str(q["id"])] = [[n.node.id_, n.node.text] for n in seeds]
        same += ordered_unique_doc_keys(seeds) == saved[str(q["id"])]
    stage(f"closed B dense check seeds vs saved seed_docs: {same}/200")
    if same != 200:
        sys.exit("closed dense seeds do not reproduce; stopping")
    with open(md, "a") as f:  # only after every seed check passed
        f.write("\n".join(L) + "\n")
    stage("pre-answer analysis appended to the report")
    json.dump(dict(meta=dict(commit=commit, k1=K1, b=B, open_check=chk, closed_check=same,
                             dat_switched=sum(v == "lex" for v in choice.values()), q1_contains=ca, split=split),
                   seeds=out), open(seeds_path, "w"))
    stage(f"wrote {seeds_path}")


# ------------------------------------------------------------------ stage: answers
def stage_answers(a, dev, commit):
    import openai
    from types import SimpleNamespace
    from FlagEmbedding import FlagReranker
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore, TextNode
    import kg_rag_distractor as K
    from util.kg_post_processor import NaivePostprocessor, RerankPostProcessor
    from tqdm import tqdm

    seeds = json.load(open(f"{a.out_dir}/open_seeds_dev.json"))["seeds"]
    K.init_models(SimpleNamespace(llm_model=a.llm_model, llm_api_base=a.llm_api_base, llm_timeout=200, max_tokens=256,
                                  embed_model="mixedbread-ai/mxbai-embed-large-v1", device="cuda"))
    reranker = FlagReranker(model_name_or_path=a.reranker, device="cuda", batch_size=8)

    class Fixed(BaseRetriever):
        def __init__(self, items):
            self.items = items
            super().__init__()

        def _retrieve(self, query_bundle):
            return [NodeWithScore(node=TextNode(text=t, id_=i), score=float(10 - r)) for r, (i, t) in enumerate(self.items)]

    for arm in ("check",) + ARMS:
        path = f"{a.out_dir}/{arm}.json"
        if os.path.exists(path):
            stage(f"SKIP {arm} (exists)")
            continue
        if os.path.exists(path + ".partial"):
            sys.exit(f"{path}.partial exists from an earlier attempt; inspect it, then move it away")
        stage(f"START {ARM_NAME[arm]} -> {path}")
        pred, n_fail, t0 = {"answer": {}, "sp": {}, "seed_docs": {}}, 0, time.time()
        for i, q in enumerate(tqdm(dev, desc=arm, mininterval=30, file=sys.stdout)):
            qid, items = str(q["id"]), seeds[arm][str(q["id"])]
            engine = K.RetrieverQueryEngine(
                retriever=Fixed(items),
                response_synthesizer=K.get_response_synthesizer(response_mode=K.ResponseMode.COMPACT,
                                                                text_qa_template=K.PromptTemplate(K.QA_PROMPT)),
                node_postprocessors=[RerankPostProcessor(reranker=reranker, topk=10), NaivePostprocessor(dataset="bioasq")])
            try:
                resp = engine.query(q["body"])
                ans, sup = resp.response, [n.node.id_.split("##") for n in resp.source_nodes]
            except openai.APIError as e:
                stage(f"Sample {qid} failed: {e}")
                ans, sup, n_fail = "", [], n_fail + 1
            pred["answer"][qid], pred["sp"][qid] = ans, sup
            pred["seed_docs"][qid] = list(dict.fromkeys(i.split("##")[0] for i, _ in items))
            if (i + 1) % 20 == 0:
                json.dump(pred, open(path + ".partial", "w"))
        json.dump(pred, open(path, "w"))
        stage(f"DONE  {ARM_NAME[arm]} in {time.time() - t0:.0f} s, failed samples {n_fail}")


# ------------------------------------------------------------------ stage: score
def stage_score(a, dev, commit):
    from scipy.stats import binomtest
    from normalised_sacc import sacc_normalised
    md = f"{a.out_dir}/open_answer_dev.md"
    rep = open(md).read()
    if "## Pre-answer analysis" not in rep or "## Answer-level results" in rep:
        sys.exit(f"{md}: pre-answer section must be present and results absent")
    gold = {str(q["id"]): q for q in dev}
    qids = list(gold)
    meta = json.load(open(f"{a.out_dir}/open_seeds_dev.json"))["meta"]
    P2 = json.load(open(f"{a.lex_dir}/lexical_dev_phase2_perq.json"))["aggregate"]["open"]
    R, ans = {}, {}
    for arm in ("check",) + ARMS:
        pred = json.load(open(f"{a.out_dir}/{arm}.json"))["answer"]
        ans[arm] = pred
        R[arm] = {}
        for q in qids:
            ents = E.parse_response(pred[q])[0]
            s, l, _ = E.factoid_scores(ents, gold[q]["exact_answer"])
            R[arm][q] = dict(s=s, n=sacc_normalised(ents, gold[q]["exact_answer"]), l=l, empty=not pred[q])
    saved = json.load(open(f"{a.saved_dir}/dev_plain_dense_hardB.json"))["answer"]
    eq = dict(identical=sum(ans["check"][q] == saved[q] for q in qids),
              same_strict=sum(R["check"][q]["s"] == E.factoid_scores(E.parse_response(saved[q])[0], gold[q]["exact_answer"])[0] for q in qids),
              strict_check=sum(R["check"][q]["s"] for q in qids) / 200,
              strict_saved=sum(E.factoid_scores(E.parse_response(saved[q])[0], gold[q]["exact_answer"])[0] for q in qids) / 200)

    def mcn(x, y):
        ao = sum(x[q] and not y[q] for q in qids)
        bo = sum(y[q] and not x[q] for q in qids)
        return ao, bo, (binomtest(min(ao, bo), ao + bo, 0.5).pvalue if ao + bo else 1.0)

    tests = {}
    for key in ("s", "n", "l"):
        rows = []
        for arm in ARMS[1:]:
            x = {q: R[arm][q][key] for q in qids}
            y = {q: R["dense"][q][key] for q in qids}
            ao, bo, p = mcn(x, y)
            rows.append(dict(arm=arm, a_only=ao, d_only=bo, p=p))
        order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(rows) - rank) * rows[i]["p"]))
            rows[i]["holm"] = run
        tests[key] = rows
    mean = lambda arm, key: sum(R[arm][q][key] for q in qids) / len(qids)
    L = ["## Answer-level results", "",
         f"Code: `code/tools/open_answer_dev.py` at commit `{commit}` (seeds stage commit `{meta['commit']}`). Reader: frozen plain "
         "path (Llama-3.1-8B-Instruct via vLLM 0.72, temperature 0, max_tokens 256, bge-reranker-large top-10, QA_PROMPT). "
         "200 dev questions; strict SAcc / LAcc = evaluate.py, normalised SAcc = normalised_sacc.py (c0d9ce8).", "",
         "### Checks", "",
         f"- Open seeds of every arm reproduce the Phase 2 top-10 lists: {meta['open_check']} (of 146 labelled questions); "
         f"DAT dense/S1 switched {meta['dat_switched']}/200 to S1.",
         f"- Wrapper equivalence: the closed Setting B dense seeds ({meta['closed_check']}/200 = saved seed docs) through this "
         f"wrapper vs the saved `dev_plain_dense_hardB.json`: identical answer text {eq['identical']}/200, same strict SAcc "
         f"outcome {eq['same_strict']}/200; strict SAcc {eq['strict_check']:.3f} vs saved {eq['strict_saved']:.3f}.",
         "- Empty answers (failed samples): " + ", ".join(f"{arm} {sum(R[arm][q]['empty'] for q in qids)}" for arm in ARMS) + ".", "",
         "### Results (200 questions)", "",
         "| Arm | Strict SAcc | Normalised SAcc | LAcc | Open seed Hit@10 (146) | Open seed MRR@10 |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        sg = P2[arm]
        L.append(f"| {ARM_NAME[arm]} | {mean(arm, 's'):.3f} | {mean(arm, 'n'):.3f} | {mean(arm, 'l'):.3f} | {sg['hit@10']:.3f} | {sg['mrr']:.3f} |")
    L += ["", "### McNemar exact vs dense, Holm over arms 2–6 (separately per metric)", "",
          "Δ = arm − dense in points; arm-only / dense-only = discordant questions.", "",
          "| Metric | Arm | Δ | arm-only / dense-only | p | Holm p |", "|---|---|---|---|---|---|"]
    for key, lab in (("s", "strict SAcc"), ("n", "normalised SAcc"), ("l", "LAcc")):
        for r in tests[key]:
            d = 100 * (mean(r["arm"], key) - mean("dense", key))
            L.append(f"| {lab} | {ARM_NAME[r['arm']]} | {d:+.1f} | {r['a_only']} / {r['d_only']} | {r['p']:.3f} | {r['holm']:.3f} |")
    prim = next(r for r in tests["s"] if r["arm"] == "rrf_Q1s")
    dprim = 100 * (mean("rrf_Q1s", "s") - mean("dense", "s"))
    L += ["", "### Primary comparison (pre-declared)", "",
          f"Arm 5 (dense+Q1-SPLADE RRF) vs arm 1 (dense), strict SAcc: {mean('rrf_Q1s', 's'):.3f} vs {mean('dense', 's'):.3f} "
          f"(Δ {dprim:+.1f} points; {prim['a_only']} arm-only / {prim['d_only']} dense-only; McNemar p = {prim['p']:.3f}, "
          f"Holm p = {prim['holm']:.3f}).", ""]
    with open(md, "a") as f:
        f.write("\n".join(L) + "\n")
    json.dump(dict(meta=dict(commit=commit, equivalence=eq), perq=R, tests=tests), open(f"{a.out_dir}/open_answer_dev_perq.json", "x"))
    stage("score written")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("seeds", "answers", "score"), required=True)
    p.add_argument("--out_dir", default="../output/bioasq/lexical/answers")
    p.add_argument("--lex_dir", default="../output/bioasq/lexical")
    p.add_argument("--open_dir", default="../output/bioasq/open")
    p.add_argument("--saved_dir", default="../output/bioasq/thesis2")
    p.add_argument("--reranker", default="../model/bge-reranker-large")
    p.add_argument("--llm_api_base", default="http://localhost:8000/v1")
    p.add_argument("--llm_model", default="meta-llama/Llama-3.1-8B-Instruct")
    a = p.parse_args()
    commit = git_commit(os.path.dirname(os.path.abspath(__file__)))
    dev = json.load(open(f"{E.__file__.rsplit('/', 1)[0]}/../data/bioasq/dev_200.json"))
    stage(f"open_answer_dev stage={a.stage} commit={commit}")
    {"seeds": stage_seeds, "answers": stage_answers, "score": stage_score}[a.stage](a, dev, commit)


if __name__ == "__main__":
    main()
