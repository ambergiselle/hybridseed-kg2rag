"""Setting B: mine 15 hard distractors per BioASQ question from rag-mini-bioasq.

Query = question body. The pipeline's own two rankers, over the whole (non-empty)
corpus, so each evaluated retriever faces its own hard negatives equally:
BM25 (BM25Okapi on the pipeline's tokenizer, as in retrievers.py) and dense
mxbai-embed-large-v1 (llama_index HuggingFaceEmbedding as configured by
kg_rag_distractor.init_models; normalised embeddings, cosine). Per question:
    MD5(qid) even -> 8 from BM25 + 7 from mxbai;  odd -> 7 from BM25 + 8 from mxbai.
BM25 picks are taken first; mxbai picks skip passages BM25 already took. If a list
runs out, the shortfall is filled from the next-ranked passages of the other list.
Ties are broken by MD5(qid + passage_id).

Leakage filter, applied to every candidate before selection (first match is
recorded as the reason):
    doc     passage is from the same PubMed doc as a gold snippet
    snippet passage contains a gold snippet's normalised text, or more than 50%
            of a gold snippet's unique content words (tokens minus English
            stopwords, scikit-learn's list; punctuation is never a token)
    answer  passage contains an exact-answer string or synonym. Answers and passages
            are normalised the same way (lower-case, thousands separators removed:
            16,569 -> 16569, hyphens -> spaces, punctuation dropped) and matched on
            word boundaries, allowing a plural -s/-es and a trailing unit
            (bp/bps/kb/...). For a number+unit answer the number alone is also
            matched when it has at least 3 digits (16569 bps -> 16569).
    llm     answerability: the generator LLM (vLLM, temperature 0) is given the
            question, the gold exact answer(s) and the passage and asked whether
            the passage contains the answer; "yes" is dropped. It runs on every
            candidate that passes the string filters, before the picks are made.
            Verdicts are cached in --llm_cache (JSONL), so reruns reuse them.

Output: {qid: [passage_id, ...]} for every question of the splits, keys in factoid.json order.
Run from code/preprocess/:
    python make_hard_distractors.py --out ../../data/bioasq/distractors_hard15.json
"""

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # code/
from pools import gold_pmids, skip_empty_passages  # noqa: E402
from retrievers import tokenize  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "bioasq")
DENSE = "mixedbread-ai/mxbai-embed-large-v1"  # the pipeline's --embed_model default
N, DEPTH = 15, 2000  # distractors per question; ranked candidates kept per list


def md5(s):
    return hashlib.md5(str(s).encode("utf-8")).hexdigest()


def norm(s):
    """Lower-case, drop punctuation (as evaluate.normalize), collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def content_words(text):
    """Unique tokens (pipeline tokenizer, so no punctuation) minus English stopwords."""
    return set(tokenize(text)) - ENGLISH_STOP_WORDS


UNITS = ("bp", "bps", "base pair", "base pairs", "basepairs", "kb", "kbp", "kbs", "mb", "mbp",
         "nt", "nts", "aa", "kda", "da")
UNIT_RE = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))


def norm_ans(s):
    """Normalisation for exact-answer matching, applied to answers and passages alike."""
    s = s.lower()
    s = re.sub(r"(?<=\d)[,\u2009\u202f](?=\d{3}(?!\d))", "", s)  # thousands separators
    s = re.sub(r"[\u2010-\u2015-]", " ", s)  # hyphens / dashes -> space
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def exact_answers(q):
    return [a for g in q["exact_answer"] for a in (g if isinstance(g, list) else [g])]


def answer_patterns(q):
    """Compiled patterns for every exact-answer string / synonym of q."""
    pats = set()
    for raw in exact_answers(q):
        a = norm_ans(raw)
        if not a:
            continue
        core = re.sub(rf"\s*(?:{UNIT_RE})$", "", a).strip() or a  # strip a trailing unit
        last = core.split()[-1]
        stem = re.sub(r"(?:es|s)$", "", last) if len(last) > 3 else last  # plural variants
        body = re.escape(core[: len(core) - len(last)] + stem) + r"(?:es|s)?"
        pats.add(rf"(?<!\w){body}(?:\s*(?:{UNIT_RE}))?(?!\w)")
        tok = core.split()
        if re.fullmatch(r"\d+", tok[0]) and len(tok[0]) >= 3 and (len(tok) == 1 or a != core):
            pats.add(rf"(?<!\w){re.escape(tok[0])}(?!\w)")  # number+unit: the number alone
    return [re.compile(p) for p in sorted(pats)]


LLM_PROMPT = ("Question: {q}\nCorrect answer: {a}\n\nPassage:\n{p}\n\n"
              "Does this passage contain the answer to the question? Answer yes or no.")


class Answerability:
    """Asks the generator LLM whether a passage contains the answer; cached JSONL."""

    def __init__(self, cache_path, api_base="http://127.0.0.1:8000/v1",
                 model="meta-llama/Llama-3.1-8B-Instruct", workers=16):
        from openai import OpenAI

        self.client = OpenAI(base_url=api_base, api_key="dummy", timeout=120)
        self.model, self.path = model, cache_path
        self.cache, self.lock = {}, threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.calls = 0
        if cache_path and os.path.exists(cache_path):
            for line in open(cache_path):
                r = json.loads(line)
                self.cache[(r["qid"], r["pid"])] = r["answer"]
        self.fh = open(cache_path, "a") if cache_path else None

    def _ask(self, q, pid, text):
        msg = LLM_PROMPT.format(q=q["body"], a="; ".join(exact_answers(q)), p=text[:4000])
        for attempt in range(3):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": msg}],
                    temperature=0.0, max_tokens=3)
                return (r.choices[0].message.content or "").strip()
            except Exception:  # noqa: BLE001 -- retried, then raised
                if attempt == 2:
                    raise

    def judge(self, q, items):
        """items: [(pid, text)] -> {pid: True if the LLM says the passage has the answer}."""
        qid = str(q["id"])
        todo = [(pid, t) for pid, t in items if (qid, pid) not in self.cache]
        for (pid, _), ans in zip(todo, self.pool.map(lambda x: self._ask(q, *x), todo)):
            with self.lock:
                self.cache[(qid, pid)] = ans
                self.calls += 1
                if self.fh:
                    self.fh.write(json.dumps({"qid": qid, "pid": pid, "answer": ans}) + "\n")
                    self.fh.flush()
        return {pid: self.cache[(qid, pid)].lower().startswith("yes") for pid, _ in items}


def ranked(scores, qid, pids, depth=DEPTH):
    """Top `depth` passage indices by (-score, MD5(qid + passage_id))."""
    k = min(depth + 50, len(scores))  # slack so boundary ties are ordered by the key
    top = np.argpartition(-scores, k - 1)[:k]
    return sorted(top, key=lambda i: (-scores[i], md5(f"{qid}{pids[i]}")))[:depth]


class Leakage:
    def __init__(self, q):
        self.pmids = gold_pmids(q)
        self.snip_norm = [norm(s["text"]) for s in q["snippets"]]
        self.snip_tok = [content_words(s["text"]) for s in q["snippets"]]
        self.ans = answer_patterns(q)

    def reasons(self, pid, text_norm, words, text_ans):
        """All string filters a passage fails, in order doc, snippet, answer."""
        out = []
        if pid in self.pmids:
            out.append("doc")
        if any(s and s in text_norm for s in self.snip_norm) or any(
            st and len(st & words) / len(st) > 0.5 for st in self.snip_tok
        ):
            out.append("snippet")
        if any(p.search(text_ans) for p in self.ans):
            out.append("answer")
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=[f"{DATA}/dev_200.json", f"{DATA}/test_1400.json"])
    p.add_argument("--order", default=f"{DATA}/factoid.json",
                   help="question file whose id order is the key order of the output (all 1,600 questions)")
    p.add_argument("--out", default=f"{DATA}/distractors_hard15.json")
    p.add_argument("--sources_out", help="JSON with the source list (bm25 / mxbai) of each pick "
                   "(default: <out>_sources.json)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--llm_cache", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "output", "bioasq", "settingB",
        "answerability_llm.jsonl"), help="JSONL cache of LLM answerability verdicts")
    p.add_argument("--q_workers", type=int, default=8, help="questions processed in parallel")
    a = p.parse_args()
    a.sources_out = a.sources_out or a.out[: -len(".json")] + "_sources.json"
    for f in (a.out, a.sources_out):
        if os.path.exists(f):
            sys.exit(f"{f} exists; refusing to overwrite")

    from datasets import load_dataset
    from rank_bm25 import BM25Okapi
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    questions = {str(q["id"]): q for f in a.splits for q in json.load(open(f))}
    ref = [str(q["id"]) for q in json.load(open(a.order))]
    assert set(ref) == set(questions), "question ids differ between --order and --splits"

    corpus = [r for r in load_dataset("rag-datasets/rag-mini-bioasq", "text-corpus")["passages"]
              if skip_empty_passages(r["passage"])]  # same corpus filter as pools.py
    pids = [r["id"] for r in corpus]
    texts = [r["passage"] for r in corpus]
    toks = [tokenize(t) for t in texts]
    words = [set(t) - ENGLISH_STOP_WORDS for t in toks]
    tnorm = [norm(t) for t in texts]
    tans = [norm_ans(t) for t in texts]
    print(f"corpus: {len(pids)} non-empty passages")

    bm25 = BM25Okapi(toks)
    embed = HuggingFaceEmbedding(model_name=DENSE, device=a.device)  # as init_models
    P = np.asarray(embed.get_text_embedding_batch(texts, show_progress=True), dtype=np.float32)
    P /= np.linalg.norm(P, axis=1, keepdims=True)  # cosine, as the vector index

    qids = list(ref)  # factoid.json key order
    Q = np.asarray([embed.get_query_embedding(questions[q]["body"]) for q in qids], dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.llm_cache)), exist_ok=True)
    llm = Answerability(a.llm_cache)
    rankings = {qid: {"bm25": ranked(np.asarray(bm25.get_scores(tokenize(questions[qid]["body"]))), qid, pids),
                      "mxbai": ranked(P @ Q[qi], qid, pids)} for qi, qid in enumerate(qids)}
    print("rankings done")

    def select(qid):
        q = questions[qid]
        leak = Leakage(q)
        lists = rankings[qid]
        quota = {"bm25": 8, "mxbai": 7} if int(md5(qid), 16) % 2 == 0 else {"bm25": 7, "mxbai": 8}
        pos = {"bm25": 0, "mxbai": 0}
        string_r, verdict = {}, {}
        st = Counter()

        def string_reasons(i):
            if i not in string_r:
                st["examined"] += 1
                r = leak.reasons(pids[i], tnorm[i], words[i], tans[i])
                string_r[i] = r
                if r:
                    st["removed"] += 1
                    st["first_" + r[0]] += 1
                    for x in r:
                        st["any_" + x] += 1
            return string_r[i]

        def next_valid(name, taken, need):
            lst = lists[name]
            while pos[name] < len(lst):
                i = lst[pos[name]]
                if i in taken:
                    pos[name] += 1
                    st["dedup"] += 1
                    continue
                if string_reasons(i):
                    pos[name] += 1
                    continue
                if i not in verdict:  # batch the LLM on the next `need` string-valid candidates
                    batch, j = [], pos[name]
                    while j < len(lst) and len(batch) < need + 2:
                        k = lst[j]
                        if k not in taken and k not in verdict and not string_reasons(k):
                            batch.append(k)
                        j += 1
                    res = llm.judge(q, [(pids[k], texts[k]) for k in batch])
                    for k in batch:
                        verdict[k] = res[pids[k]]
                        st["llm_judged"] += 1
                        st["llm_yes"] += verdict[k]
                pos[name] += 1
                if verdict[i]:
                    st["removed"] += 1
                    st["first_llm"] += 1
                    continue
                return i
            return None

        picks, src, taken = [], [], set()
        for name in ("bm25", "mxbai"):
            other = "mxbai" if name == "bm25" else "bm25"
            for n_left in range(quota[name], 0, -1):
                i, s_ = next_valid(name, taken, n_left), name
                if i is None:  # list exhausted: fill from the other list
                    i, s_ = next_valid(other, taken, n_left), other
                    st["fills"] += 1
                assert i is not None, f"{qid}: both lists exhausted"
                taken.add(i)
                picks.append(pids[i])
                src.append(s_)
                st["split_" + s_] += 1
        assert len(set(picks)) == N
        return qid, picks, src, st

    out, sources, tot_st = {}, {}, Counter()
    with ThreadPoolExecutor(max_workers=a.q_workers) as ex:
        for n_done, (qid, picks, src, st) in enumerate(ex.map(select, qids), 1):
            out[qid], sources[qid] = picks, src
            tot_st.update(st)
            if n_done % 100 == 0:
                print(f"{n_done}/{len(qids)} questions, LLM calls so far {llm.calls}", flush=True)
    out = {qid: out[qid] for qid in qids}
    sources = {qid: sources[qid] for qid in qids}

    with open(a.out, "w") as f:
        json.dump(out, f)
    with open(a.sources_out, "w") as f:
        json.dump(sources, f)

    t = tot_st
    tot = t["split_bm25"] + t["split_mxbai"]
    print(f"saved {len(out)} questions x {N} to {a.out} (sources: {a.sources_out})")
    print(f"split: bm25 {t['split_bm25']} ({t['split_bm25'] / tot:.1%}), mxbai {t['split_mxbai']} "
          f"({t['split_mxbai'] / tot:.1%}); fills from the other list: {t['fills']}; "
          f"candidates skipped as already taken: {t['dedup']}")
    print(f"candidates examined: {t['examined']}, removed: {t['removed']} ({t['removed'] / max(t['examined'], 1):.1%})")
    print("removed, by first failing filter: " + ", ".join(f"{k} {t['first_' + k]}" for k in ("doc", "snippet", "answer", "llm")))
    print("failing each string filter (a candidate can fail several): "
          + ", ".join(f"{k} {t['any_' + k]}" for k in ("doc", "snippet", "answer")))
    print(f"LLM answerability: {t['llm_judged']} string-valid candidates judged, {t['llm_yes']} said yes "
          f"({t['llm_yes'] / max(t['llm_judged'], 1):.1%}); new LLM calls this run {llm.calls} (cache: {a.llm_cache})")


if __name__ == "__main__":
    main()
