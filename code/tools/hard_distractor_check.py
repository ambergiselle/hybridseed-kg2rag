"""Setting B checks on dev (no LLM). Run from code/:
    python tools/hard_distractor_check.py [--sources SOURCES.json] [--manual_md OUT.md]

1. Format: every question in the hard file has 15 distinct distractors.
2. Difficulty: seed Hit@10 / seed MRR (answer-bearing docs, as evaluate.py) and gold
   seed chunks per question for dense / bm25 / rrf, random vs hard distractors, using
   the pipeline's own pool and retrieval code. Random-distractor seeds are checked
   against the saved dev_plain_*.json seed_docs.
   Also union Hit@10: dense top-10 ∪ BM25 top-10 seed docs.
3. Manual check: 10 dev questions (lowest MD5(qid), after skipping --manual_offset) with
   up to 5 gold snippets and 5
   hard distractors (alternating BM25 / dense-mined picks; source list read from
   --sources, default distractors_hard15_sources.json next to --hard, if present).
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # code/
import logging

logging.disable(logging.WARNING)

D, T = "../data/bioasq", "../output/bioasq/thesis2"
RETR = ["dense", "bm25", "rrf"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hard", default=f"{D}/distractors_hard15.json")
    p.add_argument("--random", default=f"{D}/distractors_15.json")
    p.add_argument("--sources", help="per-pick source list from make_hard_distractors.py "
                   "(default: <hard>_sources.json if it exists)")
    p.add_argument("--manual_md", help="write the manual-check listing here (also printed)")
    p.add_argument("--manual_offset", type=int, default=0,
                   help="skip this many questions in MD5(qid) order before taking 10")
    p.add_argument("--device", default="cuda", help="device for the mxbai embedding model")
    a = p.parse_args()

    import evaluate as E
    from kg_rag_distractor import bioasq_candidates, build_chunks, load_ragmini_corpus
    from llama_index.core import Settings, VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from retrievers import build_retriever

    hard, rand = json.load(open(a.hard)), json.load(open(a.random))
    src_path = a.sources or a.hard[: -len(".json")] + "_sources.json"
    sources = json.load(open(src_path)) if os.path.exists(src_path) else None
    dev = json.load(open(f"{D}/dev_200.json"))
    test = json.load(open(f"{D}/test_1400.json"))

    # 1. format
    ids = {str(q["id"]) for q in dev + test}
    bad = [q for q in ids if len(hard.get(q, [])) != 15 or len(set(hard[q])) != 15]
    print(f"hard file: {len(hard)} questions; with 15 distinct distractors: {len(ids) - len(bad)}/{len(ids)}")
    if sources:
        from collections import Counter
        c = Counter(s for q in ids for s in sources[q])
        print("source split: " + ", ".join(f"{k} {v} ({v / sum(c.values()):.1%})" for k, v in sorted(c.items())))
    ov = sum(len(set(hard[q]) & set(rand[q])) for q in ids)
    print(f"overlap with the random distractors: {ov} of {15 * len(ids)} picks")

    # 2. difficulty on dev
    Settings.embed_model = HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1", device=a.device)
    lookup, all_ids = load_ragmini_corpus()
    saved = {r: json.load(open(f"{T}/dev_plain_{r}.json"))["seed_docs"] for r in RETR}
    res = {(s, r): [] for s in ("random", "hard") for r in RETR}
    union = {"random": [], "hard": []}
    mism = 0
    for q in dev:
        qid = str(q["id"])
        gd = E.answer_bearing_docs(q)
        for setting, dis in (("random", rand), ("hard", hard)):
            cands = bioasq_candidates(q, lookup, all_ids, 15, saved=dis)
            _, dc, _, _ = build_chunks(cands, {})
            index = VectorStoreIndex(dc, show_progress=False)
            seen_docs = {}
            for r in RETR:
                seeds = build_retriever(r, index, dc, top_k=10, qid=q["id"]).retrieve(q["body"])
                docs = []
                for n in seeds:
                    d = n.node.id_.split("##")[0]
                    if d not in docs:
                        docs.append(d)
                if setting == "random":
                    mism += docs != saved[r][qid]
                seen_docs[r] = docs
                ngold = sum(not n.node.id_.startswith("ragmini_") for n in seeds)
                res[(setting, r)].append((E.hit_rate_at_k(docs, gd, 10) if gd else None,
                                          E.retrieval_mrr(docs, gd) if gd else None, ngold))
            if gd:
                union[setting].append(int(bool((set(seen_docs["dense"][:10]) | set(seen_docs["bm25"][:10])) & gd)))
    print(f"\nrandom-distractor seed docs vs saved dev_plain_*.json: {600 - mism}/600 identical\n")
    mean = lambda xs: sum(xs) / len(xs)
    print("| Retriever | Hit@10 random | Hit@10 hard | Seed MRR random | Seed MRR hard | Gold seed chunks / q random | hard |")
    print("|---|---|---|---|---|---|---|")
    for r in RETR:
        cells = []
        for k in (0, 1):
            for s in ("random", "hard"):
                cells.append(f"{mean([x[k] for x in res[(s, r)] if x[k] is not None]):.3f}")
        g = [f"{mean([x[2] for x in res[(s, r)]]):.2f}" for s in ("random", "hard")]
        n = sum(x[0] is not None for x in res[("hard", r)])
        print(f"| {r} | " + " | ".join(cells) + f" | {g[0]} | {g[1]} |")
    print(f"| dense ∪ bm25 (union Hit@10) | {mean(union['random']):.3f} | {mean(union['hard']):.3f} | | | | |")
    print(f"\nHit@10 and seed MRR over the {n} dev questions with an answer-bearing doc; gold seed chunks over all 200.")

    # 3. manual check
    passage = {pid: t for pid, t in lookup.items()}
    off = a.manual_offset
    pick = sorted(dev, key=lambda q: hashlib.md5(str(q["id"]).encode()).hexdigest())[off:off + 10]
    lines = ["# Setting B manual check: 10 dev questions, gold snippets and 5 hard distractors\n",
             f"Questions {off + 1}–{off + 10} in MD5(qid) order. Distractor texts are shown in full.\n"]
    for i, q in enumerate(pick, off + 1):
        qid = str(q["id"])
        ans = [x for g in q["exact_answer"] for x in (g if isinstance(g, list) else [g])]
        lines.append(f"## {i}. {q['body']}\n\n`{qid}` · exact answer: {'; '.join(ans)}\n")
        lines.append(f"**Gold snippets** (showing {min(5, len(q['snippets']))} of {len(q['snippets'])}):\n")
        for s in q["snippets"][:5]:
            lines.append(f"- {s['text'][:250].strip()}{'…' if len(s['text']) > 250 else ''}")
        order = list(range(15))
        if sources:
            b = [j for j, s in enumerate(sources[qid]) if s == "bm25"]
            g = [j for j, s in enumerate(sources[qid]) if s != "bm25"]
            order = [x for pair in zip(b, g) for x in pair] + b[len(g):] + g[len(b):]
        lines.append("\n**Hard distractors** (first 5):\n")
        for j in order[:5]:
            pid = hard[qid][j]
            src = f"{sources[qid][j]} " if sources else ""
            t = passage.get(pid, "")
            lines.append(f"- [{src}position {j}, ragmini {pid}] {' '.join(t.split())}")
        lines.append("")
    text = "\n".join(lines)
    print("\n" + text)
    if a.manual_md:
        with open(a.manual_md, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
