"""Dev analysis: run table, McNemar exact tests, oracle, seed diagnosis, KG stats.

Read-only, no LLM. Prints Markdown. Run from code/:
    python tools/stage3_analysis.py > /path/to/out.md
"""
import json, os, re, sys, statistics as st
from collections import defaultdict
import networkx as nx
from scipy.stats import binomtest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # code/
import evaluate as E
from pools import build_pool
from datasets import load_dataset

T = "../output/bioasq/thesis2"
D = "../data/bioasq"
RETR = ["dense", "bm25", "rrf"]
MODES = [("plain", "Plain RAG", "dev_plain_{}.json"),
         ("kg64", "KG2RAG, KG-64, title expansion", "dev_kg_{}.json"),
         ("kgsent", "KG2RAG, KG-sent, title expansion", "dev_kg_{}_sent.json"),
         ("kg64es", "KG2RAG, KG-64, entity+siblings", "dev_kg_{}_entsib.json"),
         ("kgsentes", "KG2RAG, KG-sent, entity+siblings", "dev_kg_{}_sent_entsib.json")]
MNAME = {m: n for m, n, _ in MODES}
SHORT = {"plain": "Plain", "kg64": "KG-64 title", "kgsent": "KG-sent title",
         "kg64es": "KG-64 ent+sib", "kgsentes": "KG-sent ent+sib"}

dev = json.load(open(f"{D}/dev_200.json"))
gold = {str(q["id"]): q for q in dev}
QIDS = list(gold)
saved = json.load(open(f"{D}/distractors_15.json"))
corpus = load_dataset("rag-datasets/rag-mini-bioasq", "text-corpus")["passages"]
lookup = {r["id"]: r["passage"] for r in corpus}

# ---------------------------------------------------------------- per-question scores
R, S = {}, {}
for m, _, pat in MODES:
    for r in RETR:
        pred = json.load(open(f"{T}/" + pat.format(r)))
        R[(m, r)] = pred
        rows = {}
        for qid in QIDS:
            q = gold[qid]
            text = pred["answer"][qid]
            ents, just = E.parse_response(text)
            s, l, mrr = E.factoid_scores(ents, q["exact_answer"])
            ideal = E.ideal_answer_text(q.get("ideal_answer"))
            r2 = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            gd = E.answer_bearing_docs(q)
            seeds = pred["seed_docs"][qid]
            hit = E.hit_rate_at_k(seeds, gd, 10) if gd else None
            smrr = E.retrieval_mrr(seeds, gd) if gd else None
            ngold = sum(d in gd for d in seeds[:10]) if gd else None
            rows[qid] = dict(s=s, l=l, mrr=mrr, r2=r2, hit=hit, smrr=smrr, ngold=ngold, seeds=seeds,
                             sp=frozenset(map(tuple, pred["sp"][qid])), ans=text)
        S[(m, r)] = rows

mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
out = []
P = out.append

# ---------------------------------------------------------------- 1. table
P(f"## 1. All {len(MODES) * len(RETR)} dev runs\n")
P("Answer metrics are over 200 questions. ROUGE-2 F1 is averaged over the answers that contain a justification (n). "
  "Hit@10 and seed MRR are over the 145 questions that have an answer-bearing gold document.\n")
P("| Mode | Retriever | SAcc | LAcc | MRR | ROUGE-2 F1 (n) | Hit@10 | Seed MRR |")
P("|---|---|---|---|---|---|---|---|")
for m, name, _ in MODES:
    for r in RETR:
        rows = S[(m, r)].values()
        r2 = [x["r2"] for x in rows if x["r2"] is not None]
        hit = [x["hit"] for x in rows if x["hit"] is not None]
        smrr = [x["smrr"] for x in rows if x["smrr"] is not None]
        P(f"| {name} | {r} | {mean([x['s'] for x in rows]):.3f} | {mean([x['l'] for x in rows]):.3f} | "
          f"{mean([x['mrr'] for x in rows]):.3f} | {mean(r2):.3f} ({len(r2)}) | {mean(hit):.3f} | {mean(smrr):.3f} |")
P("")

# ---------------------------------------------------------------- 2. McNemar
def mcnemar(a, b, key):
    both = sum(S[a][q][key] and S[b][q][key] for q in QIDS)
    ao = sum(S[a][q][key] and not S[b][q][key] for q in QIDS)
    bo = sum(S[b][q][key] and not S[a][q][key] for q in QIDS)
    bw = len(QIDS) - both - ao - bo
    p = binomtest(min(ao, bo), ao + bo, 0.5).pvalue if ao + bo else 1.0
    return both, ao, bo, bw, p

tests = []
for m, _, _ in MODES:
    tests.append(("RRF vs dense", MNAME[m], (m, "rrf"), (m, "dense")))
for m, _, _ in MODES:
    tests.append(("BM25 vs dense", MNAME[m], (m, "bm25"), (m, "dense")))
CROSS = [("kg64", "plain"), ("kgsent", "plain"), ("kgsent", "kg64"),
         ("kg64es", "plain"), ("kgsentes", "plain"),
         ("kg64es", "kg64"), ("kgsentes", "kgsent"), ("kgsentes", "kg64es")]
for a_, b_ in CROSS:
    for r in RETR:
        tests.append((f"{SHORT[a_]} vs {SHORT[b_]}", r, (a_, r), (b_, r)))

res = []
for fam, ctx, a, b in tests:
    for key, lab in [("s", "SAcc"), ("l", "LAcc")]:
        both, ao, bo, bw, p = mcnemar(a, b, key)
        da = mean([S[a][q][key] for q in QIDS]) - mean([S[b][q][key] for q in QIDS])
        res.append(dict(fam=fam, ctx=ctx, lab=lab, both=both, ao=ao, bo=bo, bw=bw, p=p, d=da))
# Holm across all tests
order = sorted(range(len(res)), key=lambda i: res[i]["p"])
m_ = len(res); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m_ - rank) * res[i]["p"]))
    res[i]["holm"] = run

P("## 2. McNemar exact tests\n")
P(f"Two-sided exact binomial test on the discordant pairs. A is the first system named, B the second. "
  f"Δ = A − B in accuracy points. Holm-adjusted p is over all {len(res)} tests.\n")
P("| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm) |")
P("|---|---|---|---|---|---|---|---|---|---|")
for x in res:
    star = " *" if x["p"] < 0.05 else ""
    P(f"| {x['fam']} | {x['ctx']} | {x['lab']} | {x['both']} | {x['ao']} | {x['bo']} | {x['bw']} | "
      f"{x['d']*100:+.1f} | {x['p']:.3f}{star} | {x['holm']:.3f} |")
P("")
P("`*` marks p < 0.05 before correction.\n")

# ---------------------------------------------------------------- 3. Oracle
P("## 3. Oracle: dense OR BM25\n")
P("This is the share of the 200 questions answered correctly by at least one of the dense and BM25 runs in the same mode.\n")
P("| Mode | Metric | dense | bm25 | rrf | dense ∨ bm25 | dense ∨ bm25 ∨ rrf |")
P("|---|---|---|---|---|---|---|")
for m, name, _ in MODES:
    for key, lab in [("s", "SAcc"), ("l", "LAcc")]:
        d = [S[(m, "dense")][q][key] for q in QIDS]
        b = [S[(m, "bm25")][q][key] for q in QIDS]
        f = [S[(m, "rrf")][q][key] for q in QIDS]
        P(f"| {name} | {lab} | {mean(d):.3f} | {mean(b):.3f} | {mean(f):.3f} | "
          f"{mean([x or y for x, y in zip(d, b)]):.3f} | {mean([x or y or z for x, y, z in zip(d, b, f)]):.3f} |")
P("")

# ---------------------------------------------------------------- 4. Seed diagnosis
P("## 4. Seed diagnosis\n")
P(f"Seeds are the same in all {len(MODES)} modes for each retriever (checked: 200/200 identical seed lists), so these are "
  "retriever properties. Here a gold document is an answer-bearing BioASQ document, defined as in `evaluate.py`. "
  "145 of the 200 questions have one.\n")
seeds = {r: {q: S[("plain", r)][q]["seeds"][:10] for q in QIDS} for r in RETR}
for r in RETR:
    for m, _, _ in MODES:
        assert all(S[(m, r)][q]["seeds"] == S[("plain", r)][q]["seeds"] for q in QIDS)
Q145 = [q for q in QIDS if E.answer_bearing_docs(gold[q])]
hitq = {r: {q for q in Q145 if E.hit_rate_at_k(seeds[r][q], E.answer_bearing_docs(gold[q]), 10)} for r in RETR}
union = hitq["dense"] | hitq["bm25"]
only_b = hitq["bm25"] - hitq["dense"]; only_d = hitq["dense"] - hitq["bm25"]
P(f"- Hit@10: dense {len(hitq['dense'])}/145 ({len(hitq['dense'])/145:.3f}), bm25 {len(hitq['bm25'])}/145 "
  f"({len(hitq['bm25'])/145:.3f}), rrf {len(hitq['rrf'])}/145 ({len(hitq['rrf'])/145:.3f}).")
P(f"- **Union Hit@10 (dense top-10 ∪ bm25 top-10): {len(union)}/145 = {len(union)/145:.3f}.**")
P(f"- Questions where only BM25 gets a gold document into the top 10: **{len(only_b)}**. Where only dense does: {len(only_d)}. "
  f"Neither: {145-len(union)}.")
if only_b:
    cells = ", ".join(f"{SHORT[m]} {sum(S[(m, 'bm25')][q]['s'] for q in only_b)}/{sum(S[(m, 'bm25')][q]['l'] for q in only_b)}"
                      for m, _, _ in MODES)
    P(f"  On these {len(only_b)} BM25-only question(s), the BM25 runs got (SAcc/LAcc correct counts): {cells}.")
P("")
P("**Gold seeds per question and answer correctness.** The count is the number of answer-bearing documents among the "
  "(up to 10) seed documents. Each cell is SAcc / LAcc for the questions in that bin.\n")
bins = ["no gold doc", "0", "1", "2", "3", "4+"]
def binof(x):
    if x is None: return "no gold doc"
    return "4+" if x >= 4 else str(x)
for r in RETR:
    P(f"*{r}*\n")
    P("| Gold seeds | n | " + " | ".join(SHORT[m] for m, _, _ in MODES) + " |")
    P("|---|---|" + "---|" * len(MODES))
    for bn in bins:
        qs = [q for q in QIDS if binof(S[("plain", r)][q]["ngold"]) == bn]
        if not qs: continue
        cells = [f"{mean([S[(m,r)][q]['s'] for q in qs]):.2f} / {mean([S[(m,r)][q]['l'] for q in qs]):.2f}" for m, _, _ in MODES]
        P(f"| {bn} | {len(qs)} | " + " | ".join(cells) + " |")
    ng = [S[("plain", r)][q]["ngold"] for q in Q145]
    P(f"\nMean gold seeds per question (145 questions): {mean(ng):.2f}, median {st.median(ng)}.\n")

# How much do the modes actually change the generator's context?
P("**Does the KG change the context the LLM sees?** The table gives the share of the 200 questions whose final "
  "supporting-chunk set is identical between two modes.\n")
PAIRS = [("plain", "kg64"), ("plain", "kgsent"), ("kg64", "kgsent"),
         ("plain", "kg64es"), ("plain", "kgsentes"), ("kg64", "kg64es"), ("kgsent", "kgsentes")]
P("| Retriever | " + " | ".join(f"ctx {SHORT[a]} = {SHORT[b]}" for a, b in PAIRS) + " |")
P("|---|" + "---|" * len(PAIRS))
for r in RETR:
    eq = lambda a, b, k: mean([S[(a, r)][q][k] == S[(b, r)][q][k] for q in QIDS])
    P(f"| {r} | " + " | ".join(f"{eq(a, b, 'sp'):.2f}" for a, b in PAIRS) + " |")
sizes = {m: mean([len(S[(m, 'dense')][q]['sp']) for q in QIDS]) for m, _, _ in MODES}
P("\nMean supporting chunks per question (dense): " + ", ".join(f"{SHORT[m]} {sizes[m]:.2f}" for m, _, _ in MODES) + ".\n")

P("**Gold chunks in the final context.** This is the mean number of BioASQ gold snippet chunks among the supporting "
  "chunks passed to the LLM, and their share of that context.\n")
P("| Retriever | " + " | ".join(SHORT[m] for m, _, _ in MODES) + " |")
P("|---|" + "---|" * len(MODES))
for r in RETR:
    cells = []
    for m, _, _ in MODES:
        g = [sum(not d.startswith("ragmini_") for d, _ in S[(m, r)][q]["sp"]) for q in QIDS]
        n = [len(S[(m, r)][q]["sp"]) for q in QIDS]
        cells.append(f"{mean(g):.2f} ({sum(g) / max(sum(n), 1):.0%})")
    P(f"| {r} | " + " | ".join(cells) + " |")
P("")

# ---------------------------------------------------------------- 5. KG stats
P("## 5. KG statistics over the dev pools\n")
P("A pool is one question's candidate set: its BioASQ gold snippets plus 15 rag-mini distractors. "
  "\"Gold\" here means a BioASQ snippet passage and \"distractor\" a rag-mini passage. Entity matching uses the exact "
  "stripped string, as `GraphFilterPostProcessor` does; lower-cased figures are in brackets.\n")
pools = {}
for q in dev:
    seen, pool = set(), []
    for d, c, t in build_pool(q, saved[str(q["id"])], lookup):
        if (d, c) not in seen:
            seen.add((d, c)); pool.append((d, c, t))
    pools[str(q["id"])] = pool
uniq = {}
for pool in pools.values():
    for d, c, t in pool:
        uniq[(d, c)] = t
isgold = lambda d: not d.startswith("ragmini_")

def mid_word_trunc(ent, text):
    """Entity occurs in the passage, but only ending mid-word (not a plural -s/-es)."""
    e = ent.strip().lower(); tl = text.lower()
    if len(e) < 3 or e not in tl: return False
    for mo in re.finditer(re.escape(e), tl):
        end = mo.end()
        rest = re.match(r"\w*", tl[end:]).group(0)
        if rest in ("", "s", "es"):
            return False
    return True

ANS = {q: {E.normalize(a) for g in gold[q]["exact_answer"] for a in (g if isinstance(g, list) else [g])} for q in QIDS}
rows5 = []
for folder, label in [("extract_subkgs", "KG-64"), ("extract_subkgs_sent", "KG-sent")]:
    cache = {}
    def kg_of(d, c):
        if d not in cache:
            cache[d] = json.load(open(f"{D}/kgs/{folder}/{d}.json"))
        return [[x.strip() for x in tr] for tr in cache[d].get(c, [])]
    ntrip = {"g": [], "x": []}; trunc_t = 0; trunc_pass = 0; tot = 0
    for (d, c), t in uniq.items():
        tr = kg_of(d, c)
        ntrip["g" if isgold(d) else "x"].append(len(tr))
        k = sum(mid_word_trunc(tt, t) for _, _, tt in tr)
        trunc_t += k; tot += len(tr); trunc_pass += k > 0
    gg, gx, ggl, gxl, comps, lcc, chcomp, glinked, ans_trip, ans_text, ans_ab = ([] for _ in range(11))
    for q in QIDS:
        pool = pools[q]
        ents = [{e for h, _, tt in kg_of(d, c) for e in (h, tt)} for d, c, _ in pool]
        g_idx = [i for i, (d, _, _) in enumerate(pool) if isgold(d)]
        x_idx = [i for i, (d, _, _) in enumerate(pool) if not isgold(d)]
        for low, A, B in [(False, gg, gx), (True, ggl, gxl)]:
            E_ = [{e.lower() for e in s} for s in ents] if low else ents
            cnt = defaultdict(int)
            for i in g_idx:
                for e in E_[i]: cnt[e] += 1
            A.append(sum(v >= 2 for v in cnt.values()))
            gset = set(cnt); xset = set().union(*[E_[i] for i in x_idx]) if x_idx else set()
            B.append(len(gset & xset))
        G = nx.Graph()
        for d, c, _ in pool:
            for h, _, tt in kg_of(d, c): G.add_edge(h, tt)
        cc = list(nx.connected_components(G))
        comps.append(len(cc)); lcc.append(max(map(len, cc)) / G.number_of_nodes() if cc else 0)
        CG = nx.Graph(); CG.add_nodes_from(i for i in range(len(pool)) if ents[i])
        owner = defaultdict(list)
        for i, s in enumerate(ents):
            for e in s: owner[e].append(i)
        for lst in owner.values():
            for j in lst[1:]: CG.add_edge(lst[0], j)
        chcomp.append(nx.number_connected_components(CG))
        gl = [i for i in g_idx if ents[i] and any(j in g_idx for j in CG.neighbors(i))] if g_idx else []
        glinked.append(len(gl) / len(g_idx) if g_idx else 0)
        ab = {d for d in E.answer_bearing_docs(gold[q])}
        gold_trip_str = " ".join(E.normalize(" ".join(tr)) for i in g_idx for tr in kg_of(pool[i][0], pool[i][1]))
        gold_text = " ".join(E.normalize(pool[i][2]) for i in g_idx)
        ans_trip.append(any(a and a in gold_trip_str for a in ANS[q]))
        ans_text.append(any(a and a in gold_text for a in ANS[q]))
        ab_trip = " ".join(E.normalize(" ".join(tr)) for i in g_idx if pool[i][0] in ab for tr in kg_of(pool[i][0], pool[i][1]))
        if ab: ans_ab.append(any(a and a in ab_trip for a in ANS[q]))
    rows5.append(dict(label=label, ntrip=ntrip, trunc_t=trunc_t, tot=tot, trunc_pass=trunc_pass, npass=len(uniq),
                      gg=gg, gx=gx, ggl=ggl, gxl=gxl, comps=comps, lcc=lcc, chcomp=chcomp, glinked=glinked,
                      ans_trip=ans_trip, ans_text=ans_text, ans_ab=ans_ab))

ng = sum(isgold(d) for d, _ in uniq); nx_ = len(uniq) - ng
P(f"Unique pool passages: {len(uniq)} ({ng} gold, {nx_} distractor), across 200 questions.\n")
P("| Statistic | KG-64 | KG-sent |")
P("|---|---|---|")
a, b = rows5
def row(name, f):
    P(f"| {name} | {f(a)} | {f(b)} |")
row("Triplets total", lambda x: f"{x['tot']:,}")
row("Triplets / gold passage (mean, median)", lambda x: f"{mean(x['ntrip']['g']):.1f}, {st.median(x['ntrip']['g'])}")
row("Triplets / distractor passage (mean, median)", lambda x: f"{mean(x['ntrip']['x']):.1f}, {st.median(x['ntrip']['x'])}")
row("Gold passages with 0 triplets", lambda x: f"{mean([n == 0 for n in x['ntrip']['g']]):.1%}")
row("Distractor passages with 0 triplets", lambda x: f"{mean([n == 0 for n in x['ntrip']['x']]):.1%}")
row("Max triplets / passage", lambda x: f"{max(x['ntrip']['g'] + x['ntrip']['x'])}")
row("Tail entities ending mid-word (truncation heuristic)", lambda x: f"{x['trunc_t']} ({x['trunc_t']/x['tot']:.1%} of triplets)")
row("Passages with ≥1 such tail", lambda x: f"{x['trunc_pass']} ({x['trunc_pass']/x['npass']:.1%})")
row("Entities shared by ≥2 gold passages / question (mean)", lambda x: f"{mean(x['gg']):.1f} [{mean(x['ggl']):.1f}]")
row("Questions with ≥1 gold–gold shared entity", lambda x: f"{mean([v > 0 for v in x['gg']]):.1%} [{mean([v > 0 for v in x['ggl']]):.1%}]")
row("Entities shared gold–distractor / question (mean)", lambda x: f"{mean(x['gx']):.1f} [{mean(x['gxl']):.1f}]")
row("Questions with ≥1 gold–distractor shared entity", lambda x: f"{mean([v > 0 for v in x['gx']]):.1%} [{mean([v > 0 for v in x['gxl']]):.1%}]")
row("Entity-graph connected components / pool (mean)", lambda x: f"{mean(x['comps']):.1f}")
row("Largest component, share of entities (mean)", lambda x: f"{mean(x['lcc']):.1%}")
row("Passage-graph components / pool (passages linked by a shared entity)", lambda x: f"{mean(x['chcomp']):.1f}")
row("Gold passages linked to another gold passage (mean share)", lambda x: f"{mean(x['glinked']):.1%}")
row("Answer string in any gold triplet (200 q)", lambda x: f"{mean(x['ans_trip']):.1%}")
row("Answer string in triplets of an answer-bearing doc (145 q)", lambda x: f"{mean(x['ans_ab']):.1%}")
row("Answer string in gold passage text (upper bound, 200 q)", lambda x: f"{mean(x['ans_text']):.1%}")
P("")

# ---------------------------------------------------------------- 7. fuse_rerank (dev experiment)
FUSE = [("plain", "dev_plain_fuse_rerank.json"), ("kg64es", "dev_kg_fuse_rerank_entsib.json")]
if all(os.path.exists(f"{T}/{f}") for _, f in FUSE):
    for m, f in FUSE:
        pred = json.load(open(f"{T}/{f}"))
        rows = {}
        for qid in QIDS:
            q = gold[qid]
            ents, just = E.parse_response(pred["answer"][qid])
            s, l, mrr = E.factoid_scores(ents, q["exact_answer"])
            ideal = E.ideal_answer_text(q.get("ideal_answer"))
            r2 = E.SCORER.score(ideal, just)["rouge2"].fmeasure if (just and ideal) else None
            gd = E.answer_bearing_docs(q)
            sd = pred["seed_docs"][qid]
            rows[qid] = dict(s=s, l=l, mrr=mrr, r2=r2, seeds=sd,
                             hit=E.hit_rate_at_k(sd, gd, 10) if gd else None,
                             smrr=E.retrieval_mrr(sd, gd) if gd else None,
                             sp=frozenset(map(tuple, pred["sp"][qid])))
        S[(m, "fuse_rerank")] = rows
    assert all(S[("plain", "fuse_rerank")][q]["seeds"] == S[("kg64es", "fuse_rerank")][q]["seeds"] for q in QIDS)
    FR = RETR + ["fuse_rerank"]
    P("## 7. fuse_rerank seed retriever (dev experiment)\n")
    P("fuse_rerank seeds are the dense top-10 ∪ BM25 top-10, re-scored by bge-reranker-large and cut to the top 10 "
      "(scores sigmoid-normalised). It was run in two modes only: Plain RAG and KG-64 entity+siblings.\n")
    P("| Mode | Retriever | SAcc | LAcc | MRR | ROUGE-2 F1 (n) | Hit@10 | Seed MRR | Gold chunks in final context |")
    P("|---|---|---|---|---|---|---|---|---|")
    for m, _ in FUSE:
        for r in FR:
            rows = S[(m, r)].values()
            r2 = [x["r2"] for x in rows if x["r2"] is not None]
            hit = [x["hit"] for x in rows if x["hit"] is not None]
            smrr = [x["smrr"] for x in rows if x["smrr"] is not None]
            g = [sum(not d.startswith("ragmini_") for d, _ in x["sp"]) for x in rows]
            n = [len(x["sp"]) for x in rows]
            P(f"| {MNAME[m]} | {r} | {mean([x['s'] for x in rows]):.3f} | {mean([x['l'] for x in rows]):.3f} | "
              f"{mean([x['mrr'] for x in rows]):.3f} | {mean(r2):.3f} ({len(r2)}) | {mean(hit):.3f} | {mean(smrr):.3f} | "
              f"{mean(g):.2f} ({sum(g) / max(sum(n), 1):.0%}) |")
    P("")
    ftests = []
    for m, _ in FUSE:
        for base in ("dense", "rrf"):
            for key, lab in [("s", "SAcc"), ("l", "LAcc")]:
                a, b = (m, "fuse_rerank"), (m, base)
                both, ao, bo, bw, p = mcnemar(a, b, key)
                d = mean([S[a][q][key] for q in QIDS]) - mean([S[b][q][key] for q in QIDS])
                ftests.append(dict(fam=f"fuse_rerank vs {base}", ctx=MNAME[m], lab=lab, both=both, ao=ao, bo=bo, bw=bw, p=p, d=d))
    for fam, allp in [("holm8", [x["p"] for x in ftests]), ("holm76", [x["p"] for x in res] + [x["p"] for x in ftests])]:
        k = len(allp); order = sorted(range(k), key=lambda i: allp[i]); run = 0.0; adj = [0.0] * k
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (k - rank) * allp[i])); adj[i] = run
        for x, h in zip(ftests, adj[-len(ftests):]):
            x[fam] = h
    P(f"McNemar exact tests, A = fuse_rerank. Holm is given over these {len(ftests)} pre-declared tests, and over all "
      f"{len(res) + len(ftests)} tests (the {len(res)} of section 2 plus these).\n")
    P("| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm, 8) | p (Holm, all) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in ftests:
        star = " *" if x["p"] < 0.05 else ""
        P(f"| {x['fam']} | {x['ctx']} | {x['lab']} | {x['both']} | {x['ao']} | {x['bo']} | {x['bw']} | "
          f"{x['d']*100:+.1f} | {x['p']:.3f}{star} | {x['holm8']:.3f} | {x['holm76']:.3f} |")
    P("")
    P("| Mode | ctx fuse_rerank = dense | ctx fuse_rerank = rrf | ctx fuse_rerank = bm25 |")
    P("|---|---|---|---|")
    for m, _ in FUSE:
        eqr = lambda b: mean([S[(m, "fuse_rerank")][q]["sp"] == S[(m, b)][q]["sp"] for q in QIDS])
        P(f"| {MNAME[m]} | {eqr('dense'):.2f} | {eqr('rrf'):.2f} | {eqr('bm25'):.2f} |")
    P("")
    # pre-declared rule: higher dev SAcc in KG-64 entity+siblings; tie -> LAcc; tie -> keep rrf
    sa = {r: mean([S[("kg64es", r)][q]["s"] for q in QIDS]) for r in ("rrf", "fuse_rerank")}
    la = {r: mean([S[("kg64es", r)][q]["l"] for q in QIDS]) for r in ("rrf", "fuse_rerank")}
    if sa["fuse_rerank"] != sa["rrf"]:
        win, why = max(sa, key=sa.get), "SAcc"
    elif la["fuse_rerank"] != la["rrf"]:
        win, why = max(la, key=la.get), "LAcc (SAcc tied)"
    else:
        win, why = "rrf", "tie on SAcc and LAcc, so rrf is kept"
    P(f"**Pre-declared rule** (higher dev SAcc in KG-64 entity+siblings; tie → LAcc; tie → keep rrf): "
      f"rrf {sa['rrf']:.3f} / {la['rrf']:.3f}, fuse_rerank {sa['fuse_rerank']:.3f} / {la['fuse_rerank']:.3f} (SAcc / LAcc). "
      f"Winner: **{win}**, decided by {why}.\n")
# ---------------------------------------------------------------- 8. Setting B (hard distractors)
BRUNS = {("kg64es", r): f"dev_kg_{r}_hardB_entsib.json" for r in RETR}
BRUNS.update({("plain", r): f"dev_plain_{r}_hardB.json" for r in RETR})
if all(os.path.exists(f"{T}/{f}") for f in BRUNS.values()):
    def score_file(path):
        pred = json.load(open(path))
        rows = {}
        for qid in QIDS:
            q = gold[qid]
            ents, just = E.parse_response(pred["answer"][qid])
            s, l, mrr = E.factoid_scores(ents, q["exact_answer"])
            gd = E.answer_bearing_docs(q)
            sd = pred["seed_docs"][qid]
            rows[qid] = dict(s=s, l=l, mrr=mrr, seeds=sd,
                             hit=E.hit_rate_at_k(sd, gd, 10) if gd else None,
                             smrr=E.retrieval_mrr(sd, gd) if gd else None,
                             sp=frozenset(map(tuple, pred["sp"][qid])))
        return rows
    B = {k: score_file(f"{T}/{f}") for k, f in BRUNS.items()}
    for r in RETR:
        assert all(B[("plain", r)][q]["seeds"] == B[("kg64es", r)][q]["seeds"] for q in QIDS)
    BMODES = [("kg64es", "KG2RAG, KG-64, entity+siblings"), ("plain", "Plain RAG")]
    pct = lambda xs: mean(xs)
    P("## 8. Setting B: hard distractors\n")
    P("Same 200 dev questions and gold snippets; only the 15 distractors per question change, from random "
      "rag-mini passages (Setting A, `distractors_15.json`) to mined hard negatives (Setting B, "
      "`distractors_hard15.json`: BM25 + mxbai, leakage-filtered). The method is frozen. Setting A columns are "
      "the KG-64 entity+siblings and plain runs of section 1.\n")
    P("| Mode | Retriever | SAcc A | SAcc B | Δ | LAcc A | LAcc B | Δ | Hit@10 A | Hit@10 B | Seed MRR A | Seed MRR B | Gold chunks in context A | B |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, name in BMODES:
        for r in RETR:
            a_, b_ = S[(m, r)], B[(m, r)]
            def g(rows, k): return [x[k] for x in rows.values() if x[k] is not None]
            gc = lambda rows: mean([sum(not d.startswith("ragmini_") for d, _ in x["sp"]) for x in rows.values()])
            sa, sb, la, lb = pct(g(a_, "s")), pct(g(b_, "s")), pct(g(a_, "l")), pct(g(b_, "l"))
            P(f"| {name} | {r} | {sa:.3f} | {sb:.3f} | {(sb - sa) * 100:+.1f} | {la:.3f} | {lb:.3f} | {(lb - la) * 100:+.1f} | "
              f"{pct(g(a_, 'hit')):.3f} | {pct(g(b_, 'hit')):.3f} | {pct(g(a_, 'smrr')):.3f} | {pct(g(b_, 'smrr')):.3f} | "
              f"{gc(a_):.2f} | {gc(b_):.2f} |")
    P("\nHit@10 and seed MRR are over the 145 questions with an answer-bearing doc; seeds are identical across the two "
      "modes of a setting (checked), so they are per retriever. Δ is B − A in accuracy points.\n")

    def mcn(xa, xb, key):
        both = sum(xa[q][key] and xb[q][key] for q in QIDS)
        ao = sum(xa[q][key] and not xb[q][key] for q in QIDS)
        bo = sum(xb[q][key] and not xa[q][key] for q in QIDS)
        p = binomtest(min(ao, bo), ao + bo, 0.5).pvalue if ao + bo else 1.0
        return both, ao, bo, len(QIDS) - both - ao - bo, p

    def holm(rows):
        order = sorted(range(len(rows)), key=lambda i: rows[i]["p"]); run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(rows) - rank) * rows[i]["p"])); rows[i]["holm"] = run

    def table(rows, title):
        P(title)
        P("| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm) |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for x in rows:
            star = " *" if x["p"] < 0.05 else ""
            P(f"| {x['fam']} | {x['ctx']} | {x['lab']} | {x['both']} | {x['ao']} | {x['bo']} | {x['bw']} | "
              f"{x['d'] * 100:+.1f} | {x['p']:.3f}{star} | {x['holm']:.3f} |")
        P("")

    rd = []
    for m, name in BMODES:
        for key, lab in [("s", "SAcc"), ("l", "LAcc")]:
            xa, xb = B[(m, "rrf")], B[(m, "dense")]
            both, ao, bo, bw, p = mcn(xa, xb, key)
            rd.append(dict(fam="RRF vs dense", ctx=f"{name} (B)", lab=lab, both=both, ao=ao, bo=bo, bw=bw, p=p,
                           d=mean([xa[q][key] for q in QIDS]) - mean([xb[q][key] for q in QIDS])))
    holm(rd)
    table(rd, f"McNemar exact tests in Setting B, A = RRF, B = dense. Holm over these {len(rd)} tests.\n")
    ab = []
    for m, name in BMODES:
        for r in RETR:
            for key, lab in [("s", "SAcc"), ("l", "LAcc")]:
                xa, xb = B[(m, r)], S[(m, r)]
                both, ao, bo, bw, p = mcn(xa, xb, key)
                ab.append(dict(fam="Setting B vs A", ctx=f"{name}, {r}", lab=lab, both=both, ao=ao, bo=bo, bw=bw, p=p,
                               d=mean([xa[q][key] for q in QIDS]) - mean([xb[q][key] for q in QIDS])))
    holm(ab)
    table(ab, f"Setting B vs Setting A per configuration (paired by question), A = Setting B, B = Setting A. "
              f"Holm over these {len(ab)} tests.\n")
print("\n".join(out))
