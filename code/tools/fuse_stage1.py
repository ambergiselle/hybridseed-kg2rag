"""fuse_rerank Stage 1 checks on dev (no LLM). Run from code/:
    python tools/fuse_stage1.py <out_dir>
- re-derives dense/bm25/rrf seeds (checked against dev_plain_*.json) and fuse_rerank seeds;
  asserts fuse_rerank seeds come from the dense U BM25 top-10 union, sorted by score;
  prints the candidates of the first 2 questions with their scores
- seed metrics: Hit@10 / seed MRR over answer-bearing docs (evaluate.py), gold seed chunks,
  and questions where fuse_rerank has a gold / answer-bearing seed that dense missed
- score scale: KG-64 entity+siblings expansion + GraphFilter with seed scores as raw
  logits vs sigmoid (fuse_rerank returns sigmoid scores; logits are recovered as
  log(s / (1 - s))). Writes <out_dir>/fuse_stage1.json (seeds and per-question diffs),
  which tools/fuse_attr.py reads."""
import json, os, sys, math, copy
sys.path.insert(0, os.getcwd())
import logging; logging.disable(logging.WARNING)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import QueryBundle, NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from FlagEmbedding import FlagReranker
from kg_rag_distractor import bioasq_candidates, build_chunks, read_kg, load_ragmini_corpus, ordered_unique_doc_keys
from retrievers import build_retriever, dedup_chunks
from util.kg_post_processor import KGRetrievePostProcessor, GraphFilterPostProcessor
from evaluate import answer_bearing_docs, hit_rate_at_k, retrieval_mrr
D="../data/bioasq"; T="../output/bioasq/thesis2"; S=sys.argv[1]
Settings.embed_model = HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1", device="cuda")
rr = FlagReranker(model_name_or_path="BAAI/bge-reranker-large", device="cuda", batch_size=8)
dev=json.load(open(f"{D}/dev_200.json")); saved=json.load(open(f"{D}/distractors_15.json"))
lookup, all_ids = load_ragmini_corpus(); kg=read_kg(f"{D}/kgs/extract_subkgs")
saved_seeds={r: json.load(open(f"{T}/dev_plain_{r}.json"))["seed_docs"] for r in ["dense","bm25","rrf"]}
R=["dense","bm25","rrf","fuse_rerank"]
docs={r:{} for r in R}; chunks={r:{} for r in R}; mism=0
neg=tot=0; ctx_diff=[]; union_sizes=[]; shown=0
logit=lambda s: math.log(min(max(s,1e-12),1-1e-12)/(1-min(max(s,1e-12),1-1e-12)))  # fuse_rerank scores are sigmoid(logit)
for q in dev:
    qid=str(q["id"]); c=bioasq_candidates(q,lookup,all_ids,15,saved=saved)
    ents,dc,ci,sub=build_chunks(c,kg); idx=VectorStoreIndex(dc,show_progress=False)
    for r in R:
        ret=build_retriever(r,idx,dc,top_k=10,qid=q["id"],reranker=rr)
        seeds=ret.retrieve(q["body"])
        docs[r][qid]=ordered_unique_doc_keys(seeds); chunks[r][qid]=[n.node.id_ for n in seeds]
        if r in saved_seeds: mism += docs[r][qid]!=saved_seeds[r][qid]
        if r=="fuse_rerank":
            union=[n.id_ for n in ret.candidates(q["body"])]; union_sizes.append(len(union))
            assert set(chunks[r][qid]) <= set(union)
            assert set(union) == set(chunks["dense"][qid]) | set(chunks["bm25"][qid])
            sc=[n.score for n in seeds]; assert sc==sorted(sc,reverse=True)
            if shown<2:
                shown+=1
                allsc=rr.compute_score([(q["body"],n.text) for n in ret.candidates(q["body"])], normalize=True)
                print(f"\n[check] {qid} {q['body'][:70]}\n  union {len(union)} (dense {len(chunks['dense'][qid])}, bm25 {len(chunks['bm25'][qid])}, overlap {len(set(chunks['dense'][qid])&set(chunks['bm25'][qid]))})")
                for cid,s in sorted(zip(union,allsc),key=lambda x:-x[1]):
                    src="D+B" if cid in chunks['dense'][qid] and cid in chunks['bm25'][qid] else ("D" if cid in chunks['dense'][qid] else "B")
                    print(f"  {'SEED' if cid in chunks[r][qid] else '    '} {s:.5f} (logit {logit(s):+7.3f}) {src:<3} {'gold' if not cid.startswith('ragmini_') else 'dist'} {cid[-40:]}")
            neg+=sum(s<0.5 for s in sc); tot+=len(sc)  # logit < 0
            # downstream: KG-64 entity+siblings expansion + GraphFilter, raw logits vs sigmoid
            outs=[]
            for f in (logit, lambda x:x):  # raw logits, then sigmoid (as returned)
                ns=[NodeWithScore(node=copy.copy(n.node),score=f(n.score)) for n in seeds]
                pp=KGRetrievePostProcessor(dataset="bioasq",ents=ents,doc2kg=sub,chunks_index=ci,expansion="entity+siblings")
                exp=pp._postprocess_nodes(ns)
                gf=GraphFilterPostProcessor(dataset="bioasq",use_tpt=False,topk=10,ents=ents,doc2kg=sub,chunks_index=ci,reranker=rr)
                fin=gf._postprocess_nodes(exp,QueryBundle(q["body"]))
                outs.append(([n.node.id_ for n in exp[len(ns):]], [n.node.id_ for n in fin]))
            ctx_diff.append(dict(qid=qid, added_same=outs[0][0]==outs[1][0], added_set_same=set(outs[0][0])==set(outs[1][0]),
                                 final_same=set(outs[0][1])==set(outs[1][1]), n_final=(len(outs[0][1]),len(outs[1][1])),
                                 gold_final=tuple(sum(not x.startswith("ragmini_") for x in o[1]) for o in outs)))
print(f"\nre-derived dense/bm25/rrf seed docs vs saved: {600-mism}/600 identical")
print(f"union size mean {sum(union_sizes)/len(union_sizes):.1f} (min {min(union_sizes)}, max {max(union_sizes)})")
print("\n| Retriever | Hit@10 | Seed MRR | (n) |\n|---|---|---|---|")
ab={str(q["id"]):answer_bearing_docs(q) for q in dev}; qs=[k for k,v in ab.items() if v]
for r in R:
    print(f"| {r} | {sum(hit_rate_at_k(docs[r][k],ab[k],10) for k in qs)/len(qs):.3f} | {sum(retrieval_mrr(docs[r][k],ab[k]) for k in qs)/len(qs):.3f} | {len(qs)} |")
F,Dn="fuse_rerank","dense"
gold_new=sum(any(not x.startswith("ragmini_") and x not in chunks[Dn][k] for x in chunks[F][k]) for k in ab)
ab_new=sum(bool((set(docs[F][k])&ab[k])-set(docs[Dn][k])) for k in qs)
rescue=sum(hit_rate_at_k(docs[F][k],ab[k],10)>hit_rate_at_k(docs[Dn][k],ab[k],10) for k in qs)
lost=sum(hit_rate_at_k(docs[F][k],ab[k],10)<hit_rate_at_k(docs[Dn][k],ab[k],10) for k in qs)
gch=lambda r: sum(sum(not x.startswith("ragmini_") for x in chunks[r][k]) for k in ab)/len(ab)
print(f"\nquestions where fuse_rerank has a gold seed chunk dense missed: {gold_new}/200")
print(f"questions where fuse_rerank has an answer-bearing seed doc dense missed: {ab_new}/{len(qs)}")
print(f"Hit@10 rescued (dense 0 -> fuse 1): {rescue}; lost (dense 1 -> fuse 0): {lost}")
print("gold seed chunks / q: " + ", ".join(f"{r} {gch(r):.2f}" for r in R))
print(f"\nfuse_rerank seed logits < 0: {neg}/{tot} ({neg/tot:.1%})")
n=len(ctx_diff)
print(f"logits vs sigmoid (KG-64 entity+siblings): added set identical {sum(d['added_set_same'] for d in ctx_diff)}/{n}, added order identical {sum(d['added_same'] for d in ctx_diff)}/{n}, final context identical {sum(d['final_same'] for d in ctx_diff)}/{n}")
print(f"final context size mean: logits {sum(d['n_final'][0] for d in ctx_diff)/n:.2f}, sigmoid {sum(d['n_final'][1] for d in ctx_diff)/n:.2f}; gold in final: logits {sum(d['gold_final'][0] for d in ctx_diff)/n:.2f}, sigmoid {sum(d['gold_final'][1] for d in ctx_diff)/n:.2f}")
json.dump(dict(docs=docs,chunks=chunks,ctx_diff=ctx_diff), open(f"{S}/fuse_stage1.json","w"))
