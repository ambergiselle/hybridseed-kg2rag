"""Attribute the logit-vs-sigmoid downstream differences found by tools/fuse_stage1.py.
Run from code/ after it:  python tools/fuse_attr.py <out_dir>
For each dev question whose final context (or sibling set) differed, re-runs KG-64
entity+siblings expansion + GraphFilter on the fuse_rerank seeds with scores as raw
logits, logits + 20 (same arithmetic, all positive) and sigmoid:
logit != logit+20  -> caused by the sign (GraphFilter's 0.0-weight query edges);
logit+20 != sigmoid -> caused by sigmoid's nonlinearity (averaging in the expansion)."""
import json, os, sys, math, copy
sys.path.insert(0, os.getcwd())
import logging; logging.disable(logging.WARNING)
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import QueryBundle, NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from FlagEmbedding import FlagReranker
from kg_rag_distractor import bioasq_candidates, build_chunks, read_kg, load_ragmini_corpus
from retrievers import build_retriever
from util.kg_post_processor import KGRetrievePostProcessor, GraphFilterPostProcessor
D="../data/bioasq"; S=sys.argv[1]
st=json.load(open(f"{S}/fuse_stage1.json")); diff={d["qid"] for d in st["ctx_diff"] if not d["final_same"] or not d["added_set_same"]}
Settings.embed_model = HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1", device="cuda")
rr = FlagReranker(model_name_or_path="BAAI/bge-reranker-large", device="cuda", batch_size=8)
dev=[q for q in json.load(open(f"{D}/dev_200.json")) if str(q["id"]) in diff]; saved=json.load(open(f"{D}/distractors_15.json"))
lookup, all_ids = load_ragmini_corpus(); kg=read_kg(f"{D}/kgs/extract_subkgs")
logit=lambda s: math.log(min(max(s,1e-12),1-1e-12)/(1-min(max(s,1e-12),1-1e-12)))  # fuse_rerank scores are sigmoid(logit)
F={"logit":logit,"logit+20":lambda s:logit(s)+20,"sigmoid":lambda s:s}
for q in dev:
    c=bioasq_candidates(q,lookup,all_ids,15,saved=saved); ents,dc,ci,sub=build_chunks(c,kg); idx=VectorStoreIndex(dc,show_progress=False)
    seeds=build_retriever("fuse_rerank",idx,dc,top_k=10,qid=q["id"],reranker=rr).retrieve(q["body"])
    res={}
    for name,f in F.items():
        ns=[NodeWithScore(node=copy.copy(n.node),score=f(n.score)) for n in seeds]
        pp=KGRetrievePostProcessor(dataset="bioasq",ents=ents,doc2kg=sub,chunks_index=ci,expansion="entity+siblings")
        exp=pp._postprocess_nodes(ns); sib={n.node.id_ for n in pp._title_expand(ns)[len(ns):]}
        fin=GraphFilterPostProcessor(dataset="bioasq",use_tpt=False,topk=10,ents=ents,doc2kg=sub,chunks_index=ci,reranker=rr)._postprocess_nodes(exp,QueryBundle(q["body"]))
        res[name]=(frozenset(sib),frozenset(n.node.id_ for n in fin))
    print(q["id"], "siblings: logit==+20", res["logit"][0]==res["logit+20"][0], "+20==sig", res["logit+20"][0]==res["sigmoid"][0],
          "| final: logit==+20", res["logit"][1]==res["logit+20"][1], "+20==sig", res["logit+20"][1]==res["sigmoid"][1],
          "| sizes", [len(v[1]) for v in res.values()], "gold", [sum(not x.startswith("ragmini_") for x in v[1]) for v in res.values()], flush=True)
