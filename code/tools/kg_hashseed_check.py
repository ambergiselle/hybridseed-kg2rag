"""Hash-seed check of the frozen KG2RAG chain (no LLM). From code/, GPU (mxbai + bge-reranker-large batch 8):
    PYTHONHASHSEED=<s> python tools/kg_hashseed_check.py <diff_questions.json> <out.json>
For the questions whose supporting chunks differed between the saved dev_kg_dense_hardB_entsib.json and the
q1splade_full B_kg_dense.json rerun (diff_questions.json["diff"]) plus the first 20 other dev questions
(controls), re-runs dense seeds -> KGRetrievePostProcessor(entity+siblings) -> GraphFilterPostProcessor ->
NaivePostprocessor exactly as kg_rag_distractor.process_sample and writes the final chunk lists (= "sp").
Used 2026-11-22 with seeds 0, 1, 2 and a repeat of 0 (outputs in q1splade_full/hashseed_diag/).
"""
import json, os, sys, logging
logging.disable(logging.WARNING)
M="/media/gsk/disk4t/amber/projects/KG2RAG"; sys.path.insert(0,os.getcwd())
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import QueryBundle
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from FlagEmbedding import FlagReranker
import kg_rag_distractor as K
from retrievers import build_retriever
from util.kg_post_processor import KGRetrievePostProcessor, GraphFilterPostProcessor, NaivePostprocessor
D=json.load(open(sys.argv[1])); old=json.load(open(f"{M}/output/bioasq/thesis2/dev_kg_dense_hardB_entsib.json"))["sp"]
new=json.load(open(f"{M}/output/bioasq/lexical/answers/q1splade_full/B_kg_dense.json"))["sp"]
Settings.embed_model=HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1",device="cuda")
rr=FlagReranker(model_name_or_path=f"{M}/model/bge-reranker-large",device="cuda",batch_size=8)
kg=K.read_kg(f"{M}/data/bioasq/kgs/extract_subkgs_hard"); lookup,ids=K.load_ragmini_corpus()
dist=json.load(open("../data/bioasq/distractors_hard15.json")); dev={str(q["id"]):q for q in json.load(open("../data/bioasq/dev_200.json"))}
ctrl=[q for q in dev if q not in D["diff"]][:20]; out={}
for qid in D["diff"]+ctrl:
    q=dev[qid]; ents,dc,ci,sub=K.build_chunks(K.bioasq_candidates(q,lookup,ids,15,saved=dist),kg)
    seeds=build_retriever("dense",VectorStoreIndex(dc),dc,top_k=10,qid=q["id"]).retrieve(q["body"])
    qb=QueryBundle(q["body"]); n=KGRetrievePostProcessor(dataset="bioasq",ents=ents,doc2kg=sub,chunks_index=ci,expansion="entity+siblings").postprocess_nodes(seeds,qb)
    n=GraphFilterPostProcessor(dataset="bioasq",use_tpt=False,topk=10,ents=ents,doc2kg=sub,chunks_index=ci,reranker=rr).postprocess_nodes(n,qb)
    n=NaivePostprocessor(dataset="bioasq").postprocess_nodes(n,qb)
    out[qid]=[x.node.id_.split("##") for x in n]
d=D["diff"]
print(f"seed={os.environ.get('PYTHONHASHSEED')}: diff-q (19) =old {sum(out[q]==old[q] for q in d)} =new {sum(out[q]==new[q] for q in d)} | controls (20) =old {sum(out[q]==old[q] for q in ctrl)}")
json.dump(out,open(f"{sys.argv[2]}","w"))
