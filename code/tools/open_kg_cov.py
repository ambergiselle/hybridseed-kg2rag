"""Step-3 sizing for open retrieval in KG2RAG mode (proposal only; CPU; no LLM; never reads test_1400.json):
    CUDA_VISIBLE_DEVICES="" python tools/open_kg_cov.py
KG-64 coverage (extract_subkgs, extract_subkgs_hard) of the open dense / dense+Q1-SPLADE RRF top-10s
(open_seeds_dev.json), and shared-pool sizes (dense top-N U Q1s-RRF top-N, +/- same-PMID siblings) with the
passages never extracted. CPU encoders, so the deeper lists are approximate (top-10 agreement with the saved
lists printed; 198 / 195 of 200 on 2026-11-22). Gold corpus ids are md5(stripped text) while KG chunk keys are
md5(raw text): dev raw keys come from dev_200.json; non-dev gold not found is an upper bound.
"""
import json, os, sys, numpy as np, scipy.sparse as sp
M="/media/gsk/disk4t/amber/projects/KG2RAG"; W=M+"_wt_lexical/code"
sys.path.insert(0,W); sys.path.insert(1,W+"/tools")
os.chdir(W)
from open_step0 import load_corpus, ranked_top
from lexical_dev import minrank
corpus,_=load_corpus(f"{M}/output/bioasq/open/corpus.jsonl"); ids=[c["id"] for c in corpus]
dev=json.load(open("../data/bioasq/dev_200.json")); gen=json.load(open(f"{M}/output/bioasq/lexical/q1_generations_dev.json"))["generations"]
seeds=json.load(open(f"{M}/output/bioasq/lexical/answers/open_seeds_dev.json"))["seeds"]
def load(d):
    out={}
    for f in os.listdir(d):
        if f.endswith(".json"): out[f[:-5]]=json.load(open(f"{d}/{f}"))
    return out
KG={n:load(f"{M}/data/bioasq/kgs/{n}") for n in ("extract_subkgs","extract_subkgs_hard")}
# chunk key -> status per folder (any doc key)
import hashlib
RAW={}
for q in dev:
    for sn in q["snippets"]:
        RAW.setdefault(hashlib.md5(sn["text"].strip().encode()).hexdigest()[:12],set()).add(hashlib.md5(sn["text"].encode()).hexdigest()[:12])
def status(i):
    c=corpus[i]; ck=c["id"] if c["source"]=="ragmini" else c["id"][5:]
    keys=[ck] if c["source"]=="ragmini" else [ck]+sorted(RAW.get(ck,()))
    dk_r=c["id"] if c["source"]=="ragmini" else None
    st={}
    for n,kg in KG.items():
        if dk_r: v=kg.get(dk_r,{}).get(ck)
        else: v=next((kg[d][k] for k in keys for d in CK.get(n,{}).get(k,[])),None)
        st[n]="trip" if v else ("empty" if v is not None else "absent")
    return st
CK={n:{} for n in KG}
for n,kg in KG.items():
    for d,ch in kg.items():
        if d.startswith("ragmini_"): continue
        for k in ch: CK[n].setdefault(k,[]).append(d)
# dense / Q1s full scores on CPU
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
emb=HuggingFaceEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1",device="cpu")
P=np.load(f"{M}/output/bioasq/open/corpus_emb.npy"); S=sp.load_npz(f"{M}/output/bioasq/lexical/splade_open_csr.npz")
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
tok=AutoTokenizer.from_pretrained("naver/splade-cocondenser-ensembledistil"); mdl=AutoModelForMaskedLM.from_pretrained("naver/splade-cocondenser-ensembledistil").eval()
def spl(t):
    e=tok([t],max_length=256,truncation=True,return_tensors="pt")
    with torch.no_grad(): v=torch.log1p(torch.relu(mdl(**e).logits)).amax(1)[0].numpy()
    return v
pos={c:i for i,c in enumerate(ids)}
NS=(10,20,30,50); res={N:[] for N in NS}; agree={"dense":0,"q1s":0}; top10={}
for q in dev:
    qid=str(q["id"])
    d=P@np.asarray(emb.get_query_embedding(q["body"]),dtype=np.float32)
    s=S@spl(f"{q['body']} {gen[qid]}")
    f=1/(60+minrank(d))+1/(60+minrank(s))
    D=ranked_top(d,ids,qid,50); Q=ranked_top(f,ids,qid,50)
    agree["dense"]+=D[:10]==[pos[x.split("##")[1]] for x,_ in seeds["dense"][qid]]
    agree["q1s"]+=Q[:10]==[pos[x.split("##")[1]] for x,_ in seeds["rrf_Q1s"][qid]]
    top10[qid]=(set(pos[x.split("##")[1]] for x,_ in seeds["dense"][qid]), set(pos[x.split("##")[1]] for x,_ in seeds["rrf_Q1s"][qid]))
    for N in NS: res[N].append(set(D[:N])|set(Q[:N])|top10[qid][0]|top10[qid][1])
print("CPU top-10 agreement with saved open seeds:",agree)
# siblings: same pmid
bypm={}
for i,c in enumerate(corpus): bypm.setdefault(c["pmid"],[]).append(i)
ST={}
def st(i):
    if i not in ST: ST[i]=status(i)
    return ST[i]
def summ(name,sets):
    u=set().union(*sets)
    lack={n:sum(st(i)[n]!="trip" for i in u) for n in KG}
    absent_both=[i for i in u if all(st(i)[n]=="absent" for n in KG)]
    nott=[i for i in u if all(st(i)[n]!="trip" for n in KG)]
    src={s:sum(corpus[i]["source"]==s for i in absent_both) for s in ("ragmini","gold")}
    print(f"{name}: mean/q {np.mean([len(x) for x in sets]):.1f}; unique {len(u)}; lacking triplets: {lack}; lacking in both {len(nott)}; never extracted in either {len(absent_both)} {src}; extraction @4.7/s = {len(absent_both)/4.7/60:.1f} min")
for arm,j in (("dense top-10",0),("dense+Q1s RRF top-10",1)):
    sets=[top10[str(q['id'])][j] for q in dev]; summ(arm,sets)
    perq=[sum(all(st(i)[n]!="trip" for n in KG) for i in s) for s in sets]; print("   per-q passages lacking triplets in both: mean",np.mean(perq),"q with >=1:",sum(x>0 for x in perq))
    sib=[set(k for i in s for k in bypm[corpus[i]["pmid"]])-s for s in sets]; print("   same-PMID siblings not in top-10: mean/q",np.mean([len(x) for x in sib]))
summ("union of both top-10s",[a|b for a,b in top10.values()])
for N in NS:
    sets=res[N]; sib=[x|set(k for i in x for k in bypm[corpus[i]["pmid"]]) for x in sets]
    summ(f"pool dense top-{N} U Q1sRRF top-{N}",sets); summ(f"   + same-PMID siblings",sib)
import hashlib
devkeys={hashlib.md5(s["text"].encode()).hexdigest()[:12] for q in dev for s in q["snippets"]}
devkeys2={hashlib.md5(s["text"].strip().encode()).hexdigest()[:12] for q in dev for s in q["snippets"]}
def split(name,sets):
    u=set().union(*sets); ab=[i for i in u if all(st(i)[n]=="absent" for n in KG) and corpus[i]["source"]=="gold"]
    print(name,"never-extracted gold:",len(ab),"dev-gold:",sum(corpus[i]["id"][5:] in devkeys|devkeys2 for i in ab),"non-dev:",sum(corpus[i]["id"][5:] not in devkeys|devkeys2 for i in ab))
split("dense top-10",[top10[str(q['id'])][0] for q in dev]); split("q1s top-10",[top10[str(q['id'])][1] for q in dev])
split("union top-10",[a|b for a,b in top10.values()]); split("pool30",res[30])
