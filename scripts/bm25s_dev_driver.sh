#!/usr/bin/env bash
# MiniLM + bm25s RRF (EXPLORATORY): seeds + checks (GPU, no vLLM) -> vLLM 0.72 -> KG-64 extraction for the open pool (new files
# only) -> coverage -> 2 answer runs (open, Setting B) at PYTHONHASHSEED 0 -> stop vLLM by its parent `vllm serve` PID -> score.
# Dev only. Run detached:
#   setsid nohup bash scripts/bm25s_dev_driver.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/bm25s_dev.log 2>&1 < /dev/null &
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_bm25s
RD=$M/output/bioasq/embedders/bm25s
KGD=$M/data/bioasq/kgs
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/code
echo "[$(ts)] === bm25s_dev driver start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$, session $(ps -o sid= -p $$)) ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
git diff --quiet e063e00 HEAD -- pools.py util evaluate.py || { echo "[$(ts)] pipeline files other than the lexical option differ from e063e00; refusing"; exit 1; }
echo "[$(ts)] pipeline change vs e063e00 (expected: the lexical option only):"; git diff --stat e063e00 HEAD -- kg_rag_distractor.py retrievers.py
git diff --quiet ce5ca3b -- preprocess/extract_kg_bioasq_kg64.py || { echo "[$(ts)] KG-64 extractor differs from ce5ca3b; refusing"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "[$(ts)] GPU not empty; refusing"; exit 1; }
SNAP=$RD/kg_open_before.md5
[ -e $SNAP ] && { echo "[$(ts)] $SNAP exists; refusing"; exit 1; }
( cd $KGD && find extract_subkgs_open extract_subkgs_open2 $( [ -d extract_subkgs_open3 ] && echo extract_subkgs_open3 ) -type f | sort | xargs md5sum ) > $SNAP
echo "[$(ts)] md5 snapshot of $(wc -l < $SNAP) existing open KG files -> $SNAP"

echo "[$(ts)] --- stage: seeds + checks (GPU encoder; no vLLM) ---"
$PY -u tools/bm25s_dev.py --stage seeds || { echo "[$(ts)] seeds stage failed; not starting vLLM"; exit 1; }

VP=""
stop_vllm() {  # SIGTERM to the parent `vllm serve` PID only; never escalated
  [ -n "$VP" ] || return 0
  if kill -0 $VP 2>/dev/null; then
    echo "[$(ts)] stopping vLLM: SIGTERM to parent vllm serve PID $VP only"
    kill $VP
    for i in $(seq 1 120); do kill -0 $VP 2>/dev/null || break; sleep 1; done
    kill -0 $VP 2>/dev/null && echo "[$(ts)] WARNING vLLM parent $VP still alive 120 s after SIGTERM (not escalated)" || echo "[$(ts)] vLLM parent $VP exited"
  fi
  VP=""
  sleep 5
  echo "[$(ts)] GPU after stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
}
trap stop_vllm EXIT

echo "[$(ts)] --- stage: start vLLM (0.72) ---"
VLOG=$LOGS/vllm_bm25s_dev.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_bm25s_dev.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY"

echo "[$(ts)] --- stage: KG-64 extraction, rag-mini (extractor ce5ca3b, carrier dev index 0) -> extract_subkgs_open (new files only) ---"
for attempt in 1 2; do
  $PY -u preprocess/extract_kg_bioasq_kg64.py --split dev --start 0 --end 1 \
      --distractors $RD/extract_ragmini_distractors.json --out_dir $KGD/extract_subkgs_open 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] rag-mini extraction failed (attempt $attempt)"; exit 1; }
done
echo "[$(ts)] --- stage: KG-64 extraction, gold (extract_triplets wrapper, corpus text; new files only) ---"
for attempt in 1 2; do
  $PY -u tools/bm25s_dev.py --stage extract_gold || { echo "[$(ts)] gold extraction failed (attempt $attempt)"; exit 1; }
done
( cd $KGD && md5sum -c --quiet $SNAP ) && echo "[$(ts)] all $(wc -l < $SNAP) pre-existing open KG files unchanged" || { echo "[$(ts)] a pre-existing KG file changed; stopping"; exit 1; }

echo "[$(ts)] --- stage: checks + coverage section (before answers) ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/bm25s_dev.py --stage coverage || { echo "[$(ts)] coverage stage failed; stopping"; exit 1; }

echo "[$(ts)] --- stage: answers, KG2RAG mode, PYTHONHASHSEED 0 ---"
for run in open_minilm_bm25s B_minilm_bm25s; do
  RLOG=$LOGS/bm25s_dev.${run}_h0.bs8.log
  echo "[$(ts)] [PYTHONHASHSEED=0] run $run RERANK_BS=8 log $RLOG"
  PYTHONHASHSEED=0 $PY -u tools/bm25s_dev.py --stage answers --run $run 2>&1 | tee -a $RLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "[$(ts)] [PYTHONHASHSEED=0] $run failed (rc $RC; see $RLOG); stopping"; exit 1; }
done

echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm

echo "[$(ts)] --- stage: score (CPU, PYTHONHASHSEED=0) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/bm25s_dev.py --stage score
echo "[$(ts)] === bm25s_dev driver done (score rc $?) ==="
