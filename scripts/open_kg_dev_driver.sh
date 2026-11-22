#!/usr/bin/env bash
# KG2RAG mode, dense vs dense+Q1-SPLADE RRF, Setting B (reused seed-0 runs) + open retrieval (new), PYTHONHASHSEED 0.
# pool (GPU, no vLLM) -> vLLM 0.72 -> KG-64 extraction into the NEW folder data/bioasq/kgs/extract_subkgs_open/
# (rag-mini: extractor ce5ca3b unchanged; gold: open_kg_dev extract_gold; each run twice so failed requests retry)
# -> coverage section (before answers) -> 2 open answer runs (PYTHONHASHSEED=0) -> stop vLLM by its parent
# `vllm serve` PID -> score (CPU). Dev only. Run:
#   nohup bash scripts/open_kg_dev_driver.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/open_kg_dev.log 2>&1 &
# Reranker batch 8 with expandable segments; on CUDA OOM a run restarts from question 0 at batch 4 (dev rule; the OOM
# attempt's .partial is moved aside, not deleted).
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_lexical
RD=$M/output/bioasq/lexical/answers/kg_final
OKG=$M/data/bioasq/kgs/extract_subkgs_open
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/code
echo "[$(ts)] === open_kg_dev driver start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$) ==="
git diff --quiet 52a0132 -- kg_rag_distractor.py retrievers.py pools.py util evaluate.py || { echo "[$(ts)] pipeline files differ from 52a0132; refusing"; exit 1; }
git diff --quiet ce5ca3b -- preprocess/extract_kg_bioasq_kg64.py || { echo "[$(ts)] KG-64 extractor differs from ce5ca3b; refusing"; exit 1; }
git diff --quiet HEAD -- tools/open_kg_dev.py ../scripts/open_kg_dev_driver.sh || { echo "[$(ts)] uncommitted changes in the tool/driver; refusing"; exit 1; }
[ -e $OKG ] && { echo "[$(ts)] $OKG already exists; refusing (new folder only)"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
echo "[$(ts)] GPU before start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"

echo "[$(ts)] --- stage: pool (GPU: mxbai + SPLADE; no vLLM) ---"
$PY -u tools/open_kg_dev.py --stage pool || { echo "[$(ts)] pool stage failed; not starting vLLM"; exit 1; }
CAR=$($PY -c "import json; print(json.load(open('$RD/pool.json'))['meta']['carrier']['index'])")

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
VLOG=$LOGS/vllm_open_kg_dev.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_open_kg_dev.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY"

echo "[$(ts)] --- stage: KG-64 extraction, rag-mini (extractor ce5ca3b, carrier dev index $CAR) -> $OKG ---"
for attempt in 1 2; do
  $PY -u preprocess/extract_kg_bioasq_kg64.py --split dev --start $CAR --end $((CAR + 1)) \
      --distractors $RD/extract_ragmini_distractors.json --out_dir $OKG 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] rag-mini extraction failed (attempt $attempt)"; exit 1; }
done
echo "[$(ts)] --- stage: KG-64 extraction, gold (extract_triplets wrapper, corpus text) -> $OKG ---"
for attempt in 1 2; do
  $PY -u tools/open_kg_dev.py --stage extract_gold || { echo "[$(ts)] gold extraction failed (attempt $attempt)"; exit 1; }
done
echo "[$(ts)] new folder: $(ls $OKG | wc -l) files"

echo "[$(ts)] --- stage: coverage (before answers) ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/open_kg_dev.py --stage coverage || { echo "[$(ts)] coverage stage failed; stopping"; exit 1; }

answer_run() {  # $1 = arm
  local arm=$1 ok=0
  for bs in 8 4; do
    local RLOG=$LOGS/open_kg_dev.${arm}_h0.bs$bs.log
    echo "[$(ts)] [PYTHONHASHSEED=0] open KG2RAG $arm RERANK_BS=$bs log $RLOG"
    PYTHONHASHSEED=0 $PY -u tools/open_kg_dev.py --stage answers --arm $arm --rerank_bs $bs 2>&1 | tee -a $RLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
    local RC=${PIPESTATUS[0]}
    [ $RC -eq 0 ] && { ok=1; break; }
    if [ $bs = 8 ] && grep -aq "OutOfMemoryError" $RLOG; then
      echo "[$(ts)] [PYTHONHASHSEED=0] OOM in $arm at RERANK_BS=8; restarting from question 0 at RERANK_BS=4"
      [ -e $RD/open_kg_${arm}_h0.json.partial ] && mv $RD/open_kg_${arm}_h0.json.partial $RD/open_kg_${arm}_h0.json.partial.oom_bs8
      continue
    fi
    echo "[$(ts)] [PYTHONHASHSEED=0] $arm failed (rc $RC, RERANK_BS=$bs; see $RLOG); stopping"
    break
  done
  [ $ok = 1 ]
}
echo "[$(ts)] --- stage: answers, open retrieval KG2RAG mode, PYTHONHASHSEED 0 ---"
for arm in dense q1s; do answer_run $arm || exit 1; done

echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm

echo "[$(ts)] --- stage: score (CPU, PYTHONHASHSEED=0) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/open_kg_dev.py --stage score
echo "[$(ts)] === open_kg_dev driver done (score rc $?) ==="
