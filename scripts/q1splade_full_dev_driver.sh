#!/usr/bin/env bash
# dense+Q1-SPLADE RRF vs dense, full dev evaluation: seeds (GPU, no vLLM) -> vLLM 0.72 -> 4 Setting B answer
# runs (wrapper checks first, per mode) -> stop vLLM by its parent `vllm serve` PID -> score (CPU).
# Dev only. Run from anywhere:
#   nohup bash scripts/q1splade_full_dev_driver.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/q1splade_full_dev.log 2>&1 &
# Reranker batch 8 with expandable segments; on CUDA OOM a run restarts from question 0 at batch 4 (dev rule,
# never mixed within a run; the OOM attempt's .partial is moved aside, not deleted).
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_lexical
RD=$M/output/bioasq/lexical/answers/q1splade_full
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/code
echo "[$(ts)] === q1splade_full_dev start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$) ==="
git diff --quiet 52a0132 -- kg_rag_distractor.py retrievers.py pools.py util evaluate.py || { echo "[$(ts)] pipeline files differ from 52a0132; refusing"; exit 1; }
git diff --quiet HEAD -- tools/q1splade_full_dev.py ../scripts/q1splade_full_dev_driver.sh || { echo "[$(ts)] uncommitted changes in the tool/driver; refusing"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
echo "[$(ts)] GPU before start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"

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

echo "[$(ts)] --- stage: seeds (GPU: mxbai + SPLADE; no vLLM) ---"
$PY -u tools/q1splade_full_dev.py --stage seeds || { echo "[$(ts)] seeds stage failed; not starting vLLM"; exit 1; }

echo "[$(ts)] --- stage: start vLLM (0.72) ---"
VLOG=$LOGS/vllm_q1splade_full_dev.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_q1splade_full_dev.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY"

echo "[$(ts)] --- stage: answers (4 Setting B runs) ---"
for run in B_kg_dense B_kg_q1s B_plain_dense B_plain_q1s; do
  ok=0
  for bs in 8 4; do
    RLOG=$LOGS/q1splade_full_dev.$run.bs$bs.log
    $PY -u tools/q1splade_full_dev.py --stage answers --run $run --rerank_bs $bs 2>&1 | tee -a $RLOG | grep -vE 'it/s\]|s/it\]|^\s*$'
    RC=${PIPESTATUS[0]}
    [ $RC -eq 0 ] && { ok=1; break; }
    if [ $bs = 8 ] && grep -aq "OutOfMemoryError" $RLOG; then
      echo "[$(ts)] OOM in $run at RERANK_BS=8; restarting from question 0 at RERANK_BS=4"
      [ -e $RD/$run.json.partial ] && mv $RD/$run.json.partial $RD/$run.json.partial.oom_bs8
      continue
    fi
    echo "[$(ts)] $run failed (rc $RC, RERANK_BS=$bs; see $RLOG); stopping"
    break
  done
  [ $ok = 1 ] || exit 1
done

echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm

echo "[$(ts)] --- stage: score (CPU) ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/q1splade_full_dev.py --stage score
echo "[$(ts)] === q1splade_full_dev done (score rc $?) ==="
