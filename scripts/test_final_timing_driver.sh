#!/usr/bin/env bash
# Final Setting B TEST run, timing study only (rerun after the CUDA OOM of the first attempt; no answer runs):
# vLLM 0.72 -> timing study (real pipeline, 5 warm-up + 100 test questions per configuration, one request at a time; one
# configuration's models loaded at a time and freed before the next; RERANK_BS 8) -> stop vLLM by its parent `vllm serve`
# PID -> fill Table 2's end-to-end column. Never touches output/bioasq/test/. Run detached:
#   setsid nohup bash scripts/test_final_timing_driver.sh >> $KG2RAG_ROOT/output/logs/test_final_timing.log 2>&1 < /dev/null &
set -uo pipefail
ts() { date '+%F %T'; }
W=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # this checkout (code)
export KG2RAG_ROOT=${KG2RAG_ROOT:-$W}  # data/, model/, output/ (also read by the Python tools)
M=$KG2RAG_ROOT
LOGS=$M/output/logs
PY=${PY:-python}
VLLM=${VLLM:-vllm}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
cd $W/code
echo "[$(ts)] === test_final TIMING driver start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$, session $(ps -o sid= -p $$)) ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
# The results were produced with the pipeline of test/final 26848f3 and the KG-64 extractor of ce5ca3b (branch
# archive/pre-cleanup); clean/final removes unused options only (seeds and scores re-verified, see README).
[ -e $M/output/bioasq/test_final/timing.json ] && { echo "[$(ts)] timing.json exists; refusing"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "[$(ts)] GPU not empty; refusing"; exit 1; }
SNAP=$M/output/bioasq/test_final/output_test_before.md5
( cd $M/output/bioasq/test && md5sum -c --quiet $SNAP ) || { echo "[$(ts)] output/bioasq/test/ does not match $SNAP; refusing"; exit 1; }
echo "[$(ts)] md5 snapshot still matches output/bioasq/test/"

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
VLOG=$LOGS/vllm_test_final_timing.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_test_final_timing.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY; GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

echo "[$(ts)] --- stage: timing study (real pipeline, 5 warm-up + 100 test questions per configuration, one at a time) ---"
TLOG=$LOGS/test_final.timing2.log
echo "[$(ts)] [PYTHONHASHSEED=0] timing RERANK_BS=8 log $TLOG"
PYTHONHASHSEED=0 $PY -u tools/test_final.py --stage timing 2>&1 | tee -a $TLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
RC=${PIPESTATUS[0]}
echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm
[ $RC -eq 0 ] || { echo "[$(ts)] [PYTHONHASHSEED=0] timing stage failed (rc $RC; see $TLOG)"; exit 1; }
( cd $M/output/bioasq/test && md5sum -c --quiet $SNAP ) && echo "[$(ts)] output/bioasq/test/ unchanged" || echo "[$(ts)] WARNING output/bioasq/test/ changed"
echo "[$(ts)] --- stage: fill Table 2 end-to-end column (CPU) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/test_final.py --stage timing_fill
echo "[$(ts)] === test_final TIMING driver done (fill rc $?) ==="
