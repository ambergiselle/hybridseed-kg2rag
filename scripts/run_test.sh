#!/usr/bin/env bash
# The full open-retrieval test (code/run_test.py, every stage), detached:
#   setsid nohup bash scripts/run_test.sh [NAME] >> $KG2RAG_ROOT/output/logs/run_test.log 2>&1 < /dev/null &
# NAME = output folder under output/bioasq/ (default test_open_rerun; never an existing run: no file is overwritten).
# Environment: KG2RAG_ROOT (data/, model/, output/; default this checkout), PY (python), VLLM (vllm executable).
# Stages: seeds (GPU encoders) -> start vLLM -> kg -> answers x 7 -> timing -> stop vLLM -> cost (GPU) -> latency (CPU)
# -> score (CPU). PYTHONHASHSEED=0 in every stage. vLLM is started here and stopped only via its own parent PID.
# Needs the whole GPU (24 GB): refuses to start if a vLLM server or any other GPU process is running.
set -uo pipefail
ts() { date '+%F %T'; }
W=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # this checkout (code)
export KG2RAG_ROOT=${KG2RAG_ROOT:-$W}
NAME=${1:-test_open_rerun}
PY=${PY:-python}
VLLM=${VLLM:-vllm}
LOGS=$KG2RAG_ROOT/output/logs
mkdir -p "$LOGS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
cd "$W/code"
echo "[$(ts)] === run_test start ($(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), PID $$) name=$NAME root=$KG2RAG_ROOT ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "[$(ts)] GPU not empty; refusing"; exit 1; }

run() { echo "[$(ts)] --- $* ---"; $PY -u run_test.py --name "$NAME" "$@" || { echo "[$(ts)] stage failed: $*"; stop_vllm; exit 1; }; }
VPID=""
start_vllm() {
  echo "[$(ts)] starting vLLM (log $LOGS/vllm_$NAME.log)"
  setsid $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 \
    --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager >> "$LOGS/vllm_$NAME.log" 2>&1 < /dev/null &
  VPID=$!
  for _ in $(seq 120); do curl -sf localhost:8000/v1/models >/dev/null && { echo "[$(ts)] vLLM up (parent PID $VPID)"; return 0; }; sleep 5; done
  echo "[$(ts)] vLLM did not come up"; stop_vllm; exit 1
}
stop_vllm() {
  [ -n "$VPID" ] || return 0
  echo "[$(ts)] stopping vLLM: SIGTERM to parent PID $VPID only"
  kill -TERM "$VPID" 2>/dev/null; for _ in $(seq 60); do kill -0 "$VPID" 2>/dev/null || break; sleep 2; done
  VPID=""
}

run --stage seeds
start_vllm
run --stage kg
for R in bm25s mxbai_dense mxbai_bm25s medcpt_dense medcpt_bm25s minilm_dense minilm_bm25s; do run --stage answers --run $R; done
run --stage timing
stop_vllm
run --stage cost
run --stage latency
run --stage score
echo "[$(ts)] === run_test done: $KG2RAG_ROOT/output/bioasq/$NAME/results.md ==="
