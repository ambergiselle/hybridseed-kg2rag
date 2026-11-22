#!/usr/bin/env bash
# Context-window fix (fix/context-window), Setting B dev, KG2RAG mode, PYTHONHASHSEED 0: dense and dense+Q1-SPLADE RRF
# through the fixed pipeline (q1splade_full_dev.py answers stage, unchanged wrapper; run dir ctxfix/ with a copy of
# q1splade_full/seeds.json) -> stop vLLM by its parent `vllm serve` PID -> score (CPU). Dev only. Run:
#   nohup bash scripts/ctxfix_dev_driver.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/ctxfix_dev.log 2>&1 &
# A remaining prompt split now raises in the synthesizer, so the run fails loudly (no OOM fallback either: the reader
# settings stay frozen at RERANK_BS 8; an OOM stops the driver).
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_ctxfix
RD=$M/output/bioasq/lexical/answers/ctxfix
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/code
echo "[$(ts)] === ctxfix_dev driver start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$) ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
echo "[$(ts)] pipeline change vs 52a0132 (expected: context window + tokenizer + split guard only):"
git diff --stat 52a0132 HEAD -- kg_rag_distractor.py retrievers.py pools.py util evaluate.py
git diff --quiet 52a0132 HEAD -- retrievers.py pools.py evaluate.py util/kg_post_processor.py util/prompt_helper.py || { echo "[$(ts)] unexpected pipeline change; refusing"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
echo "[$(ts)] GPU before start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
mkdir -p $RD
[ -e $RD/seeds.json ] || cp -n $M/output/bioasq/lexical/answers/q1splade_full/seeds.json $RD/seeds.json
cmp -s $RD/seeds.json $M/output/bioasq/lexical/answers/q1splade_full/seeds.json || { echo "[$(ts)] seeds.json copy differs; refusing"; exit 1; }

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
VLOG=$LOGS/vllm_ctxfix_dev.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_ctxfix_dev.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY"

echo "[$(ts)] --- stage: answers, Setting B KG2RAG mode, PYTHONHASHSEED 0 ---"
for run in B_kg_dense B_kg_q1s; do
  RLOG=$LOGS/ctxfix_dev.${run}_h0.bs8.log
  echo "[$(ts)] [PYTHONHASHSEED=0] run $run RERANK_BS=8 log $RLOG"
  PYTHONHASHSEED=0 $PY -u tools/q1splade_full_dev.py --stage answers --run $run --rerank_bs 8 --run_dir $RD 2>&1 | tee -a $RLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "[$(ts)] [PYTHONHASHSEED=0] $run failed (rc $RC; see $RLOG); stopping"; exit 1; }
done

echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm

echo "[$(ts)] --- stage: score (CPU, PYTHONHASHSEED=0) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/ctxfix_score.py
echo "[$(ts)] === ctxfix_dev driver done (score rc $?) ==="
