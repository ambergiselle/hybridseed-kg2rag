#!/usr/bin/env bash
# Final Setting B TEST run: seeds + checks (GPU, no vLLM) -> CPU latency (no vLLM) -> vLLM 0.72 -> 7 KG2RAG answer runs on the
# 1,400 test questions (PYTHONHASHSEED 0) -> timing study (real pipeline, 5 warm-up + 100 questions) -> stop vLLM by its parent
# `vllm serve` PID -> score. Never touches output/bioasq/test/. Run detached:
#   setsid nohup bash scripts/test_final_driver.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/test_final.log 2>&1 < /dev/null &
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_testfinal
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0  # every stage (seeds, latency, answers, timing, score) runs with the same hash seed
cd $W/code
echo "[$(ts)] === test_final driver start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$, session $(ps -o sid= -p $$)) ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
git diff --quiet e063e00 HEAD -- pools.py util evaluate.py || { echo "[$(ts)] pipeline files differ from e063e00 beyond the lexical option; refusing"; exit 1; }
echo "[$(ts)] pipeline vs e063e00 (expected: the bm25s lexical option + the --overflow_fallback flag, enabled in all 7 runs):"; git diff --stat e063e00 HEAD -- kg_rag_distractor.py retrievers.py
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "[$(ts)] GPU not empty; refusing"; exit 1; }
SNAP=$M/output/bioasq/test_final/output_test_before.md5
if [ -e $SNAP ]; then  # from an earlier attempt: must still describe output/bioasq/test/ exactly
  [ "$(wc -l < $SNAP)" -eq "$(find $M/output/bioasq/test -type f | wc -l)" ] && ( cd $M/output/bioasq/test && md5sum -c --quiet $SNAP ) || { echo "[$(ts)] $SNAP does not match output/bioasq/test/; refusing"; exit 1; }
  echo "[$(ts)] md5 snapshot $SNAP (earlier attempt) still matches output/bioasq/test/"
else
  ( cd $M/output/bioasq/test && find . -type f | sort | xargs md5sum ) > $SNAP; echo "[$(ts)] md5 snapshot of $(wc -l < $SNAP) files in output/bioasq/test/ (must stay unchanged)"
fi

echo "[$(ts)] --- stage: seeds + checks (GPU encoders; no vLLM) ---"
PYTHONHASHSEED=0 $PY -u tools/test_final.py --stage seeds || { echo "[$(ts)] seeds stage failed; not starting vLLM"; exit 1; }
echo "[$(ts)] --- stage: CPU query latency (open corpus; no vLLM) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/test_final.py --stage latency || { echo "[$(ts)] latency stage failed"; exit 1; }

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
VLOG=$LOGS/vllm_test_final.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_test_final.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY"

echo "[$(ts)] --- stage: answers, 7 runs x 1,400 test questions, KG2RAG mode, PYTHONHASHSEED 0 ---"
for run in mxbai_dense mxbai_bm25 medcpt_dense medcpt_bm25 minilm_dense minilm_bm25 minilm_bm25s; do
  RLOG=$LOGS/test_final.${run}_h0.bs8.log
  echo "[$(ts)] [PYTHONHASHSEED=0] run $run RERANK_BS=8 log $RLOG"
  PYTHONHASHSEED=0 $PY -u tools/test_final.py --stage answers --run $run 2>&1 | tee -a $RLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "[$(ts)] [PYTHONHASHSEED=0] $run failed (rc $RC; see $RLOG); stopping"; exit 1; }
done
echo "[$(ts)] --- stage: timing study (real pipeline, 5 warm-up + 100 test questions, one at a time) ---"
PYTHONHASHSEED=0 $PY -u tools/test_final.py --stage timing 2>&1 | tee -a $LOGS/test_final.timing.log | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] timing stage failed; stopping"; exit 1; }

echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm
( cd $M/output/bioasq/test && md5sum -c --quiet $SNAP ) && echo "[$(ts)] output/bioasq/test/ unchanged" || echo "[$(ts)] WARNING output/bioasq/test/ changed"
echo "[$(ts)] --- stage: score (CPU, PYTHONHASHSEED=0) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/test_final.py --stage score
echo "[$(ts)] === test_final driver done (score rc $?) ==="
