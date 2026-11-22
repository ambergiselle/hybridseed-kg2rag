#!/usr/bin/env bash
# Weak-embedder Phase 2 (EXPLORATORY): seeds (GPU, no vLLM) -> vLLM 0.72 -> KG-64 extraction of missing open-pool passages
# into data/bioasq/kgs/extract_subkgs_open (new files only; gold of PMIDs already filed there -> new extract_subkgs_open2; rag-mini via the ce5ca3b extractor, gold via the wrapper; each
# twice so failed requests retry) -> coverage (before answers) -> 14 answer runs at PYTHONHASHSEED 0 (open: 4 embedders x 2
# arms; Setting B: MiniLM, bge-small, MedCPT x 2 arms; mxbai Setting B reused from ctxfix) -> stop vLLM by its parent
# `vllm serve` PID -> score (CPU). Dev only. Run:
#   nohup bash scripts/embedders_answers_driver.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/embedders_answers_dev.log 2>&1 &
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_embedders
RD=$M/output/bioasq/embedders/answers
OKG=$M/data/bioasq/kgs/extract_subkgs_open
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/code
echo "[$(ts)] === embedders_answers driver start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$) ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
git diff --quiet e063e00 HEAD -- kg_rag_distractor.py retrievers.py pools.py util evaluate.py || { echo "[$(ts)] pipeline differs from e063e00 (context-window fix); refusing"; exit 1; }
git diff --quiet ce5ca3b -- preprocess/extract_kg_bioasq_kg64.py || { echo "[$(ts)] KG-64 extractor differs from ce5ca3b; refusing"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
echo "[$(ts)] GPU before start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
NBEFORE=$(ls $OKG | wc -l); echo "[$(ts)] extract_subkgs_open files before: $NBEFORE"
SNAP=$M/output/bioasq/embedders/extract_subkgs_open_before.md5
if [ -e $SNAP ]; then  # snapshot from an earlier attempt: must still describe the folder exactly
  [ "$(wc -l < $SNAP)" -eq "$NBEFORE" ] && ( cd $OKG && md5sum -c --quiet $SNAP ) || { echo "[$(ts)] $SNAP does not match the folder; refusing"; exit 1; }
  echo "[$(ts)] md5 snapshot $SNAP (earlier attempt) still matches all $NBEFORE files"
else
  ( cd $OKG && ls | sort | xargs md5sum ) > $SNAP; echo "[$(ts)] md5 snapshot of the existing extract_subkgs_open files -> $SNAP"
fi
[ -e $M/data/bioasq/kgs/extract_subkgs_open2 ] && { echo "[$(ts)] extract_subkgs_open2 already exists; refusing"; exit 1; }

echo "[$(ts)] --- stage: seeds (GPU encoders; no vLLM) ---"
$PY -u tools/embedders_answers.py --stage seeds || { echo "[$(ts)] seeds stage failed; not starting vLLM"; exit 1; }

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
VLOG=$LOGS/vllm_embedders_answers_dev.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_embedders_answers_dev.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY"

echo "[$(ts)] --- stage: KG-64 extraction, rag-mini (extractor ce5ca3b, carrier dev index 0) -> $OKG (new files only) ---"
for attempt in 1 2; do
  $PY -u preprocess/extract_kg_bioasq_kg64.py --split dev --start 0 --end 1 \
      --distractors $RD/extract_ragmini_distractors.json --out_dir $OKG 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] rag-mini extraction failed (attempt $attempt)"; exit 1; }
done
echo "[$(ts)] --- stage: KG-64 extraction, gold (extract_triplets wrapper, corpus text) -> $OKG (new files only) ---"
for attempt in 1 2; do
  $PY -u tools/embedders_answers.py --stage extract_gold || { echo "[$(ts)] gold extraction failed (attempt $attempt)"; exit 1; }
done
echo "[$(ts)] extract_subkgs_open files: $NBEFORE before, $(ls $OKG | wc -l) after; extract_subkgs_open2 (new): $(ls $M/data/bioasq/kgs/extract_subkgs_open2 2>/dev/null | wc -l) files"
( cd $OKG && md5sum -c --quiet $SNAP ) && echo "[$(ts)] all pre-existing extract_subkgs_open files unchanged" || { echo "[$(ts)] a pre-existing KG file changed; stopping"; exit 1; }

echo "[$(ts)] --- stage: coverage (before answers) ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/embedders_answers.py --stage coverage || { echo "[$(ts)] coverage stage failed; stopping"; exit 1; }

echo "[$(ts)] --- stage: answers, KG2RAG mode, PYTHONHASHSEED 0 (open first, then Setting B) ---"
for run in open_minilm_alone open_minilm_q1s open_bgesmall_alone open_bgesmall_q1s open_medcpt_alone open_medcpt_q1s open_mxbai_alone open_mxbai_q1s \
           B_minilm_alone B_minilm_q1s B_bgesmall_alone B_bgesmall_q1s B_medcpt_alone B_medcpt_q1s; do
  RLOG=$LOGS/embedders_answers_dev.${run}_h0.bs8.log
  echo "[$(ts)] [PYTHONHASHSEED=0] run $run RERANK_BS=8 log $RLOG"
  PYTHONHASHSEED=0 $PY -u tools/embedders_answers.py --stage answers --run $run 2>&1 | tee -a $RLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "[$(ts)] [PYTHONHASHSEED=0] $run failed (rc $RC; see $RLOG); stopping"; exit 1; }
done

echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm

echo "[$(ts)] --- stage: score (CPU, PYTHONHASHSEED=0) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/embedders_answers.py --stage score
echo "[$(ts)] === embedders_answers driver done (score rc $?) ==="
