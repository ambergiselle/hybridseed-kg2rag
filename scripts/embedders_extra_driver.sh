#!/usr/bin/env bash
# EXTRA arms (EXPLORATORY): MiniLM / bge-small + BM25 RRF and + S1 SPLADE RRF, Setting B and open retrieval, KG2RAG mode,
# PYTHONHASHSEED 0, context-window fix, frozen reader, vLLM 0.72; plus the cost table. Waits for the Phase 2 driver
# (embedders_answers_driver.sh, PID given as $1) to exit, then: cost (GPU free, no vLLM) -> seeds -> vLLM -> KG-64 extraction
# (new files only) -> coverage -> 8 answer runs -> stop vLLM by its parent `vllm serve` PID -> score (combined tables). Run:
#   nohup bash scripts/embedders_extra_driver.sh <phase2 driver PID> >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/embedders_extra_dev.log 2>&1 &
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_embedders_extra
RD=$M/output/bioasq/embedders/answers
KGD=$M/data/bioasq/kgs
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
P2=${1:?phase 2 driver PID}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/code
echo "[$(ts)] === embedders_extra driver start (worktree $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$); waiting for Phase 2 driver PID $P2 ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
git diff --quiet e063e00 HEAD -- kg_rag_distractor.py retrievers.py pools.py util evaluate.py || { echo "[$(ts)] pipeline differs from e063e00; refusing"; exit 1; }
git diff --quiet ce5ca3b -- preprocess/extract_kg_bioasq_kg64.py || { echo "[$(ts)] KG-64 extractor differs from ce5ca3b; refusing"; exit 1; }
while kill -0 $P2 2>/dev/null; do sleep 30; done
echo "[$(ts)] Phase 2 driver $P2 has exited"
tail -3 $LOGS/embedders_answers_dev.log | grep -q 'embedders_answers driver done (score rc 0)' || { echo "[$(ts)] Phase 2 driver did not finish with score rc 0; refusing"; exit 1; }
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is still running; refusing"; exit 1; fi
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "[$(ts)] GPU not empty; refusing"; exit 1; }
echo "[$(ts)] GPU before start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: 0"
SNAP=$M/output/bioasq/embedders/extract_subkgs_open_before_extra.md5
[ -e $SNAP ] && { echo "[$(ts)] $SNAP exists; refusing"; exit 1; }
( cd $KGD && find extract_subkgs_open extract_subkgs_open2 -type f | sort | xargs md5sum ) > $SNAP
echo "[$(ts)] md5 snapshot of $(wc -l < $SNAP) existing files in extract_subkgs_open / open2 -> $SNAP"
[ -e $KGD/extract_subkgs_open3 ] && { echo "[$(ts)] extract_subkgs_open3 already exists; refusing"; exit 1; }

echo "[$(ts)] --- stage: cost (GPU free, no vLLM; GPU + CPU timings) ---"
$PY -u tools/embedders_extra.py --stage cost || { echo "[$(ts)] cost stage failed"; exit 1; }
echo "[$(ts)] --- stage: seeds (GPU encoders; no vLLM) ---"
$PY -u tools/embedders_extra.py --stage seeds || { echo "[$(ts)] seeds stage failed; not starting vLLM"; exit 1; }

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
VLOG=$LOGS/vllm_embedders_extra_dev.log
[ -e $VLOG ] && VLOG=$LOGS/vllm_embedders_extra_dev.$(date +%Y%m%d_%H%M%S).log
nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log $VLOG"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
echo "[$(ts)] vLLM READY"

echo "[$(ts)] --- stage: KG-64 extraction, rag-mini (extractor ce5ca3b, carrier dev index 0) -> extract_subkgs_open (new files only) ---"
for attempt in 1 2; do
  $PY -u preprocess/extract_kg_bioasq_kg64.py --split dev --start 0 --end 1 \
      --distractors $RD/extract_ragmini_distractors_extra.json --out_dir $KGD/extract_subkgs_open 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] rag-mini extraction failed (attempt $attempt)"; exit 1; }
done
echo "[$(ts)] --- stage: KG-64 extraction, gold (extract_triplets wrapper, corpus text; new files only) ---"
for attempt in 1 2; do
  $PY -u tools/embedders_extra.py --stage extract_gold || { echo "[$(ts)] gold extraction failed (attempt $attempt)"; exit 1; }
done
( cd $KGD && md5sum -c --quiet $SNAP ) && echo "[$(ts)] all $(wc -l < $SNAP) pre-existing open / open2 files unchanged" || { echo "[$(ts)] a pre-existing KG file changed; stopping"; exit 1; }
echo "[$(ts)] files now: open $(ls $KGD/extract_subkgs_open | wc -l), open2 $(ls $KGD/extract_subkgs_open2 | wc -l), open3 $(ls $KGD/extract_subkgs_open3 2>/dev/null | wc -l)"

echo "[$(ts)] --- stage: coverage, extra arms (before their answers) ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/embedders_extra.py --stage coverage || { echo "[$(ts)] coverage stage failed; stopping"; exit 1; }

echo "[$(ts)] --- stage: answers, extra arms, KG2RAG mode, PYTHONHASHSEED 0 ---"
for run in open_minilm_bm25 open_minilm_s1 open_bgesmall_bm25 open_bgesmall_s1 B_minilm_bm25 B_minilm_s1 B_bgesmall_bm25 B_bgesmall_s1; do
  RLOG=$LOGS/embedders_extra_dev.${run}_h0.bs8.log
  echo "[$(ts)] [PYTHONHASHSEED=0] run $run RERANK_BS=8 log $RLOG"
  PYTHONHASHSEED=0 $PY -u tools/embedders_extra.py --stage answers --run $run 2>&1 | tee -a $RLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "[$(ts)] [PYTHONHASHSEED=0] $run failed (rc $RC; see $RLOG); stopping"; exit 1; }
done

echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm

echo "[$(ts)] --- stage: score, combined tables (CPU, PYTHONHASHSEED=0) ---"
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 $PY -u tools/embedders_extra.py --stage score
echo "[$(ts)] === embedders_extra driver done (score rc $?) ==="
