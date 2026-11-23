#!/usr/bin/env bash
# Open-retrieval TEST rerun, 7 configurations, one shared pool (supervisor's request): checks + md5 snapshots -> seeds (GPU,
# no vLLM) -> vLLM 0.72: KG-64 extraction of uncovered pool passages as NEW files in extract_subkgs_open_test (gold:
# extract_triplets wrapper; rag-mini: extractor ce5ca3b) -> stop vLLM -> md5 re-check -> coverage + exact split check with the
# overflow fallback (GPU, no vLLM) -> vLLM 0.72: 7 answer runs, then the timing study (one configuration's models at a time)
# -> stop vLLM -> md5 re-check -> CPU query latency -> score (CPU) -> md5 re-check. PYTHONHASHSEED=0 in every stage; vLLM
# stopped only via its parent PID. Run detached:
#   setsid nohup bash scripts/test_open7_driver.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/test_open7.log 2>&1 < /dev/null &
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_testopen7
RD=$M/output/bioasq/test_open7
KGD=$M/data/bioasq/kgs
NEWKG=$KGD/extract_subkgs_open_test
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0  # every stage
cd $W/code
echo "[$(ts)] === test_open7 driver start ($(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$, session $(ps -o sid= -p $$)) [PYTHONHASHSEED=$PYTHONHASHSEED] ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
git diff --quiet 26848f3 HEAD -- kg_rag_distractor.py retrievers.py pools.py util evaluate.py || { echo "[$(ts)] pipeline differs from test/final 26848f3; refusing"; exit 1; }
git diff --quiet ce5ca3b HEAD -- preprocess/extract_kg_bioasq_kg64.py || { echo "[$(ts)] KG-64 extractor differs from ce5ca3b; refusing"; exit 1; }
echo "[$(ts)] pipeline = test/final 26848f3 (context-window fix + overflow fallback); extractor = ce5ca3b"
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
if curl -sf localhost:8000/v1/models >/dev/null || [ -n "$(vllm_parents)" ]; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "[$(ts)] GPU not empty; refusing"; exit 1; }

# md5 snapshots (re-checked at the end; on a retry the earlier snapshot must still match)
snap() {  # $1 dir, $2 snapshot file
  if [ -e $2 ]; then
    [ "$(wc -l < $2)" -eq "$(find $1 -type f | wc -l)" ] && ( cd $1 && md5sum -c --quiet $2 ) || { echo "[$(ts)] $2 does not match $1; refusing"; exit 1; }
    echo "[$(ts)] snapshot $2 (earlier attempt) still matches"
  else
    ( cd $1 && find . -type f | sort | xargs -r md5sum ) > $2; echo "[$(ts)] md5 snapshot of $(wc -l < $2) files in $1"
  fi
}
check() { ( cd $1 && md5sum -c --quiet $2 ) && [ "$(wc -l < $2)" -eq "$(find $1 -type f | wc -l)" ]; }
snap $M/output/bioasq/test $RD/snap_output_test.md5
snap $M/output/bioasq/test_final $RD/snap_output_test_final.md5
snap $M/output/bioasq/test_open $RD/snap_output_test_open.md5
snap $NEWKG $RD/snap_kg_extract_subkgs_open_test_before.md5  # existing files only; new files may be added
for d in extract_subkgs_hard extract_subkgs extract_subkgs_open extract_subkgs_open2; do snap $KGD/$d $RD/snap_kg_$d.md5; done
check_all() {
  ok=1
  check $M/output/bioasq/test $RD/snap_output_test.md5 || { echo "[$(ts)] WARNING output/bioasq/test/ changed"; ok=0; }
  check $M/output/bioasq/test_final $RD/snap_output_test_final.md5 || { echo "[$(ts)] WARNING output/bioasq/test_final/ changed"; ok=0; }
  check $M/output/bioasq/test_open $RD/snap_output_test_open.md5 || { echo "[$(ts)] WARNING output/bioasq/test_open/ changed"; ok=0; }
  for d in extract_subkgs_hard extract_subkgs extract_subkgs_open extract_subkgs_open2; do check $KGD/$d $RD/snap_kg_$d.md5 || { echo "[$(ts)] WARNING $d changed"; ok=0; }; done
  ( cd $NEWKG && md5sum -c --quiet $RD/snap_kg_extract_subkgs_open_test_before.md5 ) || { echo "[$(ts)] WARNING a pre-existing file in extract_subkgs_open_test changed or vanished"; ok=0; }
  [ $ok -eq 1 ] && echo "[$(ts)] md5 re-check: output/bioasq/test/, test_final/, test_open/, the 4 existing KG folders and the $(wc -l < $RD/snap_kg_extract_subkgs_open_test_before.md5) pre-existing files of extract_subkgs_open_test unchanged; extract_subkgs_open_test now $(find $NEWKG -type f | wc -l) files"
  return $((1 - ok))
}

echo "[$(ts)] --- stage: seeds (GPU encoders; no vLLM) ---"
$PY -u tools/test_open7.py --stage seeds 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] seeds stage failed; not starting vLLM"; exit 1; }

VP=""
start_vllm() {  # $1 log tag
  VLOG=$LOGS/vllm_test_open7_$1.log
  [ -e $VLOG ] && VLOG=$LOGS/vllm_test_open7_$1.$(date +%Y%m%d_%H%M%S).log
  nohup $VLLM serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > $VLOG 2>&1 &
  VP=$!
  echo "[$(ts)] vLLM (0.72) parent (vllm serve) PID $VP, log $VLOG"
  for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
  curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready after 600 s"; exit 1; }
  echo "[$(ts)] vLLM READY"
}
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

echo "[$(ts)] --- stage: KG-64 extraction (vLLM) as NEW files in $NEWKG ---"
start_vllm extract
for attempt in 1 2; do
  $PY -u tools/test_open7.py --stage extract_gold 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] gold extraction failed (attempt $attempt)"; exit 1; }
done
for attempt in 1 2; do
  echo "[$(ts)] rag-mini extraction (extractor ce5ca3b, carrier dev index 0), attempt $attempt"
  $PY -u preprocess/extract_kg_bioasq_kg64.py --split dev --start 0 --end 1 \
      --distractors $RD/extract_ragmini_distractors.json --out_dir $NEWKG 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] rag-mini extraction failed (attempt $attempt)"; exit 1; }
done
stop_vllm
check_all || { echo "[$(ts)] an existing file changed; stopping"; exit 1; }

echo "[$(ts)] --- stage: coverage + exact split check with the overflow fallback (GPU reranker; no vLLM) ---"
$PY -u tools/test_open7.py --stage coverage 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] coverage / split check stopped the run; not starting the answer runs"; exit 1; }

echo "[$(ts)] --- stage: answers, 7 runs x 1,400 test questions, open retrieval, shared pool, KG2RAG mode ---"
start_vllm answers
for run in mxbai_dense mxbai_bm25 medcpt_dense medcpt_bm25 minilm_dense minilm_bm25 minilm_bm25s; do
  RLOG=$LOGS/test_open7.${run}_h0.bs8.log
  echo "[$(ts)] [PYTHONHASHSEED=$PYTHONHASHSEED] run $run RERANK_BS=8 log $RLOG"
  $PY -u tools/test_open7.py --stage answers --run $run 2>&1 | tee -a $RLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
  RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "[$(ts)] [PYTHONHASHSEED=$PYTHONHASHSEED] $run failed (rc $RC; see $RLOG); stopping"; exit 1; }
done
echo "[$(ts)] --- stage: timing study (live corpus retrieval + KG chain + reader; 5 warm-up + 100 questions; one configuration's models at a time) ---"
TLOG=$LOGS/test_open7.timing.log
echo "[$(ts)] [PYTHONHASHSEED=$PYTHONHASHSEED] timing RERANK_BS=8 log $TLOG"
$PY -u tools/test_open7.py --stage timing 2>&1 | tee -a $TLOG | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
RC=${PIPESTATUS[0]}
echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm
[ $RC -eq 0 ] || { echo "[$(ts)] timing stage failed (rc $RC; see $TLOG); answers are complete, stopping before latency/score"; exit 1; }
check_all
echo "[$(ts)] --- stage: CPU query latency, 7 configurations ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/test_open7.py --stage latency 2>&1 | grep --line-buffered -vE 'it/s\]|s/it\]|^\s*$'
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] latency stage failed"; exit 1; }
echo "[$(ts)] --- stage: score (CPU) ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/test_open7.py --stage score
SRC=$?
check_all
echo "[$(ts)] === test_open7 driver done (score rc $SRC) ==="
