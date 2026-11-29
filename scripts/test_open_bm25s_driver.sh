#!/usr/bin/env bash
# test_open_bm25s driver (7 configurations, BM25 = bm25s, one shared pool). Modes:
#   dry        : dev[0:5], all stages (seeds -> KG extraction -> install -> coverage -> 7 answer runs -> timing -> latency -> score)
#   test_seeds : test seeds + sanity check vs test_open7 only (GPU encoders, no vLLM, no generation); stops
#   test_rest  : after approval: KG extraction -> install -> coverage -> 7 x 1,400 answer runs -> timing -> latency -> score
# Waits until the GPU has no compute processes (never touches other processes). PYTHONHASHSEED=0 in every stage; vLLM 0.72,
# stopped only via its parent `vllm serve` PID. Run detached:
#   setsid nohup bash scripts/test_open_bm25s_driver.sh MODE >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/test_open_bm25s.log 2>&1 < /dev/null &
set -uo pipefail
MODE=${1:?mode: dry | test_seeds | test_rest}
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_testopenbm25s
BASE=$M/output/bioasq/test_open_bm25s
KGD=$M/data/bioasq/kgs
LOGS=$M/output/logs
PY=~/data/envs/vllm_test/bin/python
VLLM=~/data/envs/vllm_test/bin/vllm
case $MODE in
  dry) DRY=${TOB_DRY:-dryrun_dev5}; export TOB_DRY=$DRY; SPLIT=dev5; RD=$BASE/$DRY; NEWKG=$KGD/extract_subkgs_open_bm25s_${DRY#dryrun_}; TAG=$DRY ;;
  test_seeds|test_rest) SPLIT=test; RD=$BASE; NEWKG=$KGD/extract_subkgs_open_bm25s; TAG=test ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
T="$PY -u tools/test_open_bm25s.py --split $SPLIT"
FILT='it/s\]|s/it\]|^\s*$'
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0  # every stage
cd $W/code
echo "[$(ts)] === test_open_bm25s driver mode=$MODE split=$SPLIT start ($(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), driver PID $$, session $(ps -o sid= -p $$)) [PYTHONHASHSEED=$PYTHONHASHSEED] ==="
git diff --quiet HEAD -- . ../scripts || { echo "[$(ts)] uncommitted changes; refusing"; exit 1; }
git diff --quiet 26848f3 HEAD -- kg_rag_distractor.py retrievers.py pools.py util evaluate.py || { echo "[$(ts)] pipeline differs from test/final 26848f3; refusing"; exit 1; }
git diff --quiet ce5ca3b HEAD -- preprocess/extract_kg_bioasq_kg64.py || { echo "[$(ts)] KG-64 extractor differs from ce5ca3b; refusing"; exit 1; }
git diff --quiet 029fef2 HEAD -- tools/test_final.py tools/test_open7.py tools/open_kg_dev.py tools/open_step0.py tools/embedders_dev.py tools/lexical_dev.py \
  || { echo "[$(ts)] helper modules differ from test/open7 029fef2; refusing"; exit 1; }
echo "[$(ts)] pipeline = test/final 26848f3 (context-window fix + overflow fallback); extractor = ce5ca3b; helpers = test/open7 029fef2"
vllm_parents() { ps -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }

# wait for a free GPU (no compute processes, no vLLM) on two checks 60 s apart; other processes are never touched
gpu_free() { [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] && [ -z "$(vllm_parents)" ] && ! curl -sf localhost:8000/v1/models >/dev/null; }
n=0
until gpu_free && sleep 60 && gpu_free; do
  [ $((n % 10)) -eq 0 ] && echo "[$(ts)] waiting for a free GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) used, compute apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
  n=$((n + 1)); sleep 60
done
echo "[$(ts)] GPU free: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) used, no compute processes"

# md5 snapshots (re-checked after every stage; on a later mode / retry the earlier snapshot must still match)
snap() {  # $1 dir, $2 snapshot file
  if [ -e $2 ]; then
    [ "$(wc -l < $2)" -eq "$(find $1 -type f | wc -l)" ] && ( cd $1 && md5sum -c --quiet $2 ) || { echo "[$(ts)] $2 does not match $1; refusing"; exit 1; }
    echo "[$(ts)] snapshot $2 (earlier) still matches"
  else
    ( cd $1 && find . -type f | sort | xargs -r md5sum ) > $2; echo "[$(ts)] md5 snapshot of $(wc -l < $2) files in $1"
  fi
}
check() { ( cd $1 && md5sum -c --quiet $2 ) && [ "$(wc -l < $2)" -eq "$(find $1 -type f | wc -l)" ]; }
OUTS="test test_final test_open test_open7"
KGS="extract_subkgs_hard extract_subkgs extract_subkgs_open extract_subkgs_open2 extract_subkgs_open_test"
[ $SPLIT = test ] && KGS="$KGS extract_subkgs_open_bm25s_dev5"
for d in $OUTS; do snap $M/output/bioasq/$d $RD/snap_output_$d.md5; done
for d in $KGS; do snap $KGD/$d $RD/snap_kg_$d.md5; done
check_all() {
  ok=1
  for d in $OUTS; do check $M/output/bioasq/$d $RD/snap_output_$d.md5 || { echo "[$(ts)] WARNING output/bioasq/$d/ changed"; ok=0; }; done
  for d in $KGS; do check $KGD/$d $RD/snap_kg_$d.md5 || { echo "[$(ts)] WARNING $d changed"; ok=0; }; done
  [ $ok -eq 1 ] && echo "[$(ts)] md5 re-check: output/bioasq/{${OUTS// /,}} and KG folders {${KGS// /,}} unchanged$( [ -d $NEWKG ] && echo "; $(basename $NEWKG) has $(find $NEWKG -type f | wc -l) files")"
  return $((1 - ok))
}

run() {  # stage [extra args]: run a python stage, filter progress bars, stop on failure
  $T --stage "$@" 2>&1 | grep --line-buffered -vE "$FILT"
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] stage $* failed; stopping"; exit 1; }
}

VP=""
start_vllm() {  # $1 log tag
  VLOG=$LOGS/vllm_test_open_bm25s_${TAG}_$1.log
  [ -e $VLOG ] && VLOG=$LOGS/vllm_test_open_bm25s_${TAG}_$1.$(date +%Y%m%d_%H%M%S).log
  gpu_free || { echo "[$(ts)] GPU no longer free before vLLM start; stopping"; exit 1; }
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

if [ $MODE = dry ] || [ $MODE = test_seeds ]; then
  echo "[$(ts)] --- stage: seeds ($SPLIT; GPU encoders; no vLLM)$( [ $SPLIT = test ] && echo ' + sanity check vs test_open7') ---"
  run seeds
  check_all || { echo "[$(ts)] an existing file changed; stopping"; exit 1; }
  if [ $MODE = test_seeds ]; then echo "[$(ts)] === test_seeds done: sanity check passed; test_rest waits for approval ==="; exit 0; fi
fi
[ -e $RD/seeds.json ] || { echo "[$(ts)] $RD/seeds.json missing (run test_seeds first)"; exit 1; }
[ -e $RD/sanity_mismatch.json ] && { echo "[$(ts)] the sanity check failed; refusing"; exit 1; }

echo "[$(ts)] --- stage: KG-64 extraction (vLLM) of uncovered pool passages into the staging folder $RD/kg_staging ---"
NR=$($PY -c "import json,sys; print(sum(len(v) for v in json.load(open(sys.argv[1])).values()))" $RD/extract_ragmini_distractors.json)
NG=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $RD/extract_gold_todo.json)
echo "[$(ts)] todo: rag-mini $NR, gold $NG"
if [ $((NR + NG)) -gt 0 ]; then
  start_vllm extract
  if [ $NG -gt 0 ]; then for attempt in 1 2; do echo "[$(ts)] gold extraction, attempt $attempt"; run extract_gold; done; fi
  if [ $NR -gt 0 ]; then
    for attempt in 1 2; do
      echo "[$(ts)] rag-mini extraction (extractor ce5ca3b, carrier dev index 0) into $RD/kg_staging/ragmini, attempt $attempt"
      $PY -u preprocess/extract_kg_bioasq_kg64.py --split dev --start 0 --end 1 \
          --distractors $RD/extract_ragmini_distractors.json --out_dir $RD/kg_staging/ragmini 2>&1 | grep --line-buffered -vE "$FILT"
      [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[$(ts)] rag-mini extraction failed (attempt $attempt)"; exit 1; }
    done
  fi
  stop_vllm
fi
echo "[$(ts)] --- stage: install staged records as NEW files in $NEWKG (atomic, no overwrite) ---"
run install
check_all || { echo "[$(ts)] an existing file changed; stopping"; exit 1; }

echo "[$(ts)] --- stage: coverage + exact split check with the overflow fallback (GPU reranker; no vLLM) ---"
run coverage

echo "[$(ts)] --- stage: answers, 7 runs ($SPLIT), open retrieval, shared pool, KG2RAG mode ---"
start_vllm answers
for r in bm25s mxbai_dense mxbai_bm25s medcpt_dense medcpt_bm25s minilm_dense minilm_bm25s; do
  RLOG=$LOGS/test_open_bm25s.${TAG}.${r}_h0.bs8.log
  echo "[$(ts)] [PYTHONHASHSEED=$PYTHONHASHSEED] run $r RERANK_BS=8 log $RLOG"
  $T --stage answers --run $r 2>&1 | tee -a $RLOG | grep --line-buffered -vE "$FILT"
  RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "[$(ts)] $r failed (rc $RC; see $RLOG); stopping"; exit 1; }
done
echo "[$(ts)] --- stage: timing study, configurations 1, 2, 4, 6, 7 (one configuration's models at a time) ---"
TLOG=$LOGS/test_open_bm25s.${TAG}.timing.log
$T --stage timing 2>&1 | tee -a $TLOG | grep --line-buffered -vE "$FILT"
RC=${PIPESTATUS[0]}
echo "[$(ts)] --- stage: stop vLLM ---"
stop_vllm
[ $RC -eq 0 ] || { echo "[$(ts)] timing stage failed (rc $RC; see $TLOG); answers are complete, stopping before latency/score"; exit 1; }
check_all
echo "[$(ts)] --- stage: CPU query latency + bm25s index build ---"
export CUDA_VISIBLE_DEVICES=""
run latency
echo "[$(ts)] --- stage: score (CPU) ---"
$T --stage score
SRC=$?
check_all
echo "[$(ts)] === test_open_bm25s driver mode=$MODE done (score rc $SRC) ==="
