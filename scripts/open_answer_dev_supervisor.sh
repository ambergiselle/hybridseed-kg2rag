# Supervisor for the open-retrieval answer-level dev run. One nohup process; survives session/VS Code loss.
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
D=$M/output/bioasq/lexical/answers
REPORT=$D/open_answer_dev.md
LEXLOG=$M/output/logs/lexical_dev.log
PY=~/data/envs/vllm_test/bin/python
ARGS="--out_dir $D --lex_dir $M/output/bioasq/lexical --open_dir $M/output/bioasq/open --saved_dir $M/output/bioasq/thesis2 --reranker $M/model/bge-reranker-large"
DRV=431397
cd /media/gsk/disk4t/amber/projects/KG2RAG_wt_lexical/code
NOTES=()
note() { echo "[$(ts)] $*"; NOTES+=("$(ts) — $*"); }
all_present() { for a in check dense rrf_S1 S1 dat_S1 rrf_Q1s rrf_Q1b; do [ -e $D/$a.json ] || return 1; done; return 0; }
ok() { grep -q "^## Answer-level results" $REPORT && [ -e $D/open_answer_dev_perq.json ]; }
vllm_parents() { ps -u amber -eo pid=,args= | awk '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" {print $1}'; }
stop_vllm() {
  for p in $(vllm_parents); do
    echo "[$(ts)] stopping vLLM: SIGTERM to parent vllm serve PID $p only"
    kill $p
    for i in $(seq 1 120); do kill -0 $p 2>/dev/null || break; sleep 1; done
    kill -0 $p 2>/dev/null && note "WARNING vLLM parent $p still alive 120 s after SIGTERM (not escalated)" || echo "[$(ts)] vLLM parent $p exited"
  done
  sleep 5; echo "[$(ts)] GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
}
write_notes() {
  { echo "## Run notes"; echo; echo "Code on feat/lexical: open_answer_dev.py bcd2030, open_leak_check.py f50385f. Log: output/logs/open_answer_dev.log (first attempt also in output/logs/lexical_dev.log from 01:07:46)."; echo
    for n in "${NOTES[@]}"; do echo "- $n"; done; echo; } >> $REPORT
}
echo "[$(ts)] === supervisor start (worktree HEAD $(git rev-parse --short HEAD)); attempt 1 = running driver PID $DRV (started 2026-11-22 01:07:46) ==="
while kill -0 $DRV 2>/dev/null; do sleep 30; done
echo "[$(ts)] attempt-1 driver exited; its log section follows:"
sed -n '/=== open answer-level dev run start/,$p' $LEXLOG | grep -vE 'it/s\]|s/it\]' | sed 's/^/    | /'
if ok; then
  note "attempt 1 succeeded (seeds, 7 answer runs incl. the wrapper check, scoring)."
else
  note "attempt 1 FAILED: $(sed -n '/=== open answer-level dev run start/,$p' $LEXLOG | grep -E 'Error|failed|refus|exit [1-9]|Traceback' | tail -3 | tr '\n' ' ')"
  stop_vllm
  for f in $D/*.partial; do [ -e "$f" ] && mv "$f" "$f.failed_attempt1" && note "moved $f aside to $f.failed_attempt1 (kept)"; done
  note "attempt 2 (the only retry)"
  if all_present; then
    echo "[$(ts)] all answer files present; retrying the score stage only"
    CUDA_VISIBLE_DEVICES="" $PY -u tools/open_answer_dev.py --stage score $ARGS; RC=$?
  else
    if [ -n "$(vllm_parents)" ] || curl -sf localhost:8000/v1/models >/dev/null; then note "port 8000 / vLLM still busy after stop; not retrying"; write_notes; exit 1; fi
    echo "[$(ts)] starting vLLM (0.72)"
    nohup ~/data/envs/vllm_test/bin/vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > ~/vllm.log 2>&1 &
    VP=$!; echo "[$(ts)] vLLM parent PID $VP"
    for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || break; sleep 2; done
    if curl -sf localhost:8000/v1/models >/dev/null; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u tools/open_answer_dev.py --stage answers $ARGS; RC=$?
    else note "vLLM did not become ready in attempt 2"; RC=1; fi
    stop_vllm
    [ $RC -eq 0 ] && { CUDA_VISIBLE_DEVICES="" $PY -u tools/open_answer_dev.py --stage score $ARGS; RC=$?; }
  fi
  if ok; then note "attempt 2 succeeded"; else note "attempt 2 FAILED (rc $RC); stopped cleanly, no further retries"; stop_vllm; write_notes; echo "[$(ts)] === supervisor done: FAILED ==="; exit 1; fi
fi
[ -n "$(vllm_parents)" ] && { note "a vLLM parent was still running after the run; stopping it"; stop_vllm; }
echo "[$(ts)] --- leak check (CPU, does not read the test set) ---"
$PY -u tools/open_leak_check.py --out_dir $D --open_dir $M/output/bioasq/open --append && note "leak check appended" || note "leak check FAILED"
note "finished; vLLM stopped; GPU compute apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
write_notes
echo "[$(ts)] === supervisor done: OK ==="
