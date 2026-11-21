ts() { date '+%F %T'; }
PY=~/data/envs/vllm_test/bin/python
ARGS="--out_dir /media/gsk/disk4t/amber/projects/KG2RAG/output/bioasq/lexical/answers --lex_dir /media/gsk/disk4t/amber/projects/KG2RAG/output/bioasq/lexical --open_dir /media/gsk/disk4t/amber/projects/KG2RAG/output/bioasq/open --saved_dir /media/gsk/disk4t/amber/projects/KG2RAG/output/bioasq/thesis2 --reranker /media/gsk/disk4t/amber/projects/KG2RAG/model/bge-reranker-large"
cd /media/gsk/disk4t/amber/projects/KG2RAG_wt_lexical/code
echo "[$(ts)] === open answer-level dev run start (commit $(git rev-parse --short HEAD)) ==="
echo "[$(ts)] --- stage: seeds (GPU, no vLLM) ---"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u tools/open_answer_dev.py --stage seeds $ARGS || { echo "[$(ts)] seeds stage failed; not starting vLLM"; exit 1; }
if curl -sf localhost:8000/v1/models >/dev/null || ps -eo args | grep -qE "^[^ ]*python[^ ]* [^ ]*/vllm serve"; then echo "[$(ts)] a vLLM server is already running; refusing"; exit 1; fi
echo "[$(ts)] --- stage: start vLLM (0.72) ---"
nohup ~/data/envs/vllm_test/bin/vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager > ~/vllm.log 2>&1 &
VP=$!
echo "[$(ts)] vLLM parent (vllm serve) PID $VP, log ~/vllm.log"
for i in $(seq 1 300); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $VP 2>/dev/null || { echo "[$(ts)] vLLM exited during startup"; exit 1; }; sleep 2; done
curl -sf localhost:8000/v1/models >/dev/null || { echo "[$(ts)] vLLM not ready; stopping parent $VP"; kill $VP; exit 1; }
echo "[$(ts)] vLLM READY"
echo "[$(ts)] --- stage: answers (7 runs) ---"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u tools/open_answer_dev.py --stage answers $ARGS
RC=$?
echo "[$(ts)] answers stage exit $RC"
echo "[$(ts)] --- stage: stop vLLM (SIGTERM to parent vllm serve PID $VP only) ---"
kill $VP
for i in $(seq 1 120); do kill -0 $VP 2>/dev/null || break; sleep 1; done
kill -0 $VP 2>/dev/null && echo "[$(ts)] WARNING vLLM parent $VP still alive 120 s after SIGTERM" || echo "[$(ts)] vLLM parent $VP exited"
sleep 5
echo "[$(ts)] GPU after stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
[ $RC -eq 0 ] || { echo "[$(ts)] === answers failed (rc $RC); not scoring ==="; exit $RC; }
echo "[$(ts)] --- stage: score (CPU) ---"
CUDA_VISIBLE_DEVICES="" $PY -u tools/open_answer_dev.py --stage score $ARGS
echo "[$(ts)] === open answer-level dev run done (score rc $?) ==="
