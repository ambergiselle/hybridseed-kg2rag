#!/usr/bin/env bash
# Ablation Studies: {KG2RAG, plain RAG} x {dense, bm25, rrf}.

# bash scripts/run_ablation.sh test kg              
# bash scripts/run_ablation.sh test plain          

set -euo pipefail

SPLIT=${1:?usage: run_ablation.sh dev|test kg|plain [retrievers...]}
MODE=${2:?usage: run_ablation.sh dev|test kg|plain [retrievers...]}
shift 2
RETRIEVERS=("${@:-dense bm25 rrf}")

case "$SPLIT" in
  dev) DATA=../data/bioasq/dev_200.json;;
  test) DATA=../data/bioasq/test_1400.json;;
  *) echo "SPLIT must be dev or test"; exit 1;;

esac
case "$MODE" in
  kg) EXTRA="";;
  plain) EXTRA="--no_kg";;
  *) echo "MODE must be kg or plain"; exit 1;;
  esac

KG=../data/bioasq/kgs/extract_subkgs
DISTRACTORS=../data/bioasq/distractors_15.json

cd "$(dirname "$0")/../code"

# Loop over each retrievers (BM25, dense, rrf)
for r in ${RETRIEVERS[@]}; do
  out=../output/bioasq/thesis2/${SPLIT}_${MODE}_${r}.json

  echo "=== ${SPLIT} / ${MODE} / ${r} -> ${out}"
             
  python kg_rag_distractor.py --retriever "${r}" ${EXTRA} \
    --data_path "${DATA}" --kg_dir "${KG}" --distractor_file "${DISTRACTORS}" \
    --result_path "${out}"
  python evaluate.py "${out}" "${DATA}" --top_k 10 | tee "${out%.json}.eval.txt"
done