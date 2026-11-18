#!/usr/bin/env bash
# Ablation Studies: {KG2RAG, plain RAG} x {dense, bm25, rrf}.

# bash scripts/run_ablation.sh test kg              
# bash scripts/run_ablation.sh test plain          
#
# Env overrides (defaults reproduce the original runs):
#   KG_DIR  KG folder, relative to code/   (default ../data/bioasq/kgs/extract_subkgs)
#   TAG     suffix for output names       (default empty)
#   RERANK_BS  reranker batch size        (default 128)
#   EXPANSION  KG expansion title|entity|entity+siblings (default title)
#   DISTRACTORS  distractor file; a bare file name is looked up in ../data/bioasq/
#                (default ../data/bioasq/distractors_15.json)
# e.g. KG_DIR=../data/bioasq/kgs/extract_subkgs_sent TAG=_sent \
#        bash scripts/run_ablation.sh dev kg dense   -> dev_kg_dense_sent.json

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

KG=${KG_DIR:-../data/bioasq/kgs/extract_subkgs}
TAG=${TAG:-}
RERANK_BS=${RERANK_BS:-128}
EXPANSION=${EXPANSION:-title}
DISTRACTORS=${DISTRACTORS:-../data/bioasq/distractors_15.json}
[[ "${DISTRACTORS}" == */* ]] || DISTRACTORS=../data/bioasq/${DISTRACTORS}

cd "$(dirname "$0")/../code"

# Loop over each retrievers (BM25, dense, rrf)
for r in ${RETRIEVERS[@]}; do
  out=../output/bioasq/thesis2/${SPLIT}_${MODE}_${r}${TAG}.json

  echo "=== ${SPLIT} / ${MODE} / ${r} (kg=${KG}, expansion=${EXPANSION}, rerank_bs=${RERANK_BS}, distractors=${DISTRACTORS}) -> ${out}"
  if [[ -e "${out}" ]]; then
    echo "refusing to overwrite existing ${out}; set a different TAG" >&2
    exit 1
  fi
             
  python kg_rag_distractor.py --retriever "${r}" ${EXTRA} \
    --data_path "${DATA}" --kg_dir "${KG}" --distractor_file "${DISTRACTORS}" \
    --result_path "${out}" --rerank_batch_size "${RERANK_BS}" \
    --expansion "${EXPANSION}"
  python evaluate.py "${out}" "${DATA}" --top_k 10 | tee "${out%.json}.eval.txt"
done