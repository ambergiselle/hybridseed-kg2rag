# Hybrid Seed Retrieval for KG2RAG in Biomedical QA

Final-year thesis code, built on [KG²RAG](https://github.com/nju-websoft/KG2RAG) (Zhu et al., NAACL 2025).

KG²RAG answers a question in three steps: it retrieves a few *seed chunks* with a dense embedder, uses a knowledge
graph (KG) to pull in related chunks, and filters and orders that context before the LLM writes the answer. This
project adapts KG²RAG to biomedical factoid QA (BioASQ) and studies the **seed retrieval** step: three dense
embedders (mxbai, MedCPT, MiniLM), BM25, and a static **dense + BM25 hybrid fused with Reciprocal Rank Fusion (RRF)**.
The KG steps, reranker and reader are the same for every configuration.

Results are reported in two settings:

* **Open retrieval** (main): seeds are retrieved from a shared corpus of 46,242 passages (rag-mini-bioasq plus every
  BioASQ gold snippet).
* **Setting B** (hard distractors): each question's pool is its gold snippets plus 15 hard distractors mined from
  rag-mini-bioasq with BM25 and mxbai, after leakage filters.

## Method

![KG2RAG framework](framework.jpg)
*KG²RAG framework (figure from the original paper). This work changes the semantic (seed) retrieval stage.*

Per question:

1. **Candidate pool.** Open retrieval: the union of the 7 configurations' top-20 passages from the corpus (one shared
   pool per question). Setting B: gold snippets + 15 hard distractors (`data/bioasq/distractors_hard15.json`).
2. **Seed retrieval** (top 10). Dense: `mixedbread-ai/mxbai-embed-large-v1`, MedCPT
   (`ncbi/MedCPT-Query-Encoder` / `ncbi/MedCPT-Article-Encoder`) or `sentence-transformers/all-MiniLM-L6-v2`.
   Lexical: BM25 (`rank_bm25` BM25Okapi, or `bm25s` Robertson; k1 1.5, b 0.75). Hybrid: RRF (k = 60) of the dense
   and BM25 rankings. Ties are broken by an MD5 hash of (question id, chunk id), so rankings never depend on pool
   order.
3. **KG expansion** (*entity+siblings*): sibling chunks of the same PubMed article, plus chunks that share a normalised
   triplet entity with a seed. Triplets come from **KG-64** extraction (Llama-3.1-8B-Instruct, one call per passage,
   at most 64 output tokens).
4. **Graph filter** with `BAAI/bge-reranker-large` (as in KG²RAG).
5. **Reader**: Llama-3.1-8B-Instruct served by vLLM (temperature 0, 256 output tokens) answers with up to 5 ranked
   entities and a justification. The prompt budget equals vLLM's context (8,128 = 8,192 − 64 tokens, counted with the
   Llama tokenizer), so the context is never split. If a final context still does not fit, the overflow fallback
   drops the lowest-reranked chunk(s) and logs it. `PYTHONHASHSEED=0` is set for every run, so the KG steps
   (Python set and dict order) are deterministic.

**Metrics** (`code/evaluate.py`, `code/tools/score_final.py`):
* Strict SAcc and LAcc: the top-1 entity, or any of the top 5, contains a gold answer synonym.
* ROUGE-2 F1: the justification against the BioASQ ideal answer, over the questions where every run has a
  justification.
* Seed Hit@5, Hit@10 and MRR@10 over answer-bearing passages. Open retrieval: corpus passages that contain a gold
  snippet and an exact answer. Setting B: documents with an answer-bearing snippet.
* McNemar (strict SAcc) and TOST equivalence tests are in the test drivers' internal statistics.

## Repository structure

```
code/
  kg_rag_distractor.py   pipeline: pool -> seed retrieval -> KG expansion -> graph filter -> reader
  retrievers.py          seed retrievers: dense, bm25 (rank_bm25 / bm25s), rrf
  pools.py               candidate pools and node keys
  open_corpus.py         open corpus, passage labels, corpus-level ranking, KG-64 lookup
  embedders.py           mxbai / MiniLM / MedCPT encoders
  evaluate.py            SAcc, LAcc, ROUGE-2, Hit@k, MRR
  util/                  KG expansion, graph filter, response synthesis (from KG²RAG)
  preprocess/            dev/test split, hard-distractor mining, KG-64 extraction, KG coverage check
  tools/
    test_open7.py        final open-retrieval test (7 configurations) + cost / latency / statistics
    test_open.py         first open-retrieval test (3 configurations); test labels used by test_open7
    test_final.py        final Setting B test (7 configurations) + cost / latency / statistics
    test_open7_stats2.py extra McNemar / TOST for test_open7
    dev_final.py         dev-set counterpart of both tests (same seed rules and answer arguments)
    score_final.py       tables from saved runs (strict SAcc, LAcc, ROUGE-2, Hit@5/10, MRR@10)
    build_open_corpus.py open corpus, labels, embeddings and BM25 index
    hard_distractor_check.py  Setting B checks on dev
  tests/                 unit tests for the KG expansion
scripts/                 detached drivers of the test runs (start/stop vLLM, md5 checks, logs)
data/bioasq/             dev/test question-ID lists, hard distractors (question files and KGs are not tracked)
```

## Setup

Tested with Python 3.10, CUDA 12.1, one RTX 4090 (24 GB), in a single environment:

```bash
conda create -n kg2rag python=3.10 && conda activate kg2rag
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.6 -r requirements.txt
huggingface-cli download BAAI/bge-reranker-large --local-dir model/bge-reranker-large
```

Reader and KG extractor (Llama-3.1-8B-Instruct needs Hugging Face access approval). The drivers start and stop vLLM
themselves with this command:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 \
    --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager
```

## Data

* **BioASQ 13b.** The questions are the 1,600 factoid questions of the BioASQ Task 13b training data. They are not
  redistributed here. Register at http://participants-area.bioasq.org, download the Task 13b training set
  (`training13b.json`), and build the question files from it and the committed ID lists
  (`data/bioasq/dev_ids.txt`, `data/bioasq/test_ids.txt`):

  ```bash
  cd code/preprocess
  python make_splits.py --bioasq /path/to/training13b.json   # writes data/bioasq/factoid.json, dev_200.json, test_1400.json
  ```

  md5 of the files used in the thesis: `factoid.json` baf92349719103ac45ad9a12e08243d6, `dev_200.json`
  ec900b55fc49138a991ddddf78d97beb, `test_1400.json` 28464b74fedb3e5674db31c3e61b7875.
* **rag-mini-bioasq.** Nothing to place by hand. Every script loads
  [`rag-datasets/rag-mini-bioasq`](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq) (`text-corpus`)
  through `datasets.load_dataset` into the Hugging Face cache (`~/.cache/huggingface/datasets`, or `HF_HOME`). To
  run offline, download it once and set `HF_DATASETS_OFFLINE=1`. `data/ragmini/` is not used.
* **Setting B distractors.** `data/bioasq/distractors_hard15.json` (and `_sources.json`) are included. To mine them
  again (needs vLLM for the answerability filter):
  `cd code/preprocess && python make_hard_distractors.py --out <new file>`.
* **KGs** (`data/bioasq/kgs/`, not tracked). Setting B needs `extract_subkgs_hard/`: with vLLM running,
  `cd code/preprocess && python extract_kg_bioasq_kg64.py --split dev` (and `--split test`), then
  `python check_kg_coverage.py --split test`. For open retrieval, `scripts/test_open7_driver.sh` extracts every pool
  passage that has no record yet into `extract_subkgs_open_test/`.
* **Open corpus** (`output/bioasq/open/`, `output/bioasq/embedders/cache/`):
  `cd code && python tools/build_open_corpus.py`.

Run everything from `code/`. Outputs go to `output/` (not tracked). No script overwrites an existing output.

## Reproducing the results

The tables below are reproduced by rescoring the saved runs: the answer and seed files of the final test runs in
`output/bioasq/test_open7/` and `output/bioasq/test_final/`, which are not tracked in git. On CPU this takes a few
seconds and reproduces every cell exactly:

```bash
cd code
python tools/score_final.py --setting open --run_dir ../output/bioasq/test_open7 --split test   # open retrieval
python tools/score_final.py --setting B    --run_dir ../output/bioasq/test_final --split test   # Setting B
```

The full runs (seed retrieval, KG-64 extraction of the open pools, the 7 answer runs per setting, latency and timing
studies, statistics) were produced with the detached drivers in `scripts/`: `test_open_driver.sh` then
`test_open7_driver.sh` (open retrieval) and `test_final_driver.sh` / `test_final_timing_driver.sh` (Setting B). Each
driver starts and stops vLLM, sets `PYTHONHASHSEED=0` and logs to `output/logs/`. The drivers keep the audit checks of
those runs (for example, comparisons with earlier outputs), so they are a record of how the results were made rather
than a one-step rerun.

The dev-set counterpart of both tests is `tools/dev_final.py`: same configurations, seed rules and answer arguments
on `dev_200.json`. Its seeds stage re-derives the dev seeds and checks them against the saved dev runs.

## Results (test set, 1,400 questions, KG²RAG mode)

### Open retrieval (`output/bioasq/test_open7/`)

One shared pool per question (the union of the 7 configurations' top-20). Strict SAcc and LAcc over all 1,400
questions. ROUGE-2 F1 over the 834 questions where all 7 runs have a justification. Hit@5, Hit@10 and MRR@10 of the
seeds (passage level) over the 1,102 questions with at least one containment answer-bearing passage.

| Run | Strict SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| mxbai dense only | 0.496 | 0.588 | 0.234 | 0.838 | 0.906 | 0.695 |
| mxbai+BM25 (rank_bm25) RRF | 0.500 | 0.579 | 0.230 | 0.826 | 0.892 | 0.676 |
| MedCPT dense only | 0.494 | 0.567 | 0.228 | 0.789 | 0.871 | 0.617 |
| MedCPT+BM25 (rank_bm25) RRF | 0.489 | 0.564 | 0.227 | 0.809 | 0.894 | 0.657 |
| MiniLM dense only | 0.484 | 0.572 | 0.232 | 0.766 | 0.843 | 0.613 |
| MiniLM+BM25 (rank_bm25) RRF | 0.496 | 0.585 | 0.225 | 0.802 | 0.877 | 0.644 |
| MiniLM+BM25 (bm25s) RRF | 0.499 | 0.591 | 0.235 | 0.825 | 0.904 | 0.658 |

### Setting B, hard distractors (`output/bioasq/test_final/`)

Strict SAcc and LAcc over all 1,400 questions. ROUGE-2 F1 over the 899 questions where all 7 runs have a
justification. Hit@5, Hit@10 and MRR@10 of the seed documents over the 1,085 questions with an answer-bearing
document.

| Run | Strict SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| mxbai dense only | 0.514 | 0.601 | 0.241 | 0.909 | 0.959 | 0.790 |
| mxbai+BM25 RRF | 0.499 | 0.588 | 0.240 | 0.858 | 0.932 | 0.752 |
| MedCPT dense only | 0.525 | 0.604 | 0.245 | 0.919 | 0.967 | 0.769 |
| MedCPT+BM25 RRF | 0.509 | 0.599 | 0.240 | 0.856 | 0.935 | 0.732 |
| MiniLM dense only | 0.510 | 0.605 | 0.250 | 0.903 | 0.964 | 0.763 |
| MiniLM+BM25 (rank_bm25) RRF | 0.509 | 0.606 | 0.243 | 0.853 | 0.931 | 0.722 |
| MiniLM+BM25 (bm25s) RRF | 0.507 | 0.599 | 0.240 | 0.892 | 0.950 | 0.743 |

### Cost (open retrieval, `test_open7`)

* Params, index size and corpus encoding: 46,242-passage corpus, float32; GPU = RTX 4090; the CPU encoding time is
  extrapolated from a 200-passage sample; MedCPT counts the query and article encoders.
* Query latency: mean per query, batch size 1, on the CPU (16 threads), covering query encoding, dense search,
  BM25 and RRF; 100 test questions.
* End-to-end: mean per question over 100 test questions after 5 warm-up questions (live retrieval, KG steps,
  reranker, one vLLM call).

| Run | Params | Index size | Corpus encoding GPU / CPU | Query latency (CPU) | End-to-end / question |
|---|---|---|---|---|---|
| mxbai dense only | 335.1 M | 181 MB | 6.6 min / 312 min | 106.4 ms | 1.89 s |
| mxbai+BM25 (rank_bm25) RRF | 335.1 M | 181 MB + 44 MB BM25 | 6.6 min / 312 min | 194.0 ms | 2.11 s |
| MedCPT dense only | 219.0 M | 135 MB | 2.1 min / 98 min | 77.1 ms | 1.90 s |
| MedCPT+BM25 (rank_bm25) RRF | 219.0 M | 135 MB + 44 MB BM25 | 2.1 min / 98 min | 165.9 ms | 2.08 s |
| MiniLM dense only | 22.7 M | 68 MB | 0.3 min / 8 min | 47.2 ms | 1.88 s |
| MiniLM+BM25 (rank_bm25) RRF | 22.7 M | 68 MB + 44 MB BM25 | 0.3 min / 8 min | 135.9 ms | 2.02 s |
| MiniLM+BM25 (bm25s) RRF | 22.7 M | 68 MB + 31 MB bm25s index | 0.3 min / 8 min | 62.6 ms | 1.99 s |

### Cost (Setting B, `test_final`)

Same definitions as above. Setting B end-to-end time embeds the question's pool on the GPU.

| Run | Params | Index size | Corpus encoding GPU / CPU | Query latency (CPU) | End-to-end / question |
|---|---|---|---|---|---|
| mxbai dense only | 335.1 M | 181 MB | 6.6 min / 312 min | 120.4 ms | 1.95 s |
| MiniLM dense only | 22.7 M | 68 MB | 0.3 min / 8 min | 16.6 ms | 1.70 s |
| MiniLM+BM25 (rank_bm25) RRF | 22.7 M | 68 MB + 44 MB BM25 | 0.3 min / 8 min | 118.0 ms | 1.77 s |
| MiniLM+BM25 (bm25s) RRF | 22.7 M | 68 MB + 31 MB bm25s index | 0.3 min / 8 min | 27.1 ms | 1.79 s |

## Experiment history

This repository contains only the final method. The full experiment history is kept in the author's repository.
That includes Setting A (random distractors), DAT-select, KG-guided seeding, fuse-then-rerank,
SPLADE / query expansion, fusion sweeps, BM25 variants, k-sensitivity, cross-encoder reranking, the Qwen reader and
other expansion modes.

## Acknowledgements

The modules in `code/util/` and the overall pipeline come from the official KG²RAG implementation. Please cite:

```bibtex
@inproceedings{KG2RAG,
  title     = {Knowledge Graph-Guided Retrieval Augmented Generation},
  author    = {Zhu, Xiangrong and Xie, Yuexiang and Liu, Yi and Li, Yaliang and Hu, Wei},
  booktitle = {NAACL},
  year      = {2025}
}
```

Licensed under the same terms as the original repository (see [LICENSE](LICENSE)).
