# Hybrid Seed Retrieval for KG2RAG in Biomedical QA

Final-year thesis code, built on [KG²RAG](https://github.com/nju-websoft/KG2RAG) (Zhu et al., NAACL 2025).

KG²RAG answers a question in three steps: it retrieves a few *seed chunks*, uses a knowledge graph (KG) to pull in
related chunks, and filters and orders that context before an LLM writes the answer. This project adapts KG²RAG to
biomedical factoid QA (BioASQ 13b) with **open retrieval** over a 46,242-passage corpus, and studies the seed step.
The proposed method is a small dense encoder fused with BM25: **MiniLM + BM25 (bm25s) with Reciprocal Rank Fusion**.
It is compared with BM25 only and with three dense encoders (mxbai-embed-large, MedCPT, MiniLM), each alone and fused
with BM25. The KG steps, reranker and reader are the same for every configuration.

## Overview of the pipeline

![KG2RAG framework](framework.jpg)
*KG²RAG framework (figure from the original KG²RAG repository). This work changes the semantic (seed) retrieval stage.*

Per question (`code/retrievers.py`, `code/pipeline.py`):

1. **Seed retrieval over the open corpus** (top 10). Dense: cached corpus embeddings · query embedding
   (`mixedbread-ai/mxbai-embed-large-v1`, `ncbi/MedCPT-Query-Encoder` / `-Article-Encoder`,
   `sentence-transformers/all-MiniLM-L6-v2`). BM25: `bm25s`, Robertson, k1 1.5, b 0.75. Hybrid: RRF with k = 60 over the
   dense and BM25 ranks. Ties are broken by an MD5 hash of (question id, passage id), so a ranking never depends on
   corpus order.
2. **Shared candidate pool**: the union of the 7 configurations' top-20 (about 51 passages per question), so every
   configuration's KG steps see the same candidates.
3. **KG expansion (entity+siblings)**: unretrieved sibling chunks of the highly related seed documents (KG²RAG's own
   step), plus pool chunks that share a normalised triplet entity with a seed. Triplets come from **KG-64** extraction
   (Llama-3.1-8B-Instruct, one call per passage, at most 64 output tokens; `code/preprocess/extract_kg64.py`).
4. **Graph filter** (KG²RAG's maximum-spanning-tree filter) with `BAAI/bge-reranker-large`, then context ordering.
5. **Reader**: Llama-3.1-8B-Instruct served by vLLM (temperature 0, 256 output tokens) answers with up to 5 ranked
   entities and a justification. The prompt budget equals vLLM's context (8,128 = 8,192 − 64 tokens, counted with the
   Llama tokenizer), so a context is never split; if it still does not fit, the **overflow fallback** drops the
   lowest-reranked chunk(s) and logs it. `PYTHONHASHSEED=0` makes the KG steps (Python set and dict order)
   deterministic.

**Metrics** (`code/evaluate.py`, `code/scoring.py`): strict SAcc and LAcc (the top-1 entity, or any of the top 5,
contains a gold synonym) over all 1,400 test questions; ROUGE-2 F1 of the justification against the BioASQ ideal
answer, over the 837 questions where every configuration has a justification; seed Hit@5, Hit@10 and MRR@10 over the
1,102 questions with at least one answer-bearing corpus passage. Statistics on strict SAcc (`code/stats.py`): McNemar
(exact, two-sided) and TOST equivalence (±3 points).

## Results (test set, 1,400 questions; thesis Chapter 5)

From `output/bioasq/test_open_bm25s/test_open_bm25s.md` (regenerated exactly by `scripts/reproduce_tables.py`).

| Configuration | SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 | Params | Query latency (CPU) | End-to-end / question |
|---|---|---|---|---|---|---|---|---|---|
| 1. BM25 only (bm25s) | 0.486 | 0.568 | 0.229 | 0.800 | 0.881 | 0.635 | 0 | 0.4 ms | 1.95 s |
| 2. mxbai dense only | 0.491 | 0.587 | 0.239 | 0.838 | 0.906 | 0.695 | 335.1 M | 114.0 ms | 2.00 s |
| 3. mxbai + BM25 (bm25s) RRF | 0.501 | 0.586 | 0.233 | 0.854 | 0.911 | 0.698 | 335.1 M | | |
| 4. MedCPT dense only | 0.494 | 0.570 | 0.225 | 0.789 | 0.871 | 0.617 | 219.0 M | 85.3 ms | 2.01 s |
| 5. MedCPT + BM25 (bm25s) RRF | 0.496 | 0.579 | 0.224 | 0.844 | 0.912 | 0.673 | 219.0 M | | |
| 6. MiniLM dense only | 0.481 | 0.568 | 0.229 | 0.766 | 0.843 | 0.613 | 22.7 M | 70.9 ms | 1.94 s |
| **7. MiniLM + BM25 (bm25s) RRF (proposed)** | **0.496** | **0.589** | 0.237 | 0.825 | 0.904 | 0.658 | 22.7 M | 83.2 ms | 2.03 s |

Pre-declared comparisons (strict SAcc): **7 vs 2** (primary) is equivalent within ±3 points (TOST p = 0.0001;
difference +0.43 points, 90% CI −0.74 to +1.59; McNemar 52 / 46, p = 0.61), with about 15× fewer encoder parameters;
**7 vs 6** (secondary): +1.4 points, McNemar 56 / 36, p = 0.047. Cost columns (index size, corpus encoding time) and all
tables are in the report; the statistics are in `test_open_bm25s_internal_stats.md`.

## Which commits produced the thesis results

| What | Branch / commit |
|---|---|
| Open-retrieval test run (Chapter 5): seeds, KG-64 extraction, 7 answer runs, timing, latency, scoring | `test/open-bm25s` **`69f271b`** (code `3b731a4` `code/tools/test_open_bm25s.py`, chain script `69f271b`) |
| Pipeline used by that run (KG steps, reader, context-window fix, overflow fallback; unchanged from `26848f3` to `3b731a4`) | `test/final` `26848f3` |
| KG-64 extractor | `ce5ca3b` |
| Report and statistics | `40f223c`; post-hoc comparisons 7 vs 3 and 7 vs 5 `d304dd0` / `96ca99a` |
| **Appendix, Setting B (hard distractors)** — produced with **rank_bm25** (BM25Okapi) | `test/final` `dc2cf95` (pipeline `26848f3`) |

The appendix Setting B results used `rank_bm25` (BM25Okapi) as the BM25 implementation. This branch keeps only the final pipeline, with `bm25s` as the only BM25; to inspect or rerun Setting B,
check out `26848f3` / `dc2cf95`.

This branch (`final`) is the same method with the code of the experiments that did not make it into the thesis
removed (rank_bm25, Setting A/B pools, plain RAG mode, title-only and entity-only expansion, DAT-select, SPLADE, fusion
sweeps, k-sensitivity, fuse-then-rerank, KG-guided seeding, the Qwen reader) and the run tool split into readable
modules. Checks that it is the same method (CPU, see "Verification"): the tables regenerate exactly; the corpus and
labels rebuild byte for byte; the pool KG equals the run's; the KG2RAG contexts of old and new code are identical.

## Setup

Tested with Python 3.10, CUDA 12.1 and one RTX 4090 (24 GB), in a single environment:

```bash
conda create -n kg2rag python=3.10 && conda activate kg2rag
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.6 -r requirements.txt
huggingface-cli download BAAI/bge-reranker-large --local-dir model/bge-reranker-large
```

The reader and the KG extractor are Llama-3.1-8B-Instruct (needs Hugging Face access approval), served by vLLM:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192 \
    --gpu-memory-utilization 0.72 --max-num-seqs 16 --enforce-eager
```

`data/`, `model/` and `output/` are read from the repository root, or from `$KG2RAG_ROOT` if it is set.

## Data

* **BioASQ 13b** (not redistributed). Register at http://participants-area.bioasq.org, download the Task 13b training
  set and build the question files from it and the committed ID lists (`data/bioasq/dev_ids.txt`, `test_ids.txt`):

  ```bash
  python code/preprocess/make_splits.py --bioasq /path/to/training13b.json
  # -> data/bioasq/factoid.json, dev_200.json, test_1400.json
  ```

  md5 of the files used in the thesis: `factoid.json` baf92349719103ac45ad9a12e08243d6, `dev_200.json`
  ec900b55fc49138a991ddddf78d97beb, `test_1400.json` 28464b74fedb3e5674db31c3e61b7875.
* **rag-mini-bioasq** is loaded by `datasets` from the Hugging Face hub
  ([`rag-datasets/rag-mini-bioasq`](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq), `text-corpus`).
* **Open corpus and labels** (CPU): `python code/preprocess/build_open_corpus.py` → `output/bioasq/open/`.
* **Corpus embeddings** (GPU, about 10 min): `python code/preprocess/encode_corpus.py`.
* **KG-64**: `code/run_test.py --stage kg` extracts every pool passage that has no record yet into a new folder under
  `data/bioasq/kgs/` (vLLM running). No script ever overwrites a KG file or an output.

## Reproducing the tables (CPU, no GPU)

The Chapter 5 tables are regenerated from the stored outputs of the thesis run (`output/bioasq/test_open_bm25s/`:
answers `*_h0.json`, `seeds.json`, `latency.json`, `timing.json`; plus `test_1400.json`, the test labels, the corpus and
`cost.json`). These run outputs, the labels and the corpus are not in the public repository (BioASQ data is not
redistributed), so the check needs a local copy of the thesis run; the numbers it checks are those in the table above:

```bash
python scripts/reproduce_tables.py --check
```

This prints Tables 5.1, 5.2, 5.3 and the statistics and checks every line against the thesis run's report and stats file
(`output/bioasq/test_open_bm25s/`); it takes a few seconds.

## Demo (one question)

With vLLM running (see Setup):

```bash
python scripts/demo.py --qid 6028183e1cb411341a0000f1             # a BioASQ dev/test question: also shows the gold answer
python scripts/demo.py "Which gene is mutated in cystic fibrosis?" # any question
```

It runs the proposed MiniLM + BM25 (bm25s) RRF seed retrieval over the corpus and KG2RAG on the question, and prints
the seeds, the KG expansion, the context passed to the reader and the answer.

## Rerunning the whole test

```bash
setsid nohup bash scripts/run_test.sh test_open_rerun >> output/logs/run_test.log 2>&1 < /dev/null &
```

`scripts/run_test.sh` runs every stage of `code/run_test.py` (seeds → KG-64 → 7 answer runs → timing → cost → latency →
score), starts and stops vLLM, sets `PYTHONHASHSEED=0`, and writes to `output/bioasq/test_open_rerun/` (never over an
existing run). It needs the whole GPU; in the thesis run the 7 answer runs alone took 6.2 hours.

## Repository structure

```
code/
  retrievers.py          the 7 seed configurations: bm25s, RRF, MD5 tie-break, shared pool, seed scores
  embedders.py           mxbai / MedCPT / MiniLM encoders
  corpus.py              paths, questions, open corpus, passage labels, KG-64 store (folder lookup)
  pipeline.py            KG2RAG: KG expansion, graph filter, ordering, overflow fallback, reader
  evaluate.py            SAcc, LAcc, ROUGE-2
  scoring.py             tables and statistics of a run
  stats.py               McNemar and TOST
  run_test.py            the full open-retrieval test, stage by stage
  util/                  KG expansion, graph filter, response synthesis (from KG²RAG)
  preprocess/
    make_splits.py       BioASQ question files from the BioASQ 13b training file and the ID lists
    build_open_corpus.py open corpus and passage labels
    encode_corpus.py     dense corpus embeddings
    extract_kg64.py      KG-64 triplet extraction (vLLM)
  tests/                 unit tests (python -m pytest code/tests -q)
scripts/
  demo.py                one question through the proposed method
  fig5_1_hit10_vs_sacc.py  Figure 5.1, Hit@10 vs strict SAcc scatter, from the run's scores.json (CPU): python scripts/fig5_1_hit10_vs_sacc.py [--scores …/test_open_bm25s/scores.json] [--out_dir figures]
  fig5_2_cost_vs_sacc.py   Figure 5.2, CPU corpus encoding time (log) vs strict SAcc scatter, from scores.json, latency.json and embedders/answers/cost.json (CPU): python scripts/fig5_2_cost_vs_sacc.py [--scores …] [--cost …] [--latency …] [--out_dir figures]
  reproduce_tables.py    Chapter 5 tables from the stored outputs (CPU)
  run_test.sh            detached driver of the whole test
data/bioasq/             dev/test question-ID lists (question files and KGs are not tracked)
output/bioasq/test_open_bm25s/  report, statistics, latency and timing of the thesis run (thesis repository only)
```

## Verification

Done on the CPU for this branch (the GPU was in use by another job):

* `scripts/reproduce_tables.py --check`: Tables 5.1, 5.2, 5.3, the metric counts and all statistics are identical,
  line by line, to the thesis run's report and stats file (and a perturbed answer file is detected).
* `make_splits.py` rebuilds `factoid.json`, `dev_200.json` and `test_1400.json` byte for byte; `build_open_corpus.py`
  rebuilds `corpus.jsonl` byte for byte and the dev and test labels identically.
* The KG store rebuilds the run's pool KG (`open_kg.json`, 32,851 passages) exactly.
* Seeds: BM25 only reproduces the stored top-10 on all 1,400 test questions; MiniLM + BM25 (bm25s) RRF with
  CPU-encoded queries reproduces the stored top-10 on 200/200 sampled questions (RRF scores identical on 198; on 2 a
  dense rank deep in the list differs by one through float rounding between CPU and GPU query encoding).
* The KG2RAG contexts (after expansion, graph filter, ordering and overflow fallback; node ids, scores and texts; CPU
  reranker) of the thesis code and this branch are identical for all 7 configurations on test questions
  56bc751eac7ad10019000013 and 6028183e1cb411341a0000f1 (14 contexts), the second being the one question where the
  overflow fallback triggered (same 2 chunks dropped, 11,974 → 2,975 tokens, as in the thesis run).
* Unit tests: `python -m pytest code/tests -q`.

**Pending before the defence (need the GPU):**

* Seeds of all 7 configurations on all 1,400 test questions with GPU query encoders = the stored `seeds.json`.
* `scripts/demo.py` on one dev question with vLLM.
* Answers of this branch's pipeline = the stored answers for a sample of test questions (vLLM).
* `code/preprocess/encode_corpus.py` reproduces the cached corpus embeddings; `run_test.py --stage cost`.
* KG-64 extraction (`extract_kg64.py`) on a few passages reproduces their stored records.
* `scripts/run_test.sh` end to end has not been run on this branch.
* `figures/plot_figure_5_1.py` (Figure 5.1 from `scores.json`) is not yet included.

## Acknowledgements

The pipeline and the modules in `code/util/` come from the official KG²RAG implementation
([nju-websoft/KG2RAG](https://github.com/nju-websoft/KG2RAG), commit `7d626c7`); `framework.jpg` is the framework figure
from that repository. Changes made here to upstream files:

* `code/util/kg_post_processor.py`: a `bioasq` dataset mode (node ids `doc_key##chunk_key`, handled like HotpotQA's), and
  the `entity+siblings` KG expansion: KG²RAG's own expansion (unchanged; on BioASQ only its sibling step fires) plus pool
  chunks that share a normalised triplet entity with a seed (`entity_expand`, `merge_expansions`). The graph filter's
  algorithm is unchanged (it only gets the `bioasq` mode).
* `code/util/kg_response_synthesizer.py`: a context that does not fit one reader prompt raises an error instead of
  being split (it is handled by the overflow fallback in `code/pipeline.py`).
* `code/util/prompt_helper.py`: unchanged.

Please cite the KG²RAG paper:

```bibtex
@inproceedings{KG2RAG,
  title     = {Knowledge Graph-Guided Retrieval Augmented Generation},
  author    = {Zhu, Xiangrong and Xie, Yuexiang and Liu, Yi and Li, Yaliang and Hu, Wei},
  booktitle = {NAACL},
  year      = {2025}
}
```

Licensed, like the original repository, under the GNU General Public License v3.0 (see [LICENSE](LICENSE)).
