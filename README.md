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
(exact, two-sided) and TOST equivalence (margin ±0.02 = 2 points, as in the thesis; ±0.03 kept as a reference).

## Results (test set, 1,400 questions; thesis Chapter 5)

From the thesis run's stored outputs (`output/bioasq/test_open_bm25s/`); the thesis tables 5.1–5.5 are regenerated
exactly by `scripts/chapter5_tables.py`.

| Configuration | SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 | Params | Query latency (CPU) | End-to-end / question |
|---|---|---|---|---|---|---|---|---|---|
| 1. BM25 only (bm25s) | 0.486 | 0.568 | 0.229 | 0.800 | 0.881 | 0.635 | 0 | 0.4 ms | 1.95 s |
| 2. mxbai dense only | 0.491 | 0.587 | 0.239 | 0.838 | 0.906 | 0.695 | 335.1 M | 114.0 ms | 2.00 s |
| 3. mxbai + BM25 (bm25s) RRF | 0.501 | 0.586 | 0.233 | 0.854 | 0.911 | 0.698 | 335.1 M | | |
| 4. MedCPT dense only | 0.494 | 0.570 | 0.225 | 0.789 | 0.871 | 0.617 | 219.0 M | 85.3 ms | 2.01 s |
| 5. MedCPT + BM25 (bm25s) RRF | 0.496 | 0.579 | 0.224 | 0.844 | 0.912 | 0.673 | 219.0 M | | |
| 6. MiniLM dense only | 0.481 | 0.568 | 0.229 | 0.766 | 0.843 | 0.613 | 22.7 M | 70.9 ms | 1.94 s |
| **7. MiniLM + BM25 (bm25s) RRF (proposed)** | **0.496** | **0.589** | 0.237 | 0.825 | 0.904 | 0.658 | 22.7 M | 83.2 ms | 2.03 s |

Pre-declared comparisons (strict SAcc): **7 vs 2** (primary) is equivalent within ±0.02 (TOST p = 0.013;
difference +0.43 points, 90% CI −0.74 to +1.59; McNemar 52 / 46, p = 0.61), with about 15× fewer encoder parameters;
7 vs 4 (MedCPT) is also equivalent within ±0.02 (TOST p = 0.016). With the reference margin ±0.03 both TOST p < 0.001;
**7 vs 6** (secondary): +1.4 points, McNemar 56 / 36, p = 0.047. Cost columns (index size, corpus encoding time) and
the statistics (Table 5.5) are produced by `scripts/chapter5_tables.py`.

## Scope of this repository

This repository holds only the final method and the code of the thesis test run, with `bm25s` as the only BM25
implementation. The code of the experiments that did not make it into the thesis is not included (Setting A/B
distractor pools, plain RAG mode, title-only and entity-only expansion, DAT-select, SPLADE, fusion sweeps,
k-sensitivity, fuse-then-rerank, KG-guided seeding, the Qwen reader). The appendix Setting B results (hard
distractors) were produced with `rank_bm25` (BM25Okapi) and are not reproducible from this repository. Checks that this
code is the same method as the thesis run (CPU, see "Verification"): the tables regenerate exactly; the corpus and
labels rebuild byte for byte; the pool KG equals the run's; the KG2RAG contexts of the run code and this code are
identical.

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
  set and save it as `data/bioasq/training13b.json` (the thesis used the file with md5
  9c8768e09bdadff81ec7d009e788eb82, 47,434,600 bytes; 5,389 questions: 1,600 factoid, 1,047 list, 1,283 summary,
  1,459 yesno). Build the question files from it and the committed ID lists (`data/bioasq/dev_ids.txt`, `test_ids.txt`):

  ```bash
  python code/preprocess/make_splits.py --bioasq data/bioasq/training13b.json
  # -> data/bioasq/factoid.json, dev_200.json, test_1400.json (existing files are never overwritten)
  ```

  md5 of the files used in the thesis: `factoid.json` baf92349719103ac45ad9a12e08243d6, `dev_200.json`
  ec900b55fc49138a991ddddf78d97beb, `test_1400.json` 28464b74fedb3e5674db31c3e61b7875.

  **Recreating the dev/test split.** The split was drawn once: `dev` = `random.seed(42); random.sample(factoid, 200)`
  over the 1,600 factoid questions in file order (`dev_ids.txt`, in sample order), `test` = the other 1,400 in file
  order (`test_ids.txt`). `make_splits.py` uses the committed lists only if they equal this draw byte for byte
  (md5 `dev_ids.txt` b507c6586fdf66c1f20038cc5623711d, `test_ids.txt` a2135eba45b6cf2d7d9ba1724be7c3f8), and draws
  them only if neither exists. `--check` repeats the draw and the integrity checks and compares all five files by md5
  with those on disk and those of the thesis, without writing anything:

  ```bash
  python code/preprocess/make_splits.py --factoid data/bioasq/factoid.json --check
  python code/preprocess/make_splits.py --bioasq data/bioasq/training13b.json --check   # also: count per question type
  ```

* **rag-mini-bioasq** ([`rag-datasets/rag-mini-bioasq`](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq),
  `text-corpus`, CC BY 2.5), Hub revision `224a87f64a5c3a720b5bc627cf760f543b2f1e79`, the one the thesis corpus was
  built from. An optional local copy goes to `data/ragmini_bioasq/passages.parquet` (not in this repository: the revision's
  `data/passages.parquet/part.0.parquet`, byte-identical; 40,221 rows, 24,470,604 bytes,
  md5 b17d1bc49854d915a035835162e9ea23, sha256 = Hub LFS object id
  93afd23506e6ab65451a43a411fd6481b6378a00fef7983b44cc8c3ddbb37c84). `corpus.py` reads the local file if it exists,
  otherwise `load_dataset(..., revision=<that hash>)`; `build_open_corpus.py --ragmini local|hub` forces one source.
* **Open corpus and labels** (CPU): `python code/preprocess/build_open_corpus.py` → `output/bioasq/open/`.
* **Corpus embeddings** (GPU, about 10 min): `python code/preprocess/encode_corpus.py`.
* **KG-64**: all extracted records are merged into one file (not in this repository), `data/bioasq/kgs/kg64.json` = {doc_key: {record key:
  triplets}} (10,801,925 bytes, md5 0ca589294ecac8840c82af0ac8b35548; 38,110 doc_keys, 44,608 records of which 546
  are empty `[]`, i.e. passages without triplets), with its provenance file `kg64_sources.json` = {doc_key: {record key:
  source folder}} (3,032,804 bytes, md5 ccf4ef27357a969e186f6adeb7200637). `code/preprocess/merge_kg64.py` built both,
  read only, from the seven KG-64 folders of `corpus.KG_MERGE_DIRS`: the six folders the thesis run read
  (`corpus.KG_DIRS`) and, last, `extract_subkgs_open_bm25s_dev5` (the 5-question dev dry run). On duplicate keys the
  first folder wins, as in `KGStore`, and a record under another key (raw vs stripped snippet md5) of a gold passage that
  an earlier folder already holds is left out (452 records `KGStore` could never read), so every lookup returns what the
  folders return. `KGStore` reads `kg64.json` by default and falls back to the folders if it is absent;
  `code/run_test.py --stage kg` extracts every pool passage that has no record yet into a new folder under
  `data/bioasq/kgs/` (vLLM running), read after `kg64.json` (`--kg_dirs` takes merged files and folders). Neither the
  merged file nor the folders are tracked. No script ever overwrites a KG file or an output.

## Reproducing the tables (CPU, no GPU)

The Chapter 5 tables are regenerated from the stored outputs of the thesis run (`output/bioasq/test_open_bm25s/`:
answers `*_h0.json`, `seeds.json`, `latency.json`, `timing.json`; plus `test_1400.json`, the test labels, the corpus and
`cost.json`). These run outputs, the labels and the corpus are not in this repository (BioASQ data is not
redistributed), so the check needs a local copy of the thesis run (`output/bioasq/test_open_bm25s/`,
`output/bioasq/open/corpus.jsonl`, `output/bioasq/test_open/labels_test.json`,
`output/bioasq/embedders/answers/cost.json`; set `KG2RAG_ROOT` to its folder). The numbers checked are those in the
table above:

```bash
python scripts/chapter5_tables.py --check            # Tables 5.1-5.5, Figure 5.1 data and Table 5.5 statistics
python scripts/fig5_1_hit10_vs_sacc.py               # Figure 5.1: Hit@10 vs strict SAcc -> figures/
python scripts/fig5_2_cost_vs_sacc.py                # Figure 5.2: CPU corpus encoding time vs strict SAcc -> figures/
```

`chapter5_tables.py` prints Tables 5.1–5.5 (with the Figure 5.1 data and the McNemar / TOST statistics of Table 5.5)
and, with `--check`, compares every line with the stored reference in `output/bioasq/test_open_bm25s/` (exit 1 on any
difference): `chapter5_tables_m002.md` for the thesis TOST margin ±0.02 (default `--margin 0.02`), and
`chapter5_tables.md` for the reference margin (`--margin 0.03 --check`). `--out FILE` also writes them to a new file. The figure scripts read `scores.json`,
`latency.json` and `cost.json` and write PNG and PDF to `figures/` (or `--out_dir`). Each takes a few seconds.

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
mkdir -p output/logs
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
  corpus.py              paths, questions, open corpus, passage labels, KG-64 store (kg64.json, or folders)
  pipeline.py            KG2RAG: KG expansion, graph filter, ordering, overflow fallback, reader
  evaluate.py            SAcc, LAcc, ROUGE-2
  scoring.py             tables and statistics of a run
  stats.py               McNemar and TOST
  run_test.py            the full open-retrieval test, stage by stage
  util/                  KG expansion, graph filter, response synthesis (from KG²RAG)
  preprocess/
    make_splits.py       factoid filter, dev/test ID lists (seed 42) and question files; --check verifies all five
    build_open_corpus.py open corpus and passage labels
    encode_corpus.py     dense corpus embeddings
    extract_kg64.py      KG-64 triplet extraction (vLLM)
    merge_kg64.py        merges KG-64 folders into data/bioasq/kgs/kg64.json + kg64_sources.json (folders read only)
  tests/                 unit tests (python -m pytest code/tests -q)
scripts/
  demo.py                one question through the proposed method
  chapter5_tables.py     Chapter 5 Tables 5.1-5.5 from the stored outputs, --check against the stored copy (CPU)
  fig5_1_hit10_vs_sacc.py  Figure 5.1, Hit@10 vs strict SAcc (CPU)
  fig5_2_cost_vs_sacc.py   Figure 5.2, CPU corpus encoding time vs strict SAcc (CPU)
  check_kg64.py          kg64.json vs the stored pool KG and the KG folders (CPU)
  run_test.sh            detached driver of the whole test
data/bioasq/             dev/test question-ID lists (BioASQ files, rag-mini copy and KGs are not tracked)
output/bioasq/test_open_bm25s/  outputs of the thesis run (not in this repository; see "Reproducing the tables")
```

## Verification

Done on the CPU:

* `scripts/chapter5_tables.py --check`: Tables 5.1–5.5, the Figure 5.1 data, the statistics and the metric counts are
  identical, line by line, to the stored thesis tables; `fig5_1_hit10_vs_sacc.py` reproduces the thesis Figure 5.1
  byte for byte.
* `make_splits.py --check` recreates the ID lists (seed-42 draw) and `factoid.json`, `dev_200.json` and
  `test_1400.json` byte for byte, from `training13b.json` and from `factoid.json`; `build_open_corpus.py`
  rebuilds `corpus.jsonl` byte for byte (md5 2ba1f34cfd215fd8bef4e980ab196b7e) and the dev and test labels identically,
  from the local `passages.parquet` and from the Hub at the pinned revision alike.
* `scripts/check_kg64.py`: reading only `kg64.json` + `kg64_sources.json`, the KG store rebuilds the run's pool KG
  (`open_kg.json`, 32,851 passages) byte for byte, and over all 46,242 corpus passages it returns the same triplets and
  source folder as the seven folders. The dev dry run's pool KG (`--run_dir .../dryrun_dev5 --kg_only`, 231 passages):
  the kg part is byte-identical.
* Seeds: BM25 only reproduces the stored top-10 on all 1,400 test questions; MiniLM + BM25 (bm25s) RRF with
  CPU-encoded queries reproduces the stored top-10 on 200/200 sampled questions (RRF scores identical on 198; on 2 a
  dense rank deep in the list differs by one through float rounding between CPU and GPU query encoding).
* The KG2RAG contexts (after expansion, graph filter, ordering and overflow fallback; node ids, scores and texts; CPU
  reranker) of the thesis run code and this code are identical for all 7 configurations on test questions
  56bc751eac7ad10019000013 and 6028183e1cb411341a0000f1 (14 contexts), the second being the one question where the
  overflow fallback triggered (same 2 chunks dropped, 11,974 → 2,975 tokens, as in the thesis run).
* Unit tests: `python -m pytest code/tests -q`.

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
