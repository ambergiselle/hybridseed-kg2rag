# Open-retrieval TEST run test_open_bm25s — 7 configurations, BM25 = bm25s, one shared pool (KG2RAG mode)

**Note (2026-11-29, written before anything ran):** "New open-retrieval test run test_open_bm25s (29 Nov): 7 configurations with BM25 = bm25s everywhere, one shared KG pool per question. Configuration 7 (MiniLM + BM25 (bm25s) RRF) is the proposed method. Primary comparison: 7 vs 2 (mxbai dense only), TOST ±3 points strict SAcc and McNemar; secondary: 7 vs 6 (MiniLM dense only), McNemar; everything else exploratory. Significance tests are in test_open_bm25s_internal_stats.md only."

Setup (written 2026-11-29, before running): identical to test_open7 (`output/bioasq/test_open7/test_open7.md`, branch `test/open7` 89a0202 / 029fef2) except where stated. 1,400 BioASQ 13b factoid test questions (`data/bioasq/test_1400.json`); open retrieval over the same 46,242-passage corpus (`output/bioasq/open/corpus.jsonl`); test labels = test_open's `labels_test.json` (read only). Seven configurations, corpus-level seeds (top-10, seed k = 10): 1. BM25 only (bm25s); 2. mxbai-embed-large-v1 dense only; 3. mxbai + BM25 (bm25s) RRF; 4. MedCPT dense only; 5. MedCPT + BM25 (bm25s) RRF; 6. MiniLM dense only; 7. MiniLM + BM25 (bm25s) RRF. BM25 = bm25s (`retrievers.BM25sScorer`: method robertson, k1 1.5, b 0.75, same tokens) everywhere = test_open7's "MiniLM + BM25 (bm25s)" row. RRF k = 60 over minrank(dense) and minrank(bm25s) (as test_open7). Seed scores: the RRF sum for RRF; min-max over the shared pool for dense only and for BM25 only (= the pipeline's BM25 retriever, HybridAlphaRetriever alpha 0). Ranking ties broken by the MD5 key. One shared pool per question = union of all 7 configurations' top-20 in the order minilm_dense, mxbai_dense, medcpt_dense, minilm_bm25s, bm25s, mxbai_bm25s, medcpt_bm25s. Sanity check after seed retrieval, before KG extraction and generation: configurations 2, 4, 6 must have test_open7's top-10 seed ids and configuration 7 its top-10 ids and RRF scores, on all 1,400 questions, else stop. KG2RAG mode (KG-64, entity+siblings, unchanged GraphFilter, bge-reranker-large, RERANK_BS 8), PYTHONHASHSEED 0 in every stage, context-window fix (8128, Llama tokenizer; e063e00), overflow fallback (drop the lowest-reranked chunk; 26848f3), frozen reader (Llama-3.1-8B-Instruct via vLLM, --gpu-memory-utilization 0.72, temperature 0, max_tokens 256). KG-64: existing folders read only (extract_subkgs_hard → extract_subkgs → extract_subkgs_open → extract_subkgs_open2 → extract_subkgs_open_test); only uncovered pool passages are extracted (rag-mini: extractor ce5ca3b; gold: extract_triplets wrapper), into a staging folder, then installed as NEW files in the new folder `data/bioasq/kgs/extract_subkgs_open_bm25s/` atomically (temp file + link, never overwriting). Scoring as test_open7. Cost study for configurations 1, 2, 4, 6, 7 (method of test_open7; bm25s index size and build time measured here). Dry run first on 5 dev questions (`dryrun_dev5/`). Branch `test/open-bm25s` from test/open7 `029fef2`; commit hashes recorded in every output file. md5 snapshots of `output/bioasq/test/`, `test_final/`, `test_open/`, `test_open7/` and the KG folders are taken at the start and re-checked after every stage.

## Sanity check vs test_open7 (after seed retrieval, before KG extraction and generation)

Seeds at commit `69f271b`, PYTHONHASHSEED 0. Identical top-10 seeds vs `output/bioasq/test_open7/seeds.json` (dense: ids; MiniLM + BM25 (bm25s): ids and RRF scores), of 1400: {'mxbai_dense': 1400, 'medcpt_dense': 1400, 'minilm_dense': 1400, 'minilm_bm25s': 1400} — **passed**.

- Seed rule re-check on all 200 dev questions vs the earlier dev open runs (dense top-10): {'minilm_dense': 200, 'mxbai_dense': 200, 'medcpt_dense': 200}.
- Determinism over two independent encodings (top-20 ids and scores): {'bm25s': 1400, 'mxbai_dense': 1400, 'mxbai_bm25s': 1400, 'medcpt_dense': 1400, 'medcpt_bm25s': 1400, 'minilm_dense': 1400, 'minilm_bm25s': 1400}.
- Shared pool: 50.8 passages / question (test_open7: 49.0; on average 46.3 passages in both), 32,851 unique. Seed lists differ (of 1400): {'mxbai_bm25s vs mxbai_dense': 1400, 'medcpt_bm25s vs medcpt_dense': 1400, 'minilm_bm25s vs minilm_dense': 1400, 'minilm_bm25s vs bm25s': 1400, 'bm25s vs minilm_dense': 1400}.
- KG-64 records already present: extract_subkgs_hard 30,099, extract_subkgs_open 484, extract_subkgs_open_test 2,096, todo 172 (todo: rag-mini 172, gold 0). Questions where the 10 longest pool passages exceed one prompt: 26.

## KG-64 coverage and prompt-split check (before the answer runs)

Code: `code/tools/test_open_bm25s.py`, branch `test/open-bm25s`, seeds at commit `69f271b`, this stage at `69f271b`.

- Shared pool (union of all 7 configurations' top-20, order minilm_dense, mxbai_dense, medcpt_dense, minilm_bm25s, bm25s, mxbai_bm25s, medcpt_bm25s): 50.8 passages / question, 32,851 unique.
- KG-64 records before: extract_subkgs_hard 30,099, extract_subkgs_open 484, extract_subkgs_open_test 2,096, todo 172.
- New files in `data/bioasq/kgs/extract_subkgs_open_bm25s/`: 172 (rag-mini 172 passages via extractor ce5ca3b, 6 without triplets; gold 0 via the extract_triplets wrapper, 0 without triplets), written via a staging folder with an atomic no-overwrite install. Every pool passage has an extraction record.

| Run | seeds with triplets / 10 | questions with all 10 seeds covered |
|---|---|---|
| 1. BM25 only (bm25s) | 9.87 | 1227/1400 |
| 2. mxbai dense only | 9.87 | 1242/1400 |
| 3. mxbai + BM25 (bm25s) RRF | 9.88 | 1250/1400 |
| 4. MedCPT dense only | 9.86 | 1225/1400 |
| 5. MedCPT + BM25 (bm25s) RRF | 9.87 | 1232/1400 |
| 6. MiniLM dense only | 9.86 | 1218/1400 |
| 7. MiniLM + BM25 (bm25s) RRF | 9.86 | 1218/1400 |

Pool passages with triplets: 50.0 / question (of 50.8).

Prompt-split check: 26 questions where the 10 longest pool passages would not fit one reader prompt; their actual final contexts were checked exactly for all 7 configurations. Contexts that overflow (expected overflow-fallback triggers in the answer runs): 1:

| Question | Run | chunks | context tokens | after fallback: chunks dropped → context tokens (budget) |
|---|---|---|---|---|
| 6028183e1cb411341a0000f1 | MiniLM dense only | 10 | 11974 | 2 → 2975 (7713) |

## Results

Code: branch `test/open-bm25s`; seeds / KG / answers at commit `69f271b` / `69f271b` / bm25s `69f271b`, mxbai_dense `69f271b`, mxbai_bm25s `69f271b`, medcpt_dense `69f271b`, medcpt_bm25s `69f271b`, minilm_dense `69f271b`, minilm_bm25s `69f271b`; timing `69f271b`, latency `69f271b`, scoring `69f271b`. PYTHONHASHSEED = 0 in every stage. Log: `output/logs/test_open_bm25s.log`.

### Checks

- Runs (answers / empty / seed docs = seeds): bm25s 1400/0/1400; mxbai_dense 1400/0/1400; mxbai_bm25s 1400/0/1400; medcpt_dense 1400/0/1400; medcpt_bm25s 1400/0/1400; minilm_dense 1400/0/1400; minilm_bm25s 1400/0/1400.
- **Overflow fallback**: expected from the exact check ['6028183e1cb411341a0000f1|minilm_dense']; triggered 1 time(s): question 6028183e1cb411341a0000f1 / MiniLM dense only: dropped 2 chunk(s), context 11974 → 2975 tokens (budget 7713) (as expected).
- Timing study (live corpus retrieval): live seeds = stored seeds bm25s 100/100, mxbai_dense 100/100, medcpt_dense 100/100, minilm_dense 100/100, minilm_bm25s 100/100; answers = main run bm25s 100/100, mxbai_dense 100/100, medcpt_dense 100/100, minilm_dense 100/100, minilm_bm25s 100/100; live seeds outside the shared pool: bm25s 0, mxbai_dense 0, medcpt_dense 0, minilm_dense 0, minilm_bm25s 0.

Metrics: strict SAcc and LAcc over all 1,400 questions (n = 1400); ROUGE-2 F1 (justification vs the first ideal answer) over the **n = 837** questions where all 7 runs have a justification; Hit@5 / Hit@10 / MRR@10 of the top-10 seeds (passage level) over the **n = 1102** questions with ≥ 1 containment answer-bearing passage (test_open's `labels_test.json`).

### Table 5.1 — main comparison (open retrieval, test, KG2RAG mode, one shared 7-configuration pool)

| Configuration | SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 | Params | Index size | Corpus encoding (GPU / CPU) | Query latency (CPU) | End-to-end time / question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. BM25 only (bm25s) | 0.486 | 0.568 | 0.229 | 0.800 | 0.881 | 0.635 | 0 (no learned parameters) | BM25 (bm25s) 31 MB | n/a / BM25 index 0.05 min (CPU) | 0.4 ms | 1.95 s |
| 2. mxbai dense only | 0.491 | 0.587 | 0.239 | 0.838 | 0.906 | 0.695 | 335.1 M | dense 181 MB | 6.6 min / 312 min | 114.0 ms | 2.00 s |
| 4. MedCPT dense only | 0.494 | 0.570 | 0.225 | 0.789 | 0.871 | 0.617 | 219.0 M | dense 135 MB | 2.1 min / 98 min | 85.3 ms | 2.01 s |
| 6. MiniLM dense only | 0.481 | 0.568 | 0.229 | 0.766 | 0.843 | 0.613 | 22.7 M | dense 68 MB | 0.3 min / 8 min | 70.9 ms | 1.94 s |
| 7. MiniLM + BM25 (bm25s) RRF | 0.496 | 0.589 | 0.237 | 0.825 | 0.904 | 0.658 | 22.7 M | dense 68 MB + BM25 (bm25s) 31 MB | 0.3 min / 8 min; + BM25 index 0.05 min (CPU) | 83.2 ms | 2.03 s |

Cost columns: Params, dense index size (46,242-passage open corpus, float32 N × d × 4) and dense corpus encoding time reused from the earlier cost measurement as in test_open7 (`output/bioasq/embedders/answers/cost.json`, commit 956ac45; GPU = NVIDIA GeForce RTX 4090; **CPU encoding time extrapolated** from a 200-passage sample; MedCPT parameters = query + article encoders). BM25 (bm25s) index = sparse score matrix (data + indices + indptr); its build time (corpus tokenisation + indexing, CPU, mean of 3) was measured in this run (`latency.json`): 0.8 s + 2.0 s. Query latency = mean per query, batch size 1, CPU, 100 questions, 16 torch threads: query encoding + dense search + top-10, and for BM25 tokenisation + bm25s scoring (+ RRF) + top-10. End-to-end = timing study, mean over 100 questions one at a time after 5 warm-up (`timing.json`): live corpus retrieval (query encoding on the GPU), shared pool, KG expansion, GraphFilter + reranker, one vLLM call; one configuration's models loaded at a time.

### Table 5.2 — dense encoders (dense only)

| Encoder | Params | SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|
| 2. mxbai dense only | 335.1 M | 0.491 | 0.587 | 0.239 | 0.838 | 0.906 | 0.695 |
| 4. MedCPT dense only | 219.0 M | 0.494 | 0.570 | 0.225 | 0.789 | 0.871 | 0.617 |
| 6. MiniLM dense only | 22.7 M | 0.481 | 0.568 | 0.229 | 0.766 | 0.843 | 0.613 |

### Table 5.3 — dense only vs + BM25 (bm25s) RRF, per encoder

| Encoder | Retrieval | SAcc | LAcc | ROUGE-2 F1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|
| mxbai-embed-large-v1 | 2. dense only | 0.491 | 0.587 | 0.239 | 0.838 | 0.906 | 0.695 |
| | 3. + BM25 (bm25s) RRF | 0.501 | 0.586 | 0.233 | 0.854 | 0.911 | 0.698 |
| MedCPT | 4. dense only | 0.494 | 0.570 | 0.225 | 0.789 | 0.871 | 0.617 |
| | 5. + BM25 (bm25s) RRF | 0.496 | 0.579 | 0.224 | 0.844 | 0.912 | 0.673 |
| MiniLM | 6. dense only | 0.481 | 0.568 | 0.229 | 0.766 | 0.843 | 0.613 |
| | 7. + BM25 (bm25s) RRF | 0.496 | 0.589 | 0.237 | 0.825 | 0.904 | 0.658 |

### Differences vs test_open7

- BM25 is the bm25s implementation (method robertson, k1 1.5, b 0.75, `retrievers.BM25sScorer`, same tokens as test_open7's MiniLM + BM25 (bm25s) row) in every configuration; no rank_bm25 configuration. New configurations: BM25 only (bm25s), mxbai + BM25 (bm25s) RRF, MedCPT + BM25 (bm25s) RRF. BM25 only seed score = min-max of the bm25s scores over the shared pool.
- Shared pool = union of this run's 7 top-20s: 50.8 passages / question (test_open7: 49.0; 46.3 in both on average).
- The 4 configurations also in test_open7 have identical top-10 seeds (sanity check: {'mxbai_dense': 1400, 'medcpt_dense': 1400, 'minilm_dense': 1400, 'minilm_bm25s': 1400}); the dense-only seed scores are min-max normalised over the new pool and the candidate pool differs, so their answers can differ. Identical answers vs test_open7 (of 1400): mxbai dense only 1016, MedCPT dense only 995, MiniLM dense only 1036, MiniLM + BM25 (bm25s) RRF 972.
- Quality old (test_open7) → new: mxbai dense only SAcc 0.496 → 0.491, LAcc 0.588 → 0.587; MedCPT dense only SAcc 0.494 → 0.494, LAcc 0.567 → 0.570; MiniLM dense only SAcc 0.484 → 0.481, LAcc 0.572 → 0.568; MiniLM + BM25 (bm25s) RRF SAcc 0.499 → 0.496, LAcc 0.591 → 0.589 (ROUGE-2 common sets differ: test_open7 n = 834, here n = 837; retrieval metrics are identical by the sanity check).
- Cost: BM25 index size and build time are bm25s only; the query latency now includes query tokenisation and times RRF on the bm25s scores (test_open7 timed tokenisation-free bm25s scoring and RRF on the rank_bm25 vector); end-to-end timing covers configurations 1, 2, 4, 6, 7 only.

