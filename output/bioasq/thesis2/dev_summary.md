# BioASQ dev (200 questions): plain RAG vs KG2RAG, 64-cap vs per-sentence KGs

## Summary

**Does per-sentence extraction help KG2RAG on dev? No.** KG-sent and KG-64 differ by at most 0.5 points on SAcc and LAcc for every retriever. Only 1–3 questions flip in each direction, and all six tests give p = 1.0. Neither KG variant beats plain RAG either. KG2RAG sits 0–3 SAcc points below plain for every retriever and both KGs, and none of these gaps is significant. The per-sentence KGs did fix the truncation artefact of the 64-token cap: mid-word tail entities fell from 567 to 28, and 28 is the heuristic's noise floor. Coverage did not improve where it matters, though. The answer string appears in gold-passage triplets for 59.0% of questions with KG-64 and 58.5% with KG-sent. Two likely reasons:

1. On BioASQ, KG2RAG's triplet expansion hop never fires. It only follows triplet heads or tails that equal a pool *document key* (`ents` in `build_chunks`), and none of the 18,046 (KG-64) or 101,253 (KG-sent) triplet entities does. So expansion only adds unretrieved sibling snippets of the top documents, whatever the KG contains. The KG can only act through the graph-filter and rerank step. That step does change the final context for about 40% of questions, but not the accuracy.
2. Per-sentence extraction mostly enriched the distractors, not the gold snippets. Gold BioASQ snippets are usually 1–2 sentences, while distractors are full rag-mini abstracts. Triplets per gold passage went from 3.2 to 4.3, and per distractor from 3.5 to 31.9. Questions with an entity shared between a gold passage and a distractor rose from 14.5% to 54.0%.

**Does RRF beat dense in any mode? No.** RRF is 0.5–1.5 points below dense on SAcc and 2.0–2.5 below on LAcc in all three modes. At the seed level, BM25 brings in a gold document that dense missed for only 1 of 145 questions: union Hit@10 is 0.979, against 0.972 for dense alone. Fusion has almost nothing to add and mixes in BM25's weaker ranking (seed MRR 0.670 vs 0.772). Even an oracle choosing the better of dense and BM25 per question beats dense by only 1–2.5 points.

**Which differences are significant? None after correction.** Of the 30 McNemar exact tests, only one has p < 0.05 before correction: BM25 vs dense on SAcc within KG-64 (−5.0 points, 5 vs 15 discordant, p = 0.041). Every test has a Holm-adjusted p of 1.000. Each comparison has only 3–20 discordant questions, so dev cannot detect differences smaller than about 5 points. Any claim needs the test set.

**Ceiling.** For 55 of the 200 dev questions, no gold snippet contains an exact-answer string. Every run scores 0–2% SAcc on them, which caps reachable SAcc on dev at about 73%. With a gold document among the seeds, accuracy climbs with the number of gold seeds: roughly 0.6 SAcc with one, and 0.83–0.91 with four or more.

## Setup and provenance

- Data: `data/bioasq/dev_200.json`, pools = gold snippets + 15 saved rag-mini distractors (`distractors_15.json`). The test set was not used.
- KGs: KG-64 = `data/bioasq/kgs/extract_subkgs` (per passage, `max_tokens` 64). KG-sent = `data/bioasq/kgs/extract_subkgs_sent` (per sentence, pysbd, `max_tokens` 256; 3,092 passages extracted, 13 with no triplets, 0 failed). Both cover all 5,337 dev-pool passages (4,519 docs).
- Runs: `dev_plain_{dense,bm25,rrf}.json` and `dev_kg_{dense,bm25,rrf}_sent.json` are new (2026-11-18). `dev_kg_{dense,bm25,rrf}.json` are the existing KG-64 runs (2026-11-12), produced after the tie-breaking fix `2a3a2ab`. Seed lists are identical across all three modes for every retriever (200/200).
- Reranker batch size: plain and KG-64 used 128 (the FlagReranker default). KG-sent used 8 (`RERANK_BS=8`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), because 128 and 32 ran out of GPU memory next to vLLM. No run needed the batch-4 fallback. Batch 32 vs 128 gave a max absolute score difference of 1.05e-5 and identical rankings, measured on 3 dev questions × 160 pairs. Batch size therefore doesn't affect results. Log: `output/logs/dev_kg_sent_batchsizes.txt`.
- None of the nine runs logged "Sample … failed", and all 1,800 answers are non-empty.
- Generator: Llama-3.1-8B-Instruct (vLLM). Metrics are from `code/evaluate.py` with `--top_k 10`; the per-question recomputation matches every `.eval.txt`.

## 1. All nine dev runs

Answer metrics are over 200 questions. ROUGE-2 F1 is averaged over the answers that contain a justification (n). Hit@10 and seed MRR are over the 145 questions that have an answer-bearing gold document.

| Mode | Retriever | SAcc | LAcc | MRR | ROUGE-2 F1 (n) | Hit@10 | Seed MRR |
|---|---|---|---|---|---|---|---|
| Plain RAG | dense | 0.490 | 0.595 | 0.531 | 0.255 (170) | 0.972 | 0.772 |
| Plain RAG | bm25 | 0.460 | 0.555 | 0.498 | 0.230 (179) | 0.897 | 0.670 |
| Plain RAG | rrf | 0.475 | 0.570 | 0.509 | 0.241 (173) | 0.959 | 0.770 |
| KG2RAG, 64-cap KG | dense | 0.480 | 0.580 | 0.518 | 0.261 (167) | 0.972 | 0.772 |
| KG2RAG, 64-cap KG | bm25 | 0.430 | 0.555 | 0.478 | 0.242 (182) | 0.897 | 0.670 |
| KG2RAG, 64-cap KG | rrf | 0.475 | 0.560 | 0.507 | 0.247 (178) | 0.959 | 0.770 |
| KG2RAG, per-sentence KG | dense | 0.475 | 0.585 | 0.517 | 0.262 (168) | 0.972 | 0.772 |
| KG2RAG, per-sentence KG | bm25 | 0.430 | 0.560 | 0.480 | 0.241 (181) | 0.897 | 0.670 |
| KG2RAG, per-sentence KG | rrf | 0.470 | 0.565 | 0.507 | 0.250 (173) | 0.959 | 0.770 |

## 2. McNemar exact tests

Two-sided exact binomial test on the discordant pairs. A is the first system named, B the second. Δ = A − B in accuracy points. Holm-adjusted p is over all 30 tests.

| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| RRF vs dense | Plain RAG | SAcc | 95 | 0 | 3 | 102 | -1.5 | 0.250 | 1.000 |
| RRF vs dense | Plain RAG | LAcc | 113 | 1 | 6 | 80 | -2.5 | 0.125 | 1.000 |
| RRF vs dense | KG2RAG, 64-cap KG | SAcc | 92 | 3 | 4 | 101 | -0.5 | 1.000 | 1.000 |
| RRF vs dense | KG2RAG, 64-cap KG | LAcc | 110 | 2 | 6 | 82 | -2.0 | 0.289 | 1.000 |
| RRF vs dense | KG2RAG, per-sentence KG | SAcc | 91 | 3 | 4 | 102 | -0.5 | 1.000 | 1.000 |
| RRF vs dense | KG2RAG, per-sentence KG | LAcc | 111 | 2 | 6 | 81 | -2.0 | 0.289 | 1.000 |
| BM25 vs dense | Plain RAG | SAcc | 90 | 2 | 8 | 100 | -3.0 | 0.109 | 1.000 |
| BM25 vs dense | Plain RAG | LAcc | 107 | 4 | 12 | 77 | -4.0 | 0.077 | 1.000 |
| BM25 vs dense | KG2RAG, 64-cap KG | SAcc | 81 | 5 | 15 | 99 | -5.0 | 0.041 * | 1.000 |
| BM25 vs dense | KG2RAG, 64-cap KG | LAcc | 106 | 5 | 10 | 79 | -2.5 | 0.302 | 1.000 |
| BM25 vs dense | KG2RAG, per-sentence KG | SAcc | 81 | 5 | 14 | 100 | -4.5 | 0.064 | 1.000 |
| BM25 vs dense | KG2RAG, per-sentence KG | LAcc | 108 | 4 | 9 | 79 | -2.5 | 0.267 | 1.000 |
| KG-64 vs plain | dense | SAcc | 91 | 5 | 7 | 97 | -1.0 | 0.774 | 1.000 |
| KG-64 vs plain | dense | LAcc | 112 | 4 | 7 | 77 | -1.5 | 0.549 | 1.000 |
| KG-64 vs plain | bm25 | SAcc | 85 | 1 | 7 | 107 | -3.0 | 0.070 | 1.000 |
| KG-64 vs plain | bm25 | LAcc | 106 | 5 | 5 | 84 | +0.0 | 1.000 | 1.000 |
| KG-64 vs plain | rrf | SAcc | 91 | 4 | 4 | 101 | +0.0 | 1.000 | 1.000 |
| KG-64 vs plain | rrf | LAcc | 108 | 4 | 6 | 82 | -1.0 | 0.754 | 1.000 |
| KG-sent vs plain | dense | SAcc | 91 | 4 | 7 | 98 | -1.5 | 0.549 | 1.000 |
| KG-sent vs plain | dense | LAcc | 112 | 5 | 7 | 76 | -1.0 | 0.774 | 1.000 |
| KG-sent vs plain | bm25 | SAcc | 84 | 2 | 8 | 106 | -3.0 | 0.109 | 1.000 |
| KG-sent vs plain | bm25 | LAcc | 106 | 6 | 5 | 83 | +0.5 | 1.000 | 1.000 |
| KG-sent vs plain | rrf | SAcc | 90 | 4 | 5 | 101 | -0.5 | 1.000 | 1.000 |
| KG-sent vs plain | rrf | LAcc | 107 | 6 | 7 | 80 | -0.5 | 1.000 | 1.000 |
| KG-sent vs KG-64 | dense | SAcc | 94 | 1 | 2 | 103 | -0.5 | 1.000 | 1.000 |
| KG-sent vs KG-64 | dense | LAcc | 115 | 2 | 1 | 82 | +0.5 | 1.000 | 1.000 |
| KG-sent vs KG-64 | bm25 | SAcc | 84 | 2 | 2 | 112 | +0.0 | 1.000 | 1.000 |
| KG-sent vs KG-64 | bm25 | LAcc | 110 | 2 | 1 | 87 | +0.5 | 1.000 | 1.000 |
| KG-sent vs KG-64 | rrf | SAcc | 93 | 1 | 2 | 104 | -0.5 | 1.000 | 1.000 |
| KG-sent vs KG-64 | rrf | LAcc | 110 | 3 | 2 | 85 | +0.5 | 1.000 | 1.000 |

`*` marks p < 0.05 before correction.

## 3. Oracle: dense OR BM25

This is the share of the 200 questions answered correctly by at least one of the dense and BM25 runs in the same mode.

| Mode | Metric | dense | bm25 | rrf | dense ∨ bm25 | dense ∨ bm25 ∨ rrf |
|---|---|---|---|---|---|---|
| Plain RAG | SAcc | 0.490 | 0.460 | 0.475 | 0.500 | 0.500 |
| Plain RAG | LAcc | 0.595 | 0.555 | 0.570 | 0.615 | 0.615 |
| KG2RAG, 64-cap KG | SAcc | 0.480 | 0.430 | 0.475 | 0.505 | 0.510 |
| KG2RAG, 64-cap KG | LAcc | 0.580 | 0.555 | 0.560 | 0.605 | 0.610 |
| KG2RAG, per-sentence KG | SAcc | 0.475 | 0.430 | 0.470 | 0.500 | 0.505 |
| KG2RAG, per-sentence KG | LAcc | 0.585 | 0.560 | 0.565 | 0.605 | 0.610 |

## 4. Seed diagnosis

Seeds are the same in all three modes for each retriever (checked: 200/200 identical seed lists), so these are retriever properties. Here a gold document is an answer-bearing BioASQ document, defined as in `evaluate.py`. 145 of the 200 questions have one.

- Hit@10: dense 141/145 (0.972), bm25 130/145 (0.897), rrf 139/145 (0.959).
- **Union Hit@10 (dense top-10 ∪ bm25 top-10): 142/145 = 0.979.**
- Questions where only BM25 gets a gold document into the top 10: **1**. Where only dense does: 12. Neither: 3.
  That single BM25-only question was answered wrongly (SAcc) by every run; only plain BM25 got it right under LAcc.

**Gold seeds per question and answer correctness.** The count is the number of answer-bearing documents among the (up to 10) seed documents. Each cell is SAcc / LAcc for the questions in that bin.

*dense*

| Gold seeds | n | Plain | KG-64 | KG-sent |
|---|---|---|---|---|
| no gold doc | 55 | 0.02 / 0.09 | 0.02 / 0.09 | 0.02 / 0.09 |
| 0 | 4 | 0.25 / 0.25 | 0.25 / 0.25 | 0.25 / 0.25 |
| 1 | 61 | 0.61 / 0.67 | 0.61 / 0.67 | 0.57 / 0.66 |
| 2 | 19 | 0.53 / 0.84 | 0.63 / 0.74 | 0.63 / 0.79 |
| 3 | 13 | 0.46 / 0.85 | 0.38 / 0.77 | 0.46 / 0.77 |
| 4+ | 48 | 0.90 / 0.94 | 0.83 / 0.94 | 0.83 / 0.96 |

Mean gold seeds per question (145 questions): 3.05, median 2.

*bm25*

| Gold seeds | n | Plain | KG-64 | KG-sent |
|---|---|---|---|---|
| no gold doc | 55 | 0.00 / 0.05 | 0.00 / 0.07 | 0.02 / 0.07 |
| 0 | 15 | 0.07 / 0.13 | 0.07 / 0.20 | 0.07 / 0.20 |
| 1 | 64 | 0.66 / 0.77 | 0.58 / 0.73 | 0.56 / 0.72 |
| 2 | 16 | 0.44 / 0.69 | 0.44 / 0.75 | 0.38 / 0.75 |
| 3 | 15 | 0.73 / 0.80 | 0.73 / 0.80 | 0.73 / 0.87 |
| 4+ | 35 | 0.89 / 0.97 | 0.86 / 0.94 | 0.89 / 0.97 |

Mean gold seeds per question (145 questions): 2.38, median 1.

*rrf*

| Gold seeds | n | Plain | KG-64 | KG-sent |
|---|---|---|---|---|
| no gold doc | 55 | 0.00 / 0.07 | 0.02 / 0.07 | 0.02 / 0.07 |
| 0 | 6 | 0.00 / 0.17 | 0.00 / 0.00 | 0.00 / 0.17 |
| 1 | 64 | 0.58 / 0.69 | 0.61 / 0.69 | 0.59 / 0.69 |
| 2 | 19 | 0.53 / 0.74 | 0.47 / 0.74 | 0.47 / 0.68 |
| 3 | 11 | 0.64 / 0.73 | 0.64 / 0.73 | 0.64 / 0.82 |
| 4+ | 45 | 0.91 / 0.96 | 0.87 / 0.93 | 0.87 / 0.93 |

Mean gold seeds per question (145 questions): 2.77, median 2.

**Does the KG change the context the LLM sees?** The table gives the share of the 200 questions whose final supporting-chunk set is identical between two modes, and whose answer text is identical.

| Retriever | ctx plain = KG-64 | ctx plain = KG-sent | ctx KG-64 = KG-sent | answer KG-64 = KG-sent |
|---|---|---|---|---|
| dense | 0.61 | 0.57 | 0.64 | 0.64 |
| bm25 | 0.61 | 0.61 | 0.68 | 0.72 |
| rrf | 0.60 | 0.61 | 0.64 | 0.69 |

Mean supporting chunks per question (dense): plain 10.00, KG-64 9.61, KG-sent 9.54.

## 5. KG statistics over the dev pools

A pool is one question's candidate set: its BioASQ gold snippets plus 15 rag-mini distractors. "Gold" here means a BioASQ snippet passage and "distractor" a rag-mini passage. Entity matching uses the exact stripped string, as `GraphFilterPostProcessor` does; lower-cased figures are in brackets.

Unique pool passages: 5337 (2496 gold, 2841 distractor), across 200 questions.

| Statistic | KG-64 | KG-sent |
|---|---|---|
| Triplets total | 18,046 | 101,253 |
| Triplets / gold passage (mean, median) | 3.2, 3.0 | 4.3, 3.0 |
| Triplets / distractor passage (mean, median) | 3.5, 4 | 31.9, 31 |
| Gold passages with 0 triplets | 1.2% | 0.7% |
| Distractor passages with 0 triplets | 1.4% | 0.1% |
| Max triplets / passage | 6 | 495 |
| Tail entities ending mid-word (truncation heuristic) | 567 (3.1% of triplets) | 28 (0.0% of triplets) |
| Passages with ≥1 such tail | 567 (10.6%) | 22 (0.4%) |
| Entities shared by ≥2 gold passages / question (mean) | 6.8 [6.7] | 8.9 [8.8] |
| Questions with ≥1 gold–gold shared entity | 80.5% [82.0%] | 80.5% [83.0%] |
| Entities shared gold–distractor / question (mean) | 0.2 [0.2] | 1.3 [1.4] |
| Questions with ≥1 gold–distractor shared entity | 14.5% [16.5%] | 54.0% [57.0%] |
| Entity-graph connected components / pool (mean) | 34.7 | 137.9 |
| Largest component, share of entities (mean) | 15.0% | 7.8% |
| Passage-graph components / pool (passages linked by a shared entity) | 17.8 | 8.5 |
| Gold passages linked to another gold passage (mean share) | 64.3% | 66.1% |
| Answer string in any gold triplet (200 q) | 59.0% | 58.5% |
| Answer string in triplets of an answer-bearing doc (145 q) | 80.0% | 78.6% |
| Answer string in gold passage text (upper bound, 200 q) | 74.0% | 74.0% |

### Notes on section 5

- **Truncation heuristic.** A tail entity counts as truncated when it occurs in its passage only as a mid-word prefix (plural -s/-es excluded). The 64-cap extractor had no `endswith(">")` check, so a triplet cut off by the token cap kept its tail minus the final character. KG-64 shows exactly one such tail in each of 567 passages, which fits one cut-off triplet per response. KG-sent's 28 is the heuristic's false-positive floor.
- **Graph statistics.** These cover the whole pool. KG2RAG's graph filter only sees the nodes left after expansion (seeds plus siblings), so they describe what is available, not what the filter actually used.
- **Component counts.** More entity-graph components with KG-sent (34.7 → 137.9) just reflect many more distinct entities. In the passage graph the components fell (17.8 → 8.5), because more passages, mostly distractors, now share an entity.

