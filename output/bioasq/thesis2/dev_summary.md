# BioASQ dev (200 questions): plain RAG vs KG2RAG, KG-64 vs KG-sent, title vs entity+siblings expansion, fuse_rerank seeds, Setting B (hard distractors)

## Summary

**Fixing KG expansion helps a little, mainly with the 64-cap KG, but nothing is significant.** Original KG2RAG expansion ("title") never uses the KG on BioASQ. The new "entity+siblings" mode keeps title mode's sibling snippets and adds 1-hop entity links. With KG-64 it improves on title mode for every retriever: +1.0 to +2.5 SAcc points and +0.5 to +3.5 LAcc points. The closest calls are RRF (SAcc 5 vs 0 discordant, p = 0.062; LAcc 9 vs 2, p = 0.065). Against plain RAG, KG-64 with entity+siblings is level with dense (SAcc 0.490 vs 0.490, LAcc 0.605 vs 0.595) and +2.5 points ahead with RRF on both metrics (p = 0.125 and 0.267). KG-64 entity+siblings with RRF has the best SAcc of all 15 runs (0.500), and with dense the best LAcc (0.605).

**Per-sentence KGs still don't help, and with entity+siblings they hurt.** KG-sent entity+siblings is behind KG-64 entity+siblings with dense (−2.5 SAcc, −3.5 LAcc) and with RRF (−4.5 SAcc: 1 vs 10 discordant, p = 0.012). That is the smallest p of all 68 tests, but Holm gives 0.797. Only BM25 gains: KG-sent entity+siblings is +3.5 SAcc over KG-sent title (p = 0.092) and +3.0 LAcc over plain (p = 0.238). The likely cause is distractor noise. Per-sentence extraction gives distractors about 32 triplets each, against about 4 for gold snippets, so about 38% of the chunks entity mode adds are distractors, compared with about 3% with KG-64 (section 6). The final context of KG-sent entity+siblings is identical to plain for only 4–10% of questions, and it holds fewer gold chunks than KG-64 entity+siblings for every retriever (section 4).

**The mechanism works as intended, mainly for the weaker retrievers.** Before filtering, entity+siblings raises gold recall of the candidate set from 0.783 to 0.898 with dense, from 0.612 to 0.799 with BM25, and from 0.726 to 0.873 with RRF (KG-64). The graph filter and reranker keep part of that. With KG-64 entity+siblings, the LLM context holds 5.76 gold chunks per question for BM25 (59% of the context) against 4.98 (50%) with plain, and 6.26 against 6.05 for RRF. With dense it holds slightly fewer than plain (6.46 vs 6.67), which fits dense gaining nothing on SAcc.

**RRF vs dense.** RRF now edges ahead of dense in the two entity+siblings modes: on SAcc with KG-64 (+1.0: 2 vs 0 discordant, p = 0.5), and on LAcc with KG-sent (+2.5: 9 vs 4, p = 0.267). In the KG-sent case that's mostly because dense drops there. In plain RAG and both title modes, RRF trails dense on both metrics (−0.5 to −2.5). At the seed level BM25 adds a gold document dense missed for only 1 of 145 questions.

**Which differences are significant? None after correction.** Of 68 McNemar exact tests, three have p < 0.05 before correction:
- KG-sent entity+siblings vs KG-64 entity+siblings, RRF, SAcc: p = 0.012
- BM25 vs dense, KG-64 title, SAcc: p = 0.041
- BM25 vs dense, KG-64 entity+siblings, LAcc: p = 0.049

Their Holm-adjusted p-values are 0.797 and above. Each comparison has only 3–21 discordant questions, so dev can't resolve differences under about 5 points. The direction (KG-64 entity+siblings ≥ title, and ≥ plain for RRF) is worth confirming on the test set, but on dev it is not established.

**fuse_rerank does not replace RRF (pre-declared rule).** fuse_rerank re-scores the union of the dense and BM25 top-10 with bge-reranker-large and keeps the top 10 (section 7). It has the best seed MRR of all retrievers (0.791 vs 0.772 dense, 0.770 RRF; Hit@10 0.972, same as dense). The rule was fixed before the runs: higher dev SAcc in KG-64 entity+siblings; tie → LAcc; tie → keep RRF. There, RRF has SAcc 0.500 against fuse_rerank's 0.475 (−2.5: 4 vs 9 discordant, p = 0.267), so **RRF stays**. fuse_rerank has the best LAcc of all 17 dev runs (0.620, +2.5 over RRF: 10 vs 5, p = 0.302). In plain RAG it sits between dense and RRF (SAcc 0.480, LAcc 0.585). None of the 8 fuse_rerank tests is near significance (all Holm-adjusted p = 1.000).

**Setting B (hard distractors): RRF loses its edge and falls behind dense (section 8).** With the 15 random distractors replaced by mined hard negatives (BM25 + mxbai, leakage-filtered), and the method frozen, seed Hit@10 drops from 0.972 to 0.931 for dense, from 0.959 to 0.869 for RRF and from 0.897 to 0.772 for BM25. Accuracy drops less than retrieval: dense −1.5 SAcc in KG mode and −1.0 in plain. RRF drops most: KG2RAG + RRF goes from 0.500 to 0.445 SAcc (0 questions gained, 11 lost, p = 0.001, Holm 0.012 over the 12 A-vs-B tests), the only A-vs-B difference that survives Holm. Within Setting B, RRF is behind dense in both modes: KG −3.0 SAcc (1 vs 7, p = 0.070, Holm 0.211) and plain −4.0 SAcc (1 vs 9, p = 0.021, Holm 0.086). So RRF's small dev edge over dense in KG-64 entity+siblings (Setting A: +1.0 SAcc, 2 vs 0, p = 0.5) does not hold under hard distractors.

**Ceiling (unchanged).** For 55 of the 200 dev questions, no gold snippet contains an exact-answer string. Every run scores 0–2% SAcc on them, which caps reachable SAcc on dev at about 73%.

## Setup and provenance

- Data: `data/bioasq/dev_200.json`, pools = gold snippets + 15 saved rag-mini distractors (`distractors_15.json`). The test set was not used.
- KGs: KG-64 = `data/bioasq/kgs/extract_subkgs` (per passage, `max_tokens` 64). KG-sent = `data/bioasq/kgs/extract_subkgs_sent` (per sentence, pysbd, `max_tokens` 256; 3,092 passages extracted, 13 with no triplets, 0 failed). Both cover all 5,337 dev-pool passages (4,519 docs).
- Expansion modes (`--expansion`, `code/util/kg_post_processor.py`):
  - `title`: the original KG2RAG. It follows triplet entities that equal a doc key, which never happens on BioASQ (0 of 18,046 / 101,253 triplet entities). So it only adds unretrieved snippets of the top "highly related" seed docs.
  - `entity+siblings`: title mode's additions plus 1-hop entity links. Entity links connect pool chunks that share a normalised triplet entity: lowercase, collapsed whitespace, stripped punctuation. Stop entities and hubs (entities in more than 30% of the pool's chunks) are skipped. Scores follow the original rule, and a chunk added by both parts keeps the higher score. `GraphFilterPostProcessor` is unchanged.
- Runs (all `dev_*.json` in this folder):
  - `dev_plain_{r}`: plain RAG, 2026-11-18
  - `dev_kg_{r}`: KG-64, title, 2026-11-12, made after the tie-breaking fix `2a3a2ab`
  - `dev_kg_{r}_sent`: KG-sent, title, 2026-11-18
  - `dev_kg_{r}_entsib`: KG-64, entity+siblings, 2026-11-18
  - `dev_kg_{r}_sent_entsib`: KG-sent, entity+siblings, 2026-11-18
  - `dev_plain_fuse_rerank`, `dev_kg_fuse_rerank_entsib`: fuse_rerank seeds (commits `7a2e441`, `766c5a0`), plain and KG-64 entity+siblings, 2026-11-18
  - Setting B (hard distractors), 2026-11-19: `dev_kg_{r}_hardB_entsib` (KG-64 entity+siblings) and `dev_plain_{r}_hardB` (plain), with `DISTRACTORS=distractors_hard15.json` (commit `6bacf09`, built by `code/preprocess/make_hard_distractors.py`) and `KG_DIR=data/bioasq/kgs/extract_subkgs_hard`. That KG folder is a copy of `extract_subkgs` plus the 979 new dev hard-distractor passages, extracted with the KG-64 extractor (`code/preprocess/extract_kg_bioasq_kg64.py`, commit `ce5ca3b`; 14 with no triplets, 0 failed); dev coverage 5,587/5,587 passages, 200/200 questions.

  Seed lists are identical across all five modes for every retriever (200/200), and across both fuse_rerank runs.
- Reranker batch size: plain and KG-64 title used 128 (the FlagReranker default). All KG-sent runs and all entity+siblings runs used 8, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, because 128 and 32 ran out of GPU memory next to vLLM on the KG-sent candidates. The batch-4 fallback was never needed. Batch 32 vs 128 gave a max absolute score difference of 1.05e-5 and identical rankings (3 dev questions × 160 pairs). The two fuse_rerank runs and all six Setting B runs also used 8 with expandable segments (Setting B log: `output/logs/dev_hardB_status.txt`). Logs: `output/logs/dev_kg_sent_batchsizes.txt`, `output/logs/dev_kg_entsib_batchsizes.txt`, `output/logs/dev_fuse_batchsizes.txt`.
- None of the 23 runs logged "Sample … failed", and all 4,600 answers are non-empty.
- vLLM: Setting A dev runs used `--gpu-memory-utilization 0.73`; from Setting B onward 0.72 (other flags unchanged), because the restarted server no longer left room for the embedder and reranker at 0.73. Consistency check at 0.72: plain + dense, Setting A, first 20 dev questions gave answers, supporting chunks and seeds identical to `dev_plain_dense.json` (20/20; `output/bioasq/settingB/dev_plain_dense_check072.json`).
- Generator: Llama-3.1-8B-Instruct (vLLM). Metrics are from `code/evaluate.py` with `--top_k 10`; the per-question recomputation matches every `.eval.txt`.
- Reproduce: sections 1–5, 7 and 8 with `python tools/stage3_analysis.py`, section 6 with `python tools/expansion_stats.py`, the section 7 seed and score-scale checks with `python tools/fuse_stage1.py <dir>` then `python tools/fuse_attr.py <dir>` (all run from `code/`, read-only, no LLM).

## 1. All 15 dev runs

Answer metrics are over 200 questions. ROUGE-2 F1 is averaged over the answers that contain a justification (n). Hit@10 and seed MRR are over the 145 questions that have an answer-bearing gold document.

| Mode | Retriever | SAcc | LAcc | MRR | ROUGE-2 F1 (n) | Hit@10 | Seed MRR |
|---|---|---|---|---|---|---|---|
| Plain RAG | dense | 0.490 | 0.595 | 0.531 | 0.255 (170) | 0.972 | 0.772 |
| Plain RAG | bm25 | 0.460 | 0.555 | 0.498 | 0.230 (179) | 0.897 | 0.670 |
| Plain RAG | rrf | 0.475 | 0.570 | 0.509 | 0.241 (173) | 0.959 | 0.770 |
| KG2RAG, KG-64, title expansion | dense | 0.480 | 0.580 | 0.518 | 0.261 (167) | 0.972 | 0.772 |
| KG2RAG, KG-64, title expansion | bm25 | 0.430 | 0.555 | 0.478 | 0.242 (182) | 0.897 | 0.670 |
| KG2RAG, KG-64, title expansion | rrf | 0.475 | 0.560 | 0.507 | 0.247 (178) | 0.959 | 0.770 |
| KG2RAG, KG-sent, title expansion | dense | 0.475 | 0.585 | 0.517 | 0.262 (168) | 0.972 | 0.772 |
| KG2RAG, KG-sent, title expansion | bm25 | 0.430 | 0.560 | 0.480 | 0.241 (181) | 0.897 | 0.670 |
| KG2RAG, KG-sent, title expansion | rrf | 0.470 | 0.565 | 0.507 | 0.250 (173) | 0.959 | 0.770 |
| KG2RAG, KG-64, entity+siblings | dense | 0.490 | 0.605 | 0.530 | 0.253 (165) | 0.972 | 0.772 |
| KG2RAG, KG-64, entity+siblings | bm25 | 0.455 | 0.560 | 0.495 | 0.249 (176) | 0.897 | 0.670 |
| KG2RAG, KG-64, entity+siblings | rrf | 0.500 | 0.595 | 0.536 | 0.249 (176) | 0.959 | 0.770 |
| KG2RAG, KG-sent, entity+siblings | dense | 0.465 | 0.570 | 0.506 | 0.256 (167) | 0.972 | 0.772 |
| KG2RAG, KG-sent, entity+siblings | bm25 | 0.465 | 0.585 | 0.515 | 0.247 (171) | 0.897 | 0.670 |
| KG2RAG, KG-sent, entity+siblings | rrf | 0.455 | 0.595 | 0.510 | 0.257 (169) | 0.959 | 0.770 |

## 2. McNemar exact tests

Two-sided exact binomial test on the discordant pairs. A is the first system named, B the second. Δ = A − B in accuracy points. Holm-adjusted p is over all 68 tests.

| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| RRF vs dense | Plain RAG | SAcc | 95 | 0 | 3 | 102 | -1.5 | 0.250 | 1.000 |
| RRF vs dense | Plain RAG | LAcc | 113 | 1 | 6 | 80 | -2.5 | 0.125 | 1.000 |
| RRF vs dense | KG2RAG, KG-64, title expansion | SAcc | 92 | 3 | 4 | 101 | -0.5 | 1.000 | 1.000 |
| RRF vs dense | KG2RAG, KG-64, title expansion | LAcc | 110 | 2 | 6 | 82 | -2.0 | 0.289 | 1.000 |
| RRF vs dense | KG2RAG, KG-sent, title expansion | SAcc | 91 | 3 | 4 | 102 | -0.5 | 1.000 | 1.000 |
| RRF vs dense | KG2RAG, KG-sent, title expansion | LAcc | 111 | 2 | 6 | 81 | -2.0 | 0.289 | 1.000 |
| RRF vs dense | KG2RAG, KG-64, entity+siblings | SAcc | 98 | 2 | 0 | 100 | +1.0 | 0.500 | 1.000 |
| RRF vs dense | KG2RAG, KG-64, entity+siblings | LAcc | 114 | 5 | 7 | 74 | -1.0 | 0.774 | 1.000 |
| RRF vs dense | KG2RAG, KG-sent, entity+siblings | SAcc | 85 | 6 | 8 | 101 | -1.0 | 0.791 | 1.000 |
| RRF vs dense | KG2RAG, KG-sent, entity+siblings | LAcc | 110 | 9 | 4 | 77 | +2.5 | 0.267 | 1.000 |
| BM25 vs dense | Plain RAG | SAcc | 90 | 2 | 8 | 100 | -3.0 | 0.109 | 1.000 |
| BM25 vs dense | Plain RAG | LAcc | 107 | 4 | 12 | 77 | -4.0 | 0.077 | 1.000 |
| BM25 vs dense | KG2RAG, KG-64, title expansion | SAcc | 81 | 5 | 15 | 99 | -5.0 | 0.041 * | 1.000 |
| BM25 vs dense | KG2RAG, KG-64, title expansion | LAcc | 106 | 5 | 10 | 79 | -2.5 | 0.302 | 1.000 |
| BM25 vs dense | KG2RAG, KG-sent, title expansion | SAcc | 81 | 5 | 14 | 100 | -4.5 | 0.064 | 1.000 |
| BM25 vs dense | KG2RAG, KG-sent, title expansion | LAcc | 108 | 4 | 9 | 79 | -2.5 | 0.267 | 1.000 |
| BM25 vs dense | KG2RAG, KG-64, entity+siblings | SAcc | 89 | 2 | 9 | 100 | -3.5 | 0.065 | 1.000 |
| BM25 vs dense | KG2RAG, KG-64, entity+siblings | LAcc | 108 | 4 | 13 | 75 | -4.5 | 0.049 * | 1.000 |
| BM25 vs dense | KG2RAG, KG-sent, entity+siblings | SAcc | 87 | 6 | 6 | 101 | +0.0 | 1.000 | 1.000 |
| BM25 vs dense | KG2RAG, KG-sent, entity+siblings | LAcc | 109 | 8 | 5 | 78 | +1.5 | 0.581 | 1.000 |
| KG-64 title vs Plain | dense | SAcc | 91 | 5 | 7 | 97 | -1.0 | 0.774 | 1.000 |
| KG-64 title vs Plain | dense | LAcc | 112 | 4 | 7 | 77 | -1.5 | 0.549 | 1.000 |
| KG-64 title vs Plain | bm25 | SAcc | 85 | 1 | 7 | 107 | -3.0 | 0.070 | 1.000 |
| KG-64 title vs Plain | bm25 | LAcc | 106 | 5 | 5 | 84 | +0.0 | 1.000 | 1.000 |
| KG-64 title vs Plain | rrf | SAcc | 91 | 4 | 4 | 101 | +0.0 | 1.000 | 1.000 |
| KG-64 title vs Plain | rrf | LAcc | 108 | 4 | 6 | 82 | -1.0 | 0.754 | 1.000 |
| KG-sent title vs Plain | dense | SAcc | 91 | 4 | 7 | 98 | -1.5 | 0.549 | 1.000 |
| KG-sent title vs Plain | dense | LAcc | 112 | 5 | 7 | 76 | -1.0 | 0.774 | 1.000 |
| KG-sent title vs Plain | bm25 | SAcc | 84 | 2 | 8 | 106 | -3.0 | 0.109 | 1.000 |
| KG-sent title vs Plain | bm25 | LAcc | 106 | 6 | 5 | 83 | +0.5 | 1.000 | 1.000 |
| KG-sent title vs Plain | rrf | SAcc | 90 | 4 | 5 | 101 | -0.5 | 1.000 | 1.000 |
| KG-sent title vs Plain | rrf | LAcc | 107 | 6 | 7 | 80 | -0.5 | 1.000 | 1.000 |
| KG-sent title vs KG-64 title | dense | SAcc | 94 | 1 | 2 | 103 | -0.5 | 1.000 | 1.000 |
| KG-sent title vs KG-64 title | dense | LAcc | 115 | 2 | 1 | 82 | +0.5 | 1.000 | 1.000 |
| KG-sent title vs KG-64 title | bm25 | SAcc | 84 | 2 | 2 | 112 | +0.0 | 1.000 | 1.000 |
| KG-sent title vs KG-64 title | bm25 | LAcc | 110 | 2 | 1 | 87 | +0.5 | 1.000 | 1.000 |
| KG-sent title vs KG-64 title | rrf | SAcc | 93 | 1 | 2 | 104 | -0.5 | 1.000 | 1.000 |
| KG-sent title vs KG-64 title | rrf | LAcc | 110 | 3 | 2 | 85 | +0.5 | 1.000 | 1.000 |
| KG-64 ent+sib vs Plain | dense | SAcc | 93 | 5 | 5 | 97 | +0.0 | 1.000 | 1.000 |
| KG-64 ent+sib vs Plain | dense | LAcc | 114 | 7 | 5 | 74 | +1.0 | 0.774 | 1.000 |
| KG-64 ent+sib vs Plain | bm25 | SAcc | 85 | 6 | 7 | 102 | -0.5 | 1.000 | 1.000 |
| KG-64 ent+sib vs Plain | bm25 | LAcc | 104 | 8 | 7 | 81 | +0.5 | 1.000 | 1.000 |
| KG-64 ent+sib vs Plain | rrf | SAcc | 94 | 6 | 1 | 99 | +2.5 | 0.125 | 1.000 |
| KG-64 ent+sib vs Plain | rrf | LAcc | 110 | 9 | 4 | 77 | +2.5 | 0.267 | 1.000 |
| KG-sent ent+sib vs Plain | dense | SAcc | 90 | 3 | 8 | 99 | -2.5 | 0.227 | 1.000 |
| KG-sent ent+sib vs Plain | dense | LAcc | 108 | 6 | 11 | 75 | -2.5 | 0.332 | 1.000 |
| KG-sent ent+sib vs Plain | bm25 | SAcc | 86 | 7 | 6 | 101 | +0.5 | 1.000 | 1.000 |
| KG-sent ent+sib vs Plain | bm25 | LAcc | 105 | 12 | 6 | 77 | +3.0 | 0.238 | 1.000 |
| KG-sent ent+sib vs Plain | rrf | SAcc | 86 | 5 | 9 | 100 | -2.0 | 0.424 | 1.000 |
| KG-sent ent+sib vs Plain | rrf | LAcc | 106 | 13 | 8 | 73 | +2.5 | 0.383 | 1.000 |
| KG-64 ent+sib vs KG-64 title | dense | SAcc | 94 | 4 | 2 | 100 | +1.0 | 0.688 | 1.000 |
| KG-64 ent+sib vs KG-64 title | dense | LAcc | 114 | 7 | 2 | 77 | +2.5 | 0.180 | 1.000 |
| KG-64 ent+sib vs KG-64 title | bm25 | SAcc | 85 | 6 | 1 | 108 | +2.5 | 0.125 | 1.000 |
| KG-64 ent+sib vs KG-64 title | bm25 | LAcc | 108 | 4 | 3 | 85 | +0.5 | 1.000 | 1.000 |
| KG-64 ent+sib vs KG-64 title | rrf | SAcc | 95 | 5 | 0 | 100 | +2.5 | 0.062 | 1.000 |
| KG-64 ent+sib vs KG-64 title | rrf | LAcc | 110 | 9 | 2 | 79 | +3.5 | 0.065 | 1.000 |
| KG-sent ent+sib vs KG-sent title | dense | SAcc | 89 | 4 | 6 | 101 | -1.0 | 0.754 | 1.000 |
| KG-sent ent+sib vs KG-sent title | dense | LAcc | 110 | 4 | 7 | 79 | -1.5 | 0.549 | 1.000 |
| KG-sent ent+sib vs KG-sent title | bm25 | SAcc | 83 | 10 | 3 | 104 | +3.5 | 0.092 | 1.000 |
| KG-sent ent+sib vs KG-sent title | bm25 | LAcc | 107 | 10 | 5 | 78 | +2.5 | 0.302 | 1.000 |
| KG-sent ent+sib vs KG-sent title | rrf | SAcc | 87 | 4 | 7 | 102 | -1.5 | 0.549 | 1.000 |
| KG-sent ent+sib vs KG-sent title | rrf | LAcc | 110 | 9 | 3 | 78 | +3.0 | 0.146 | 1.000 |
| KG-sent ent+sib vs KG-64 ent+sib | dense | SAcc | 90 | 3 | 8 | 99 | -2.5 | 0.227 | 1.000 |
| KG-sent ent+sib vs KG-64 ent+sib | dense | LAcc | 110 | 4 | 11 | 75 | -3.5 | 0.118 | 1.000 |
| KG-sent ent+sib vs KG-64 ent+sib | bm25 | SAcc | 87 | 6 | 4 | 103 | +1.0 | 0.754 | 1.000 |
| KG-sent ent+sib vs KG-64 ent+sib | bm25 | LAcc | 108 | 9 | 4 | 79 | +2.5 | 0.267 | 1.000 |
| KG-sent ent+sib vs KG-64 ent+sib | rrf | SAcc | 90 | 1 | 10 | 99 | -4.5 | 0.012 * | 0.797 |
| KG-sent ent+sib vs KG-64 ent+sib | rrf | LAcc | 113 | 6 | 6 | 75 | +0.0 | 1.000 | 1.000 |

`*` marks p < 0.05 before correction.

## 3. Oracle: dense OR BM25

This is the share of the 200 questions answered correctly by at least one of the dense and BM25 runs in the same mode.

| Mode | Metric | dense | bm25 | rrf | dense ∨ bm25 | dense ∨ bm25 ∨ rrf |
|---|---|---|---|---|---|---|
| Plain RAG | SAcc | 0.490 | 0.460 | 0.475 | 0.500 | 0.500 |
| Plain RAG | LAcc | 0.595 | 0.555 | 0.570 | 0.615 | 0.615 |
| KG2RAG, KG-64, title expansion | SAcc | 0.480 | 0.430 | 0.475 | 0.505 | 0.510 |
| KG2RAG, KG-64, title expansion | LAcc | 0.580 | 0.555 | 0.560 | 0.605 | 0.610 |
| KG2RAG, KG-sent, title expansion | SAcc | 0.475 | 0.430 | 0.470 | 0.500 | 0.505 |
| KG2RAG, KG-sent, title expansion | LAcc | 0.585 | 0.560 | 0.565 | 0.605 | 0.610 |
| KG2RAG, KG-64, entity+siblings | SAcc | 0.490 | 0.455 | 0.500 | 0.500 | 0.510 |
| KG2RAG, KG-64, entity+siblings | LAcc | 0.605 | 0.560 | 0.595 | 0.625 | 0.645 |
| KG2RAG, KG-sent, entity+siblings | SAcc | 0.465 | 0.465 | 0.455 | 0.495 | 0.505 |
| KG2RAG, KG-sent, entity+siblings | LAcc | 0.570 | 0.585 | 0.595 | 0.610 | 0.625 |

## 4. Seed diagnosis

Seeds are the same in all 5 modes for each retriever (checked: 200/200 identical seed lists), so these are retriever properties. Here a gold document is an answer-bearing BioASQ document, defined as in `evaluate.py`. 145 of the 200 questions have one.

- Hit@10: dense 141/145 (0.972), bm25 130/145 (0.897), rrf 139/145 (0.959).
- **Union Hit@10 (dense top-10 ∪ bm25 top-10): 142/145 = 0.979.**
- Questions where only BM25 gets a gold document into the top 10: **1**. Where only dense does: 12. Neither: 3.
  On these 1 BM25-only question(s), the BM25 runs got (SAcc/LAcc correct counts): Plain 0/1, KG-64 title 0/0, KG-sent title 0/0, KG-64 ent+sib 0/0, KG-sent ent+sib 0/0.

**Gold seeds per question and answer correctness.** The count is the number of answer-bearing documents among the (up to 10) seed documents. Each cell is SAcc / LAcc for the questions in that bin.

*dense*

| Gold seeds | n | Plain | KG-64 title | KG-sent title | KG-64 ent+sib | KG-sent ent+sib |
|---|---|---|---|---|---|---|
| no gold doc | 55 | 0.02 / 0.09 | 0.02 / 0.09 | 0.02 / 0.09 | 0.02 / 0.11 | 0.00 / 0.07 |
| 0 | 4 | 0.25 / 0.25 | 0.25 / 0.25 | 0.25 / 0.25 | 0.00 / 0.50 | 0.25 / 0.50 |
| 1 | 61 | 0.61 / 0.67 | 0.61 / 0.67 | 0.57 / 0.66 | 0.61 / 0.67 | 0.59 / 0.67 |
| 2 | 19 | 0.53 / 0.84 | 0.63 / 0.74 | 0.63 / 0.79 | 0.58 / 0.79 | 0.58 / 0.68 |
| 3 | 13 | 0.46 / 0.85 | 0.38 / 0.77 | 0.46 / 0.77 | 0.46 / 0.77 | 0.38 / 0.85 |
| 4+ | 48 | 0.90 / 0.94 | 0.83 / 0.94 | 0.83 / 0.96 | 0.90 / 0.98 | 0.83 / 0.90 |

Mean gold seeds per question (145 questions): 3.05, median 2.

*bm25*

| Gold seeds | n | Plain | KG-64 title | KG-sent title | KG-64 ent+sib | KG-sent ent+sib |
|---|---|---|---|---|---|---|
| no gold doc | 55 | 0.00 / 0.05 | 0.00 / 0.07 | 0.02 / 0.07 | 0.02 / 0.07 | 0.02 / 0.09 |
| 0 | 15 | 0.07 / 0.13 | 0.07 / 0.20 | 0.07 / 0.20 | 0.13 / 0.33 | 0.13 / 0.40 |
| 1 | 64 | 0.66 / 0.77 | 0.58 / 0.73 | 0.56 / 0.72 | 0.61 / 0.70 | 0.64 / 0.72 |
| 2 | 16 | 0.44 / 0.69 | 0.44 / 0.75 | 0.38 / 0.75 | 0.50 / 0.81 | 0.50 / 0.81 |
| 3 | 15 | 0.73 / 0.80 | 0.73 / 0.80 | 0.73 / 0.87 | 0.73 / 0.80 | 0.73 / 0.87 |
| 4+ | 35 | 0.89 / 0.97 | 0.86 / 0.94 | 0.89 / 0.97 | 0.86 / 0.94 | 0.86 / 0.97 |

Mean gold seeds per question (145 questions): 2.38, median 1.

*rrf*

| Gold seeds | n | Plain | KG-64 title | KG-sent title | KG-64 ent+sib | KG-sent ent+sib |
|---|---|---|---|---|---|---|
| no gold doc | 55 | 0.00 / 0.07 | 0.02 / 0.07 | 0.02 / 0.07 | 0.02 / 0.05 | 0.02 / 0.09 |
| 0 | 6 | 0.00 / 0.17 | 0.00 / 0.00 | 0.00 / 0.17 | 0.00 / 0.33 | 0.00 / 0.50 |
| 1 | 64 | 0.58 / 0.69 | 0.61 / 0.69 | 0.59 / 0.69 | 0.62 / 0.70 | 0.55 / 0.69 |
| 2 | 19 | 0.53 / 0.74 | 0.47 / 0.74 | 0.47 / 0.68 | 0.58 / 0.79 | 0.58 / 0.74 |
| 3 | 11 | 0.64 / 0.73 | 0.64 / 0.73 | 0.64 / 0.82 | 0.64 / 0.91 | 0.55 / 0.91 |
| 4+ | 45 | 0.91 / 0.96 | 0.87 / 0.93 | 0.87 / 0.93 | 0.91 / 0.98 | 0.84 / 0.96 |

Mean gold seeds per question (145 questions): 2.77, median 2.

**Does the KG change the context the LLM sees?** The table gives the share of the 200 questions whose final supporting-chunk set is identical between two modes.

| Retriever | ctx Plain = KG-64 title | ctx Plain = KG-sent title | ctx KG-64 title = KG-sent title | ctx Plain = KG-64 ent+sib | ctx Plain = KG-sent ent+sib | ctx KG-64 title = KG-64 ent+sib | ctx KG-sent title = KG-sent ent+sib |
|---|---|---|---|---|---|---|---|
| dense | 0.61 | 0.57 | 0.64 | 0.45 | 0.09 | 0.56 | 0.14 |
| bm25 | 0.61 | 0.61 | 0.68 | 0.33 | 0.04 | 0.42 | 0.06 |
| rrf | 0.60 | 0.61 | 0.64 | 0.39 | 0.10 | 0.49 | 0.12 |

Mean supporting chunks per question (dense): Plain 10.00, KG-64 title 9.61, KG-sent title 9.54, KG-64 ent+sib 9.77, KG-sent ent+sib 9.53.

**Gold chunks in the final context.** This is the mean number of BioASQ gold snippet chunks among the supporting chunks passed to the LLM, and their share of that context.

| Retriever | Plain | KG-64 title | KG-sent title | KG-64 ent+sib | KG-sent ent+sib |
|---|---|---|---|---|---|
| dense | 6.67 (67%) | 6.32 (66%) | 6.25 (65%) | 6.46 (66%) | 6.00 (63%) |
| bm25 | 4.98 (50%) | 4.88 (50%) | 4.76 (50%) | 5.76 (59%) | 5.09 (54%) |
| rrf | 6.05 (61%) | 5.88 (61%) | 5.74 (60%) | 6.26 (64%) | 5.71 (60%) |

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

## 6. KG-expansion statistics (no LLM)

These figures come from re-running seed retrieval and then each expansion mode, before the graph filter and reranker. "Gold" is a BioASQ snippet chunk; "answer-bearing" is a gold chunk whose text contains an exact answer. Recall is the mean over questions of the share of the pool's gold (or answer-bearing) chunks in the set.

Seed doc lists re-derived vs saved dev_plain_*.json: 600/600 identical.

| KG | Retriever | Mode | Added / q (mean, median) | q with ≥1 added | Gold share of added | Answer-bearing share of added | Candidate set / q | Gold recall: seeds → cand | Answer-bearing recall: seeds → cand |
|---|---|---|---|---|---|---|---|---|---|
| KG-64 | dense | title | 0.4, 0 | 19% | 100.0% | 45.8% | 10.4 | 0.783 → 0.801 | 0.756 → 0.776 (n=145) |
| KG-64 | dense | entity | 2.9, 0 | 46% | 96.2% | 44.4% | 12.9 | 0.783 → 0.892 | 0.756 → 0.878 (n=145) |
| KG-64 | dense | entity+siblings | 3.0, 0 | 46% | 96.3% | 44.2% | 13.0 | 0.783 → 0.898 | 0.756 → 0.882 (n=145) |
| KG-64 | bm25 | title | 0.3, 0 | 17% | 100.0% | 48.4% | 10.3 | 0.612 → 0.645 | 0.603 → 0.632 (n=145) |
| KG-64 | bm25 | entity | 3.4, 1 | 60% | 96.6% | 43.0% | 13.4 | 0.612 → 0.777 | 0.603 → 0.783 (n=145) |
| KG-64 | bm25 | entity+siblings | 3.6, 1 | 62% | 96.8% | 43.3% | 13.6 | 0.612 → 0.799 | 0.603 → 0.803 (n=145) |
| KG-64 | rrf | title | 0.4, 0 | 24% | 100.0% | 37.6% | 10.4 | 0.726 → 0.753 | 0.714 → 0.736 (n=145) |
| KG-64 | rrf | entity | 3.3, 1 | 53% | 96.8% | 41.8% | 13.3 | 0.726 → 0.860 | 0.714 → 0.849 (n=145) |
| KG-64 | rrf | entity+siblings | 3.4, 1 | 56% | 96.9% | 41.4% | 13.4 | 0.726 → 0.873 | 0.714 → 0.861 (n=145) |
| KG-sent | dense | title | 0.4, 0 | 19% | 100.0% | 45.8% | 10.4 | 0.783 → 0.801 | 0.756 → 0.776 (n=145) |
| KG-sent | dense | entity | 4.7, 3 | 90% | 61.3% | 29.6% | 14.7 | 0.783 → 0.894 | 0.756 → 0.885 (n=145) |
| KG-sent | dense | entity+siblings | 4.8, 3 | 90% | 62.4% | 30.0% | 14.8 | 0.783 → 0.902 | 0.756 → 0.896 (n=145) |
| KG-sent | bm25 | title | 0.3, 0 | 17% | 100.0% | 48.4% | 10.3 | 0.612 → 0.645 | 0.603 → 0.632 (n=145) |
| KG-sent | bm25 | entity | 6.2, 4 | 96% | 59.3% | 28.3% | 16.1 | 0.612 → 0.795 | 0.603 → 0.803 (n=145) |
| KG-sent | bm25 | entity+siblings | 6.3, 4 | 96% | 60.0% | 28.4% | 16.3 | 0.612 → 0.811 | 0.603 → 0.813 (n=145) |
| KG-sent | rrf | title | 0.4, 0 | 24% | 100.0% | 37.6% | 10.4 | 0.726 → 0.753 | 0.714 → 0.736 (n=145) |
| KG-sent | rrf | entity | 5.5, 4 | 90% | 61.4% | 29.2% | 15.5 | 0.726 → 0.872 | 0.714 → 0.872 (n=145) |
| KG-sent | rrf | entity+siblings | 5.7, 4 | 91% | 62.4% | 29.1% | 15.7 | 0.726 → 0.885 | 0.714 → 0.882 (n=145) |

GraphFilter raw-string links vs normalised links, over the entity+siblings candidate sets (chunk pairs sharing ≥1 entity):

| KG | Retriever | Pairs linked (normalised) | Pairs linked (raw) | Missed by raw | Missed share | Questions with ≥1 missed pair |
|---|---|---|---|---|---|---|
| KG-64 | dense | 7,544 | 5,712 | 1,832 | 24.3% | 95/200 |
| KG-64 | bm25 | 6,438 | 5,016 | 1,422 | 22.1% | 88/200 |
| KG-64 | rrf | 7,723 | 5,864 | 1,860 | 24.1% | 94/200 |
| KG-sent | dense | 9,964 | 7,898 | 2,066 | 20.7% | 151/200 |
| KG-sent | bm25 | 10,110 | 8,186 | 1,924 | 19.0% | 160/200 |
| KG-sent | rrf | 10,506 | 8,428 | 2,078 | 19.8% | 154/200 |

The second table compares how `GraphFilterPostProcessor` links chunks with a normalised version. The filter links chunks through exact stripped strings. With normalisation only (no stop-entity or hub filtering), about 20–24% more chunk pairs would be linked. These are direct pair links; the filter groups chunks into connected components, so some missed pairs may still connect indirectly. The filter was left unchanged.


## 7. fuse_rerank seed retriever (dev experiment)

fuse_rerank seeds are the dense top-10 ∪ BM25 top-10, re-scored by bge-reranker-large and cut to the top 10 (scores sigmoid-normalised). It was run in two modes only: Plain RAG and KG-64 entity+siblings.

| Mode | Retriever | SAcc | LAcc | MRR | ROUGE-2 F1 (n) | Hit@10 | Seed MRR | Gold chunks in final context |
|---|---|---|---|---|---|---|---|---|
| Plain RAG | dense | 0.490 | 0.595 | 0.531 | 0.255 (170) | 0.972 | 0.772 | 6.67 (67%) |
| Plain RAG | bm25 | 0.460 | 0.555 | 0.498 | 0.230 (179) | 0.897 | 0.670 | 4.98 (50%) |
| Plain RAG | rrf | 0.475 | 0.570 | 0.509 | 0.241 (173) | 0.959 | 0.770 | 6.05 (61%) |
| Plain RAG | fuse_rerank | 0.480 | 0.585 | 0.519 | 0.243 (167) | 0.972 | 0.791 | 6.62 (66%) |
| KG2RAG, KG-64, entity+siblings | dense | 0.490 | 0.605 | 0.530 | 0.253 (165) | 0.972 | 0.772 | 6.46 (66%) |
| KG2RAG, KG-64, entity+siblings | bm25 | 0.455 | 0.560 | 0.495 | 0.249 (176) | 0.897 | 0.670 | 5.76 (59%) |
| KG2RAG, KG-64, entity+siblings | rrf | 0.500 | 0.595 | 0.536 | 0.249 (176) | 0.959 | 0.770 | 6.26 (64%) |
| KG2RAG, KG-64, entity+siblings | fuse_rerank | 0.475 | 0.620 | 0.528 | 0.241 (163) | 0.972 | 0.791 | 6.43 (66%) |

McNemar exact tests, A = fuse_rerank. Holm is given over these 8 pre-declared tests, and over all 76 tests (the 68 of section 2 plus these).

| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm, 8) | p (Holm, all) |
|---|---|---|---|---|---|---|---|---|---|---|
| fuse_rerank vs dense | Plain RAG | SAcc | 94 | 2 | 4 | 100 | -1.0 | 0.688 | 1.000 | 1.000 |
| fuse_rerank vs dense | Plain RAG | LAcc | 115 | 2 | 4 | 79 | -1.0 | 0.688 | 1.000 | 1.000 |
| fuse_rerank vs rrf | Plain RAG | SAcc | 92 | 4 | 3 | 101 | +0.5 | 1.000 | 1.000 | 1.000 |
| fuse_rerank vs rrf | Plain RAG | LAcc | 111 | 6 | 3 | 80 | +1.5 | 0.508 | 1.000 | 1.000 |
| fuse_rerank vs dense | KG2RAG, KG-64, entity+siblings | SAcc | 90 | 5 | 8 | 97 | -1.5 | 0.581 | 1.000 | 1.000 |
| fuse_rerank vs dense | KG2RAG, KG-64, entity+siblings | LAcc | 115 | 9 | 6 | 70 | +1.5 | 0.607 | 1.000 | 1.000 |
| fuse_rerank vs rrf | KG2RAG, KG-64, entity+siblings | SAcc | 91 | 4 | 9 | 96 | -2.5 | 0.267 | 1.000 | 1.000 |
| fuse_rerank vs rrf | KG2RAG, KG-64, entity+siblings | LAcc | 114 | 10 | 5 | 71 | +2.5 | 0.302 | 1.000 | 1.000 |

| Mode | ctx fuse_rerank = dense | ctx fuse_rerank = rrf | ctx fuse_rerank = bm25 |
|---|---|---|---|
| Plain RAG | 0.15 | 0.03 | 0.01 |
| KG2RAG, KG-64, entity+siblings | 0.20 | 0.12 | 0.04 |

**Pre-declared rule** (higher dev SAcc in KG-64 entity+siblings; tie → LAcc; tie → keep rrf): rrf 0.500 / 0.595, fuse_rerank 0.475 / 0.620 (SAcc / LAcc). Winner: **rrf**, decided by SAcc.

**Seed level and score scale (no LLM, `tools/fuse_stage1.py`, `tools/fuse_attr.py`).** The union holds 14.4 chunks on average (10–19). Compared with dense alone, fuse_rerank has a gold seed chunk dense lacks for 65 of 200 questions and an answer-bearing seed doc dense lacks for 31 of 145, but Hit@10 changes for only 2 questions (1 rescued, 1 lost), so it mostly swaps gold chunks. Gold seed chunks per question: dense 6.67, BM25 4.98, RRF 6.05, fuse_rerank 6.62.

Seed scores matter only in KG mode: expansion averages them to pick "highly related" docs and score added chunks, and GraphFilter uses them as edge weights in a maximum spanning tree that also contains fixed 0.0-weight query co-occurrence edges. Raw reranker logits are negative for 59% of fuse_rerank seeds, which every other retriever's scores never are. With raw logits instead of sigmoid, the final KG-64 entity+siblings context differed for 10 of 200 questions: 4 from the sign (query edges beating negative weights) and 6 from sigmoid's nonlinearity in the averaging; 1 question's sibling set also differed. (Re-running from the committed tools, which recover logits from the sigmoid scores, reproduces these counts; one of the 6 then comes out identical at float precision.) The runs use sigmoid scores (FlagReranker `normalize=True`, commit `766c5a0`), which leave the seed order unchanged (200/200).

## 8. Setting B: hard distractors

Same 200 dev questions and gold snippets; only the 15 distractors per question change, from random rag-mini passages (Setting A, `distractors_15.json`) to mined hard negatives (Setting B, `distractors_hard15.json`: BM25 + mxbai, leakage-filtered). The method is frozen. Setting A columns are the KG-64 entity+siblings and plain runs of section 1.

| Mode | Retriever | SAcc A | SAcc B | Δ | LAcc A | LAcc B | Δ | Hit@10 A | Hit@10 B | Seed MRR A | Seed MRR B | Gold chunks in context A | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KG2RAG, KG-64, entity+siblings | dense | 0.490 | 0.475 | -1.5 | 0.605 | 0.585 | -2.0 | 0.972 | 0.931 | 0.772 | 0.717 | 6.46 | 5.89 |
| KG2RAG, KG-64, entity+siblings | bm25 | 0.455 | 0.455 | +0.0 | 0.560 | 0.585 | +2.5 | 0.897 | 0.772 | 0.670 | 0.434 | 5.76 | 4.11 |
| KG2RAG, KG-64, entity+siblings | rrf | 0.500 | 0.445 | -5.5 | 0.595 | 0.570 | -2.5 | 0.959 | 0.869 | 0.770 | 0.717 | 6.26 | 5.60 |
| Plain RAG | dense | 0.490 | 0.480 | -1.0 | 0.595 | 0.570 | -2.5 | 0.972 | 0.931 | 0.772 | 0.717 | 6.67 | 5.88 |
| Plain RAG | bm25 | 0.460 | 0.445 | -1.5 | 0.555 | 0.550 | -0.5 | 0.897 | 0.772 | 0.670 | 0.434 | 4.98 | 2.67 |
| Plain RAG | rrf | 0.475 | 0.440 | -3.5 | 0.570 | 0.545 | -2.5 | 0.959 | 0.869 | 0.770 | 0.717 | 6.05 | 5.03 |

Hit@10 and seed MRR are over the 145 questions with an answer-bearing doc; seeds are identical across the two modes of a setting (checked), so they are per retriever. Δ is B − A in accuracy points.

McNemar exact tests in Setting B, A = RRF, B = dense. Holm over these 4 tests.

| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| RRF vs dense | KG2RAG, KG-64, entity+siblings (B) | SAcc | 88 | 1 | 7 | 104 | -3.0 | 0.070 | 0.211 |
| RRF vs dense | KG2RAG, KG-64, entity+siblings (B) | LAcc | 109 | 5 | 8 | 78 | -1.5 | 0.581 | 0.581 |
| RRF vs dense | Plain RAG (B) | SAcc | 87 | 1 | 9 | 103 | -4.0 | 0.021 * | 0.086 |
| RRF vs dense | Plain RAG (B) | LAcc | 107 | 2 | 7 | 84 | -2.5 | 0.180 | 0.359 |

Setting B vs Setting A per configuration (paired by question), A = Setting B, B = Setting A. Holm over these 12 tests.

| Comparison | Within | Metric | Both right | A only | B only | Both wrong | Δ (A−B) | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| Setting B vs A | KG2RAG, KG-64, entity+siblings, dense | SAcc | 94 | 1 | 4 | 101 | -1.5 | 0.375 | 1.000 |
| Setting B vs A | KG2RAG, KG-64, entity+siblings, dense | LAcc | 114 | 3 | 7 | 76 | -2.0 | 0.344 | 1.000 |
| Setting B vs A | KG2RAG, KG-64, entity+siblings, bm25 | SAcc | 80 | 11 | 11 | 98 | +0.0 | 1.000 | 1.000 |
| Setting B vs A | KG2RAG, KG-64, entity+siblings, bm25 | LAcc | 102 | 15 | 10 | 73 | +2.5 | 0.424 | 1.000 |
| Setting B vs A | KG2RAG, KG-64, entity+siblings, rrf | SAcc | 89 | 0 | 11 | 100 | -5.5 | 0.001 * | 0.012 |
| Setting B vs A | KG2RAG, KG-64, entity+siblings, rrf | LAcc | 107 | 7 | 12 | 74 | -2.5 | 0.359 | 1.000 |
| Setting B vs A | Plain RAG, dense | SAcc | 93 | 3 | 5 | 99 | -1.0 | 0.727 | 1.000 |
| Setting B vs A | Plain RAG, dense | LAcc | 110 | 4 | 9 | 77 | -2.5 | 0.267 | 1.000 |
| Setting B vs A | Plain RAG, bm25 | SAcc | 79 | 10 | 13 | 98 | -1.5 | 0.678 | 1.000 |
| Setting B vs A | Plain RAG, bm25 | LAcc | 99 | 11 | 12 | 78 | -0.5 | 1.000 | 1.000 |
| Setting B vs A | Plain RAG, rrf | SAcc | 88 | 0 | 7 | 105 | -3.5 | 0.016 * | 0.172 |
| Setting B vs A | Plain RAG, rrf | LAcc | 103 | 6 | 11 | 80 | -2.5 | 0.332 | 1.000 |

### Notes on section 5

- **Truncation heuristic.** A tail entity counts as truncated when it occurs in its passage only as a mid-word prefix (plural -s/-es excluded). The 64-cap extractor had no `endswith(">")` check, so a triplet cut off by the token cap kept its tail minus the final character. KG-64 shows exactly one such tail in each of 567 passages, which fits one cut-off triplet per response. KG-sent's 28 is the heuristic's false-positive floor.
- **Graph statistics.** These cover the whole pool. KG2RAG's graph filter only sees the nodes left after expansion (seeds plus additions), so they describe what is available, not what the filter actually used.
- **Component counts.** More entity-graph components with KG-sent (34.7 → 137.9) just reflect many more distinct entities. In the passage graph the components fell (17.8 → 8.5), because more passages, mostly distractors, now share an entity.

