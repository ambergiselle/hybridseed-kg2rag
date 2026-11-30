# Internal statistics — test_open_bm25s (not for the thesis tables)

Pre-declared (2026-11-29, before scoring): strict SAcc over the 1,400 test questions; McNemar exact, two-sided; TOST paired t-tests, α = 0.05.

- **Primary:** 7. MiniLM + BM25 (bm25s) RRF vs 2. mxbai dense only — TOST equivalence, margin ±3 points, and McNemar.
- **Secondary:** 7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only — McNemar.
- **Exploratory** (not corrected for multiplicity): 7 vs 1 (BM25 only); 3 vs 2 (mxbai + BM25 vs mxbai dense); 5 vs 4 (MedCPT + BM25 vs MedCPT dense); old (test_open7) vs new for configurations 2, 4, 6, 7 (McNemar, identical answers).

## Results (scoring commit `69f271b`; answers at `69f271b`; strict SAcc over 1400 questions; McNemar exact, two-sided)

### Primary: 7. MiniLM + BM25 (bm25s) RRF vs 2. mxbai dense only

TOST equivalence, margin ±3 points strict SAcc (paired per-question differences, two one-sided paired t-tests, α = 0.05):

- mean difference +0.43 points, SE 0.71; 90% CI [-0.74, +1.59] points
- p (H0: Δ ≤ −3) = 0.0000; p (H0: Δ ≥ +3) = 0.0001; TOST p = 0.0001 → equivalent within ±3 points

| Comparison | Δ strict SAcc (points) | arm-only / reference-only | McNemar p |
|---|---|---|---|
| 7. MiniLM + BM25 (bm25s) RRF vs 2. mxbai dense only | +0.4 | 52 / 46 | 0.6137 |

### Secondary: 7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only

| Comparison | Δ strict SAcc (points) | arm-only / reference-only | McNemar p |
|---|---|---|---|
| 7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only | +1.4 | 56 / 36 | 0.0470 |

### Exploratory (not corrected for multiplicity)

| Comparison | Δ strict SAcc (points) | arm-only / reference-only | McNemar p |
|---|---|---|---|
| 7. MiniLM + BM25 (bm25s) RRF vs 1. BM25 only (bm25s) | +1.0 | 52 / 38 | 0.1702 |
| 3. mxbai + BM25 (bm25s) RRF vs 2. mxbai dense only | +1.0 | 52 / 38 | 0.1702 |
| 5. MedCPT + BM25 (bm25s) RRF vs 4. MedCPT dense only | +0.2 | 62 / 59 | 0.8558 |

Old (test_open7) vs new (this run) for the 4 configurations in both (same top-10 seeds; different pool):

| Configuration | Strict SAcc old → new | identical answers | new-only / old-only, McNemar p |
|---|---|---|---|
| mxbai dense only | 0.496 → 0.491 | 1016/1400 | 3 / 9, p = 0.1460 |
| MedCPT dense only | 0.494 → 0.494 | 995/1400 | 10 / 10, p = 1.0000 |
| MiniLM dense only | 0.484 → 0.481 | 1036/1400 | 4 / 8, p = 0.3877 |
| MiniLM + BM25 (bm25s) RRF | 0.499 → 0.496 | 972/1400 | 3 / 8, p = 0.2266 |

