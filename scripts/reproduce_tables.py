"""Regenerate the Chapter 5 tables (Tables 5.1, 5.2, 5.3) and the statistics from the stored test_open_bm25s outputs.

CPU only, no GPU and no vLLM; a few seconds. Reads (paths from code/corpus.py, root = KG2RAG_ROOT or this checkout):
  output/bioasq/test_open_bm25s/   <run>_h0.json (answers of the 7 configurations), seeds.json, latency.json, timing.json
  data/bioasq/test_1400.json       questions and gold answers (build with code/preprocess/make_splits.py)
  output/bioasq/test_open/labels_test.json, output/bioasq/open/corpus.jsonl, output/bioasq/embedders/answers/cost.json

    python scripts/reproduce_tables.py            # print the tables and statistics
    python scripts/reproduce_tables.py --check    # also check every line against the committed report and stats file

--check compares the regenerated blocks line by line with output/bioasq/test_open_bm25s/test_open_bm25s.md and
test_open_bm25s_internal_stats.md (the copies committed with the results) and exits 1 on any difference.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

import corpus as C  # noqa: E402
from scoring import block_in, score_runs, stats_lines, table_lines  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", default=f"{C.OUT}/test_open_bm25s")
    p.add_argument("--report", default=os.path.join(HERE, "..", "output", "bioasq", "test_open_bm25s", "test_open_bm25s.md"))
    p.add_argument("--stats", default=os.path.join(HERE, "..", "output", "bioasq", "test_open_bm25s", "test_open_bm25s_internal_stats.md"))
    p.add_argument("--check", action="store_true", help="compare with the committed report and stats file")
    a = p.parse_args()

    questions = C.load_questions("test")
    ids = [c["id"] for c in C.load_corpus()]
    sc = score_runs(a.run_dir, questions, C.load_labels("test"), ids)
    LAT = json.load(open(f"{a.run_dir}/latency.json"))
    TIM = json.load(open(f"{a.run_dir}/timing.json"))
    COST = json.load(open(C.COST))
    T = table_lines(sc, LAT, TIM, COST)
    S, P = stats_lines(sc)
    print("\n".join(T + ["", "## Statistics (strict SAcc, McNemar exact two-sided, TOST ±3 points)", ""] + S
                    + ["", "### Post-hoc exploratory (not pre-declared)", ""] + P))
    print(f"\nn: SAcc/LAcc {len(sc['qids'])}, ROUGE-2 {len(sc['common'])}, Hit/MRR {len(sc['lab'])}")
    if not a.check:
        return
    rep, st = open(a.report).read(), open(a.stats).read()
    # split the regenerated output into the blocks that appear verbatim in the committed files
    blocks = {
        "metrics line": ([T[0]], rep),
        "Table 5.1": (T[2:T.index("", 4)], rep),  # heading, blank, header, separator, 5 rows
        "cost note": ([l for l in T if l.startswith("Cost columns:")], rep),
        "Table 5.2": (T[T.index("### Table 5.2 — dense encoders (dense only)"):T.index("### Table 5.3 — dense only vs + BM25 (bm25s) RRF, per encoder") - 1], rep),
        "Table 5.3": (T[T.index("### Table 5.3 — dense only vs + BM25 (bm25s) RRF, per encoder"):], rep),
        "primary": (S[:S.index("### Secondary: 7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only") - 1], st),
        "secondary": (S[S.index("### Secondary: 7. MiniLM + BM25 (bm25s) RRF vs 6. MiniLM dense only"):S.index("### Exploratory (not corrected for multiplicity)") - 1], st),
        "exploratory": (S[S.index("### Exploratory (not corrected for multiplicity)"):], st),
        "post-hoc": (P, st),
    }
    bad = [k for k, (b, text) in blocks.items() if not block_in(b, text)]
    for k, (b, _) in blocks.items():
        print(f"check {k:12s} ({len(b):2d} lines): {'MISMATCH' if k in bad else 'identical'}")
    if bad:
        sys.exit(f"differs from the committed files: {bad}")
    print("all regenerated tables and statistics are identical to the committed report and stats file")


if __name__ == "__main__":
    main()
