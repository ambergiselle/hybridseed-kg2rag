"""Write the Chapter 5 tables (5.1 to 5.5 and the Figure 5.1 data) from a stored open-retrieval test run.

Scoring only: CPU, no retrieval, no KG pipeline, no LLM; a few seconds. Reads (paths from code/corpus.py,
root = KG2RAG_ROOT or this checkout):
  <run_dir>/<run>_h0.json, seeds.json, latency.json, timing.json
  the test questions, the test labels, the open corpus and cost.json

    python scripts/chapter5_tables.py                      # print the tables
    python scripts/chapter5_tables.py --out tables.md      # also write them (the file must not exist yet)
    python scripts/chapter5_tables.py --check              # compare line by line with <run_dir>/chapter5_tables.md
    python scripts/chapter5_tables.py --check other.md     # ... or with another reference file

--check exits 1 on any difference. The script never overwrites a file.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

import corpus as C  # noqa: E402
import scoring as S  # noqa: E402


def tables(run_dir):
    sc = S.score_runs(run_dir, C.load_questions("test"), C.load_labels("test"), [c["id"] for c in C.load_corpus()])
    T = S.table_lines(
        sc,
        json.load(open(f"{run_dir}/latency.json")),
        json.load(open(f"{run_dir}/timing.json")),
        json.load(open(C.COST)),
    )
    table, extra = S.stats_lines(sc)
    body = T + [""] + table + [""] + extra
    body += ["", f"n: SAcc/LAcc {len(sc['qids'])}, ROUGE-2 {len(sc['common'])}, Hit/MRR {len(sc['lab'])}"]
    return "\n".join(body) + "\n"


def check(text, ref_path):
    ref = open(ref_path).read()
    new, old = text.split("\n"), ref.split("\n")
    diff = [(i + 1, o, n) for i, (o, n) in enumerate(zip(old, new)) if o != n]
    if len(new) != len(old):
        diff.append((min(len(new), len(old)) + 1, f"<{len(old)} lines>", f"<{len(new)} lines>"))
    for i, o, n in diff[:20]:
        print(f"line {i}:\n  reference:   {o}\n  regenerated: {n}")
    if diff:
        sys.exit(f"CHECK FAILED: {len(diff)} line(s) differ from {ref_path}")
    print(f"CHECK OK: all {len(old)} lines identical to {ref_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", default=f"{C.OUT}/test_open_bm25s")
    p.add_argument("--out", help="markdown file to write (must not exist)")
    p.add_argument("--check", nargs="?", const="", metavar="REF",
                   help="compare with a reference file (default <run_dir>/chapter5_tables.md)")
    a = p.parse_args()

    if a.out and os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    text = tables(a.run_dir)
    print(text, end="")
    if a.out:
        with open(a.out, "x") as f:
            f.write(text)
    if a.check is not None:
        check(text, a.check or f"{a.run_dir}/chapter5_tables.md")


if __name__ == "__main__":
    main()
