"""Check the merged KG-64 file against a stored pool KG and, if the KG folders are present, against the folders.

    python scripts/check_kg64.py                                              # the thesis test run
    python scripts/check_kg64.py --run_dir output/bioasq/test_open_bm25s/dryrun_dev5 --kg_only

1. Rebuilds <run_dir>/open_kg.json from <run_dir>/seeds.json with KGStore reading only the merged file(s) (default
   corpus.KG_SOURCES = data/bioasq/kgs/kg64.json + kg64_sources.json), using the stored meta, and compares it with the
   stored file: the kg part, the per-passage status and the whole file byte for byte (--kg_only: the kg part only;
   the dev dry run's status names extract_subkgs_open_bm25s_dev5 for ragmini_24150202, which the later test run
   extracted again, with the same triplets, into extract_subkgs_open_bm25s, first in precedence).
2. If the folders of corpus.KG_MERGE_DIRS exist: every corpus passage must get the same triplets and source folder from
   the merged file as from the folders.
Reads only; writes nothing. Exit status 1 if a check fails.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

import corpus as C  # noqa: E402


def rebuild(run_dir, store, by_id):
    """(stored text, rebuilt text, stored dict, rebuilt kg, rebuilt status)."""
    with open(f"{run_dir}/open_kg.json") as f:
        raw = f.read()
    stored = json.loads(raw)
    with open(f"{run_dir}/seeds.json") as f:
        pools = json.load(f)["pools"]
    uniq = [by_id[c] for c in sorted({c for p in pools.values() for c in p})]
    kg, missing = store.pool_kg(uniq)
    if missing:
        sys.exit(f"CHECK FAILED: {len(missing)} pool passages have no KG record: {missing[:5]}")
    status = {cid: store.status(by_id[cid])[0] for cid in stored.get("status", {})}
    out = dict(meta=stored["meta"], kg=kg)
    if "status" in stored:
        out["status"] = status
    return raw, json.dumps(out), stored, kg, status


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", default=f"{C.OUT}/test_open_bm25s")
    p.add_argument("--sources", nargs="*", default=C.KG_SOURCES, help="merged KG file(s) read in order")
    p.add_argument("--kg_only", action="store_true", help="require only the kg part to be identical")
    p.add_argument("--folders", nargs="*", default=C.KG_MERGE_DIRS, help="KG folders the merged file was built from")
    a = p.parse_args()

    qs = C.load_questions("dev") + C.load_questions("test")
    corpus = C.load_corpus()
    by_id = {c["id"]: c for c in corpus}
    merged = C.KGStore(a.sources, qs)
    print(f"merged sources: {[os.path.basename(d) for d in merged.dirs]}")
    ok = True

    raw, text, stored, kg, status = rebuild(a.run_dir, merged, by_id)
    same_kg = json.dumps(kg) == json.dumps(stored["kg"])
    same_status = status == stored.get("status", {})
    ok &= same_kg and (a.kg_only or (same_status and text == raw))
    print(f"{a.run_dir}/open_kg.json: {sum(len(v) for v in kg.values()):,} passages; kg part byte-identical: {same_kg}; "
          f"status identical: {same_status}; whole file byte-identical: {text == raw}")

    if all(os.path.isdir(d) for d in a.folders):
        folders = C.KGStore(a.folders, qs)
        diff = [c["id"] for c in corpus if folders.find(c) != merged.find(c)]
        ok &= not diff
        print(f"all {len(corpus):,} corpus passages: {sum(folders.find(c) is not None for c in corpus):,} with a record; "
              f"same triplets and source folder from the merged file as from the {len(a.folders)} folders: "
              f"{len(corpus) - len(diff):,}/{len(corpus):,} {diff[:5] if diff else ''}")
    else:
        print("KG folders not present; folder comparison skipped")

    if not ok:
        sys.exit("CHECK FAILED")
    print("CHECK OK")


if __name__ == "__main__":
    main()
