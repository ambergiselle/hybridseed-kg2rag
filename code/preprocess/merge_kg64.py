"""Merge the KG-64 folders into one file, data/bioasq/kgs/kg64.json, plus kg64_sources.json (the folders are only read).

    python code/preprocess/merge_kg64.py [--kg_dirs DIR ...] [--out data/bioasq/kgs/kg64.json]

Default folders: corpus.KG_MERGE_DIRS = the six KG_DIRS of the thesis run and, last, extract_subkgs_open_bm25s_dev5
(the 5-question dev dry run). kg64_sources.json = {doc_key: {record key: source folder name}} (provenance, so a pool
KG rebuilt from the merged file names the same source folders as one rebuilt from the folders).

Each folder holds one file per doc_key, <doc_key>.json = {record key: triplets}. The merged file is
{doc_key: {record key: triplets}} with every record of every folder. When a (doc_key, record key) pair is in several
folders, the record of the first folder in --kg_dirs order is kept (the order KGStore reads).
Gold snippets can be keyed by the md5 of their raw or of their stripped text (corpus.raw_keys); KGStore takes the
first folder holding any of these alias keys, so a later folder's record under another alias of a passage that an
earlier folder already holds is left out too (it can never be read). Lookups through kg64.json therefore return
exactly what the folders return.
Empty [] records (passages without triplets) are kept. doc_keys are sorted; record keys keep the order of their file.
The output is never overwritten. Prints the records per folder, the duplicates resolved and the totals.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import corpus as C  # noqa: E402


def aliases(questions):
    """record key -> the set of keys of the same gold passage (raw and stripped snippet md5s)."""
    out = {}
    for s, raws in C.raw_keys(questions).items():
        group = set(raws) | {s}
        for k in group:
            out.setdefault(k, set()).update(group)
    return out


def merge(dirs, questions=(), log=print):
    """(merged {doc_key: {record key: triplets}}, sources {doc_key: {record key: folder name}}, per-folder stats)."""
    alias = aliases(questions)
    merged, sources, origin, stats = {}, {}, {}, []  # origin[(doc_key, key)] = index of the folder the record came from
    for i, d in enumerate(dirs):
        files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
        n = dict(folder=os.path.basename(d), files=len(files), records=0, kept=0, duplicates=0, differing=0,
                 aliased=0)
        for f in files:
            with open(os.path.join(d, f)) as fh:
                recs = json.load(fh)
            doc_key = f[: -len(".json")]
            doc = merged.setdefault(doc_key, {})
            for k, v in recs.items():
                n["records"] += 1
                if k in doc:
                    n["duplicates"] += 1
                    n["differing"] += doc[k] != v
                elif any(origin.get((doc_key, a), i) < i for a in alias.get(k, ())):
                    n["aliased"] += 1  # an earlier folder holds this passage under another key
                else:
                    doc[k] = v
                    origin[(doc_key, k)] = i
                    sources.setdefault(doc_key, {})[k] = os.path.basename(d)
                    n["kept"] += 1
        stats.append(n)
        log(f"{n['folder']:28s} {n['files']:6,d} files {n['records']:7,d} records: {n['kept']:7,d} kept, "
            f"{n['duplicates']:6,d} duplicates of an earlier folder ({n['differing']:,d} with different triplets), "
            f"{n['aliased']:,d} under another key of a passage an earlier folder holds")
    order = sorted(merged)
    return {k: merged[k] for k in order}, {k: sources[k] for k in order if k in sources}, stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kg_dirs", nargs="*", default=C.KG_MERGE_DIRS, help="KG-64 folders, in precedence order")
    p.add_argument("--out", default=C.KG64)
    a = p.parse_args()

    missing = [d for d in a.kg_dirs if not os.path.isdir(d)]
    if missing:
        sys.exit(f"missing KG folders: {missing}")
    for out in (a.out, C.sources_path(a.out)):
        if os.path.exists(out):
            sys.exit(f"{out} exists; refusing to overwrite")
    merged, sources, stats = merge(a.kg_dirs, C.load_questions("dev") + C.load_questions("test"))
    n_rec = sum(len(v) for v in merged.values())
    n_empty = sum(1 for v in merged.values() for t in v.values() if not t)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "x") as f:
        json.dump(merged, f)
    with open(C.sources_path(a.out), "x") as f:
        json.dump(sources, f)
    print(f"total: {len(merged):,} doc_keys, {n_rec:,} records ({n_empty:,} empty), "
          f"{sum(s['duplicates'] + s['aliased'] for s in stats):,} duplicates resolved; wrote {a.out} ({os.path.getsize(a.out):,} bytes) and {C.sources_path(a.out)} ({os.path.getsize(C.sources_path(a.out)):,} bytes)")


if __name__ == "__main__":
    main()
