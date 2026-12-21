"""Prepare the BioASQ question files: factoid filter, dev/test ID lists, question files.

    python code/preprocess/make_splits.py --bioasq data/bioasq/training13b.json          # write missing files
    python code/preprocess/make_splits.py --bioasq data/bioasq/training13b.json --check  # verify, write nothing
    python code/preprocess/make_splits.py --factoid data/bioasq/factoid.json --check     # verify without 13b

  1. Load the input and keep the factoid questions, in file order (--bioasq: the BioASQ 13b training JSON,
     {"questions": [...]}; --factoid: a factoid.json list). Prints the question count in total and per type.
  2. ID lists (data/bioasq/dev_ids.txt, test_ids.txt), drawn once before any experiment:
       dev  = random.seed(42); random.sample(factoid, 200)   (in sample order)
       test = the other factoid questions, in file order      (1,400)
     one ID per line, each line ending in a newline. If both lists exist they are used and must equal this draw
     byte for byte (exit status 1 otherwise); if neither exists they are drawn and written. Checked with
     CPython 3.10; the draw depends on the question order of the input file.
  3. Integrity checks: unique IDs, no question in both lists, every listed ID is a factoid question, and
     dev + test = all factoid questions.
  4. Write factoid.json (indent 2), dev_200.json and test_1400.json (no indent; questions in ID-list order).
  --check runs steps 1-3 and compares all five outputs by md5 with the files on disk and with the md5 of the
  files used in the thesis, without writing anything. No file is ever overwritten.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter

DATA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "bioasq"))
SEED, N_DEV = 42, 200
ID_LISTS = ("dev_ids.txt", "test_ids.txt")

# md5 of the files used in the thesis (README, "Data")
MD5 = {
    "dev_ids.txt": "b507c6586fdf66c1f20038cc5623711d",
    "test_ids.txt": "a2135eba45b6cf2d7d9ba1724be7c3f8",
    "factoid.json": "baf92349719103ac45ad9a12e08243d6",
    "dev_200.json": "ec900b55fc49138a991ddddf78d97beb",
    "test_1400.json": "28464b74fedb3e5674db31c3e61b7875",
}


def md5(text):
    return hashlib.md5(text.encode()).hexdigest()


def load_factoid(path):
    """(all questions, factoid questions in file order) of a BioASQ training file or of factoid.json."""
    with open(path) as f:
        raw = json.load(f)
    questions = raw["questions"] if isinstance(raw, dict) else raw
    return questions, [q for q in questions if q.get("type") == "factoid"]


def draw_ids(factoid, seed=SEED, n_dev=N_DEV):
    """(dev_ids, test_ids): the seed-42 draw for dev, the rest in file order for test."""
    random.seed(seed)
    dev = [str(q["id"]) for q in random.sample(factoid, n_dev)]
    in_dev = set(dev)
    return dev, [str(q["id"]) for q in factoid if str(q["id"]) not in in_dev]


def ids_text(ids):
    return "".join(i + "\n" for i in ids)


def check_integrity(factoid, dev_ids, test_ids):
    """The checks of step 3; raises AssertionError."""
    by_id = {str(q["id"]): q for q in factoid}
    assert len(by_id) == len(factoid), "duplicate question IDs in the input"
    assert not set(dev_ids) & set(test_ids), "a question is in both dev and test"
    missing = [q for q in dev_ids + test_ids if q not in by_id]
    assert not missing, f"{len(missing)} listed questions are not factoid questions (first: {missing[:3]})"
    assert len(dev_ids) + len(test_ids) == len(factoid), "the ID lists do not cover every factoid question"
    return by_id


def outputs(factoid, dev_ids, test_ids):
    """{file name: text} of the five files, exactly as they are written."""
    by_id = {str(q["id"]): q for q in factoid}
    return {
        "dev_ids.txt": ids_text(dev_ids),
        "test_ids.txt": ids_text(test_ids),
        "factoid.json": json.dumps(factoid, indent=2),
        f"dev_{len(dev_ids)}.json": json.dumps([by_id[q] for q in dev_ids]),
        f"test_{len(test_ids)}.json": json.dumps([by_id[q] for q in test_ids]),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bioasq", help="BioASQ 13b training JSON (e.g. data/bioasq/training13b.json)")
    src.add_argument("--factoid", help="factoid.json (a list of factoid questions)")
    p.add_argument("--ids_dir", default=DATA, help="folder with dev_ids.txt and test_ids.txt")
    p.add_argument("--out_dir", default=DATA, help="folder for factoid.json, dev_200.json, test_1400.json")
    p.add_argument("--check", action="store_true", help="steps 1-3 and an md5 comparison only; writes nothing")
    a = p.parse_args(argv)

    # 1. Load and filter
    source = a.bioasq or a.factoid
    if not os.path.exists(source):
        sys.exit(f"{source} not found (BioASQ 13b training set: see README, Data)")
    questions, factoid = load_factoid(source)
    print(f"source: {source}")
    print(f"questions: {len(questions)}")
    for t, n in sorted(Counter(q.get("type") for q in questions).items(), key=lambda x: str(x[0])):
        print(f"  {t}: {n}")

    # 2. ID lists: use and verify the existing ones, or draw and write them
    dev_ids, test_ids = draw_ids(factoid)
    drawn = {"dev_ids.txt": ids_text(dev_ids), "test_ids.txt": ids_text(test_ids)}
    paths = {name: os.path.join(a.ids_dir, name) for name in ID_LISTS}
    present = [name for name in ID_LISTS if os.path.exists(paths[name])]
    if present:
        if len(present) == 1:
            sys.exit(f"only {paths[present[0]]} exists; both ID lists or neither are expected")
        for name in ID_LISTS:
            with open(paths[name]) as f:
                if f.read() != drawn[name]:
                    sys.exit(f"CHECK FAILED: {paths[name]} differs from the seed-{SEED} draw")
            print(f"{name}: {len(drawn[name].splitlines())} IDs, identical to the seed-{SEED} draw")
    elif a.check:
        sys.exit(f"CHECK FAILED: no ID lists in {a.ids_dir}")
    else:
        for name in ID_LISTS:
            with open(paths[name], "x") as f:  # "x": never overwrite
                f.write(drawn[name])
            print(f"Saved {len(drawn[name].splitlines())} IDs to {paths[name]}")

    # 3. Integrity checks
    try:
        check_integrity(factoid, dev_ids, test_ids)
    except AssertionError as e:
        sys.exit(f"CHECK FAILED: {e}")
    print(f"integrity: {len(dev_ids)} dev + {len(test_ids)} test = {len(factoid)} factoid, unique, no overlap")

    files = outputs(factoid, dev_ids, test_ids)
    where = lambda name: os.path.join(a.ids_dir if name in ID_LISTS else a.out_dir, name)

    # --check: compare the five outputs by md5, write nothing
    if a.check:
        ok = True
        for name, text in files.items():
            path, h = where(name), md5(text)
            disk = md5(open(path).read()) if os.path.exists(path) else None
            same_disk, same_thesis = h == disk, h == MD5.get(name)
            ok &= same_disk and same_thesis
            print(f"{name:15s} md5 {h}  on disk: {'same' if same_disk else 'MISSING' if disk is None else 'DIFFERENT'}"
                  f"  thesis: {'same' if same_thesis else 'DIFFERENT'}")
        if not ok:
            sys.exit("CHECK FAILED")
        print("CHECK OK")
        return

    # 4. Write the question files
    for name, text in files.items():
        if name in ID_LISTS:
            continue
        path = where(name)
        if os.path.exists(path):
            print(f"{path} exists; not overwritten")
            continue
        with open(path, "x") as f:
            f.write(text)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
