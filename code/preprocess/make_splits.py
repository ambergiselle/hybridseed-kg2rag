"""Build the question files from the BioASQ 13b training data and the committed question-ID lists.

    cd code/preprocess
    python make_splits.py --bioasq /path/to/training13b.json [--out_dir ../../data/bioasq]

  factoid.json     all factoid questions
  dev_200.json     the questions of data/bioasq/dev_ids.txt, in that order
  test_1400.json   the questions of data/bioasq/test_ids.txt, in that order (= factoid.json order without dev)
dev_ids.txt was drawn once with random.seed(42); random.sample(factoid, 200). Existing files are never overwritten.
"""

import argparse
import json
import os

DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "bioasq"
)

# Command line arguments
p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
p.add_argument("--bioasq", required=True, help="BioASQ 13b training JSON")
p.add_argument(
    "--ids_dir", default=DATA, help="folder with dev_ids.txt and test_ids.txt"
)
p.add_argument("--out_dir", default=DATA)
a = p.parse_args()

# Load BioASQ questions and filter to factoid questions only
with open(a.bioasq) as f:
    raw = json.load(f)
questions = raw["questions"] if isinstance(raw, dict) else raw
factoid = [q for q in questions if q.get("type") == "factoid"]
by_id = {str(q["id"]): q for q in factoid}

# Read dev and test ID
read_ids = lambda name: [
    l.strip() for l in open(os.path.join(a.ids_dir, name)) if l.strip()
]
dev_ids, test_ids = read_ids("dev_ids.txt"), read_ids("test_ids.txt")

# Safety checks
assert len(by_id) == len(factoid), (
    "duplicate question IDs in the BioASQ file"
)  # To ensure no duplicated ID
assert not set(dev_ids) & set(test_ids), (
    "a question is in both dev and test"
)  # No leakage between dev and test
missing = [q for q in dev_ids + test_ids if q not in by_id]
assert not missing, (
    f"{len(missing)} listed questions are not factoid questions of {a.bioasq} (first: {missing[:3]})"
)  # To ensure all IDs are present in the factoid questions
assert len(dev_ids) + len(test_ids) == len(factoid), (
    "the ID lists do not cover every factoid question"
)  # To ensure total = 1600 ques

# Export
for name, qs, indent in (
    ("factoid.json", factoid, 2),
    (f"dev_{len(dev_ids)}.json", [by_id[q] for q in dev_ids], None),
    (f"test_{len(test_ids)}.json", [by_id[q] for q in test_ids], None),
):
    path = os.path.join(a.out_dir, name)
    if os.path.exists(path):
        print(f"{path} exists; not overwritten")
        continue
    with open(path, "w") as f:
        json.dump(qs, f, indent=indent)
    print(f"Saved {len(qs)} questions to {path}")
