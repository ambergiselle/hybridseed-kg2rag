"""L4 abbreviation resources (scispaCy). Runs in the separate scispaCy venv, NOT vllm_test:
    ~/data/envs/scispacy/bin/python tools/lexical_abbrev.py      (from code/)

scispaCy 0.5.5 AbbreviationDetector (Schwartz & Hearst) with en_core_sci_sm 0.5.4.
  - questions: abbreviation pairs detected in each dev question (data/bioasq/dev_200.json)
  - corpus dictionary: (short form, long form) pairs detected over the open corpus
    (output/bioasq/open/corpus.jsonl, 46,242 passages) with counts. The detector only uses token
    text (ORTH patterns), so the corpus pass runs tokenizer + detector only; agreement with the
    full pipeline is checked on a 300-passage sample and recorded.
Long forms are stored lower-cased with whitespace collapsed; short forms keep their case.
Writes <out_dir>/abbrev_dev.json (refuses to overwrite). No selection/filtering here: the
expansion policy lives in tools/lexical_dev.py.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import scispacy
import spacy
from scispacy.abbreviation import AbbreviationDetector  # noqa: F401  (registers the factory)


def stage(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


norm = lambda s: re.sub(r"\s+", " ", s).strip()


def pairs(doc):
    """(short, long) pairs; handles Spans and the make_serializable dicts (needed for n_process > 1)."""
    return [(a["short_text"], norm(a["long_text"]).lower()) if isinstance(a, dict)
            else (a.text, norm(a._.long_form.text).lower()) for a in doc._.abbreviations]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="../output/bioasq/open/corpus.jsonl")
    p.add_argument("--dev", default="../data/bioasq/dev_200.json")
    p.add_argument("--out_dir", default="../output/bioasq/lexical")
    p.add_argument("--n_process", type=int, default=8)
    a = p.parse_args()
    out = f"{a.out_dir}/abbrev_dev.json"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")

    full = spacy.load("en_core_sci_sm")
    full.add_pipe("abbreviation_detector")
    fast = spacy.load("en_core_sci_sm", exclude=["tok2vec", "tagger", "attribute_ruler", "lemmatizer", "parser", "ner"])
    fast.add_pipe("abbreviation_detector", config={"make_serializable": True})
    stage(f"scispaCy {scispacy.__version__}, spaCy {spacy.__version__}; fast pipe {fast.pipe_names}")

    dev = json.load(open(a.dev))
    q_pairs = {str(q["id"]): pairs(full(q["body"])) for q in dev}
    stage(f"questions: {sum(bool(v) for v in q_pairs.values())}/200 with a detected abbreviation pair")

    with open(a.corpus) as f:
        f.readline()  # stats line
        texts = [json.loads(l)["text"] for l in f]
    sample = texts[::max(1, len(texts) // 300)][:300]
    agree = sum(sorted(pairs(full(t))) == sorted(pairs(fast(t))) for t in sample)
    stage(f"fast vs full pipeline on {len(sample)} sample passages: {agree} identical pair lists")

    cnt = Counter()
    stage(f"mining {len(texts)} corpus passages (n_process={a.n_process})")
    for i, doc in enumerate(fast.pipe(texts, batch_size=256, n_process=a.n_process)):
        cnt.update(pairs(doc))
        if (i + 1) % 5000 == 0:
            stage(f"  {i + 1}/{len(texts)} passages, {len(cnt)} distinct pairs")
    by_short = defaultdict(list)
    for (s, l), c in cnt.items():
        by_short[s].append([l, c])
    for s in by_short:
        by_short[s].sort(key=lambda x: (-x[1], x[0]))
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(dict(meta=dict(scispacy=scispacy.__version__, spacy=spacy.__version__, model="en_core_sci_sm 0.5.4",
                             corpus=a.corpus, n_passages=len(texts), sample_agree=[agree, len(sample)],
                             n_pairs=len(cnt), n_short=len(by_short)),
                   questions=q_pairs, corpus_dict=by_short), open(out, "w"))
    stage(f"wrote {out}: {len(cnt)} distinct pairs, {len(by_short)} short forms")


if __name__ == "__main__":
    main()
