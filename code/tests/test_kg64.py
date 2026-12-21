"""KG-64 merged file: merge_kg64.merge keeps the first folder's record (also across raw/stripped alias keys of a gold
passage), and KGStore returns the same triplets from the merged file as from the folders.

Run from code/:  python -m pytest tests -q
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))

import corpus as C  # noqa: E402
import merge_kg64 as M  # noqa: E402

DOC = C.doc_key_from_url("http://www.ncbi.nlm.nih.gov/pubmed/123")
RAW, STRIPPED = "  A snippet.  ", "A snippet."
RAW_KEY, STRIPPED_KEY = C.md5_12(RAW), C.md5_12(STRIPPED)
QUESTIONS = [{"snippets": [{"text": RAW, "document": "http://www.ncbi.nlm.nih.gov/pubmed/123"}]}]


def folder(tmp_path, name, files):
    d = tmp_path / name
    d.mkdir()
    for doc_key, recs in files.items():
        (d / f"{doc_key}.json").write_text(json.dumps(recs))
    return str(d)


def test_merge_precedence_and_kgstore_equivalence(tmp_path):
    a = folder(tmp_path, "a", {"ragmini_1": {"ragmini_1": [["x", "r", "y"]]}, DOC: {RAW_KEY: [["a", "r", "b"]]},
                               "ragmini_3": {"ragmini_3": []}})
    b = folder(tmp_path, "b", {"ragmini_1": {"ragmini_1": [["other", "r", "z"]]}, "ragmini_2": {"ragmini_2": []},
                               DOC: {STRIPPED_KEY: [["later", "r", "c"]]}})
    merged, sources, stats = M.merge([a, b], QUESTIONS, log=lambda *_: None)
    assert merged == {DOC: {RAW_KEY: [["a", "r", "b"]]}, "ragmini_1": {"ragmini_1": [["x", "r", "y"]]},
                      "ragmini_2": {"ragmini_2": []}, "ragmini_3": {"ragmini_3": []}}  # empty records kept
    assert [(s["kept"], s["duplicates"], s["differing"], s["aliased"]) for s in stats] == [(3, 0, 0, 0), (1, 1, 1, 1)]

    assert sources == {DOC: {RAW_KEY: "a"}, "ragmini_1": {"ragmini_1": "a"}, "ragmini_2": {"ragmini_2": "b"},
                       "ragmini_3": {"ragmini_3": "a"}}
    path = tmp_path / "kg64.json"
    path.write_text(json.dumps(merged))
    (tmp_path / "kg64_sources.json").write_text(json.dumps(sources))
    passages = [dict(id="ragmini_1", source="ragmini", pmid=1), dict(id="ragmini_2", source="ragmini", pmid=2),
                dict(id="ragmini_3", source="ragmini", pmid=3), dict(id="ragmini_4", source="ragmini", pmid=4),
                dict(id=f"gold_{STRIPPED_KEY}", source="gold", pmid=123)]
    folders, single = C.KGStore([a, b], QUESTIONS), C.KGStore([str(path)], QUESTIONS)
    for c in passages:
        assert folders.find(c) == single.find(c), c["id"]  # same triplets and same source folder
        assert folders.status(c) == single.status(c), c["id"]
    assert folders.pool_kg(passages) == single.pool_kg(passages)
    assert single.find(passages[3]) is None


def test_kgstore_mixes_file_and_folder(tmp_path):
    path = tmp_path / "kg64.json"
    path.write_text(json.dumps({"ragmini_1": {"ragmini_1": [["x", "r", "y"]]}}))
    new = folder(tmp_path, "new", {"ragmini_2": {"ragmini_2": [["n", "r", "m"]]}})
    store = C.KGStore([str(path), new, str(tmp_path / "absent.json")])
    assert [os.path.basename(d) for d in store.dirs] == ["kg64.json", "new"]
    assert store.find(dict(id="ragmini_2", source="ragmini", pmid=2)) == ("new", [["n", "r", "m"]])
