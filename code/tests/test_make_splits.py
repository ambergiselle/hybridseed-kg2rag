"""make_splits.py: the seed-42 draw recreates the committed ID lists, the integrity checks, and the write/--check modes.

Run from code/:  python -m pytest tests -q
The test on the committed lists is skipped when data/bioasq/factoid.json is not present (not in the public repository).
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocess"))

import make_splits  # noqa: E402

FACTOID = os.path.join(make_splits.DATA, "factoid.json")


def training_file(path, n_factoid=250):
    qs = [{"id": f"q{i}", "type": "factoid", "body": f"question {i}"} for i in range(n_factoid)]
    qs.insert(3, {"id": "y1", "type": "yesno"})
    path.write_text(json.dumps({"questions": qs}))
    return str(path)


@pytest.mark.skipif(not os.path.exists(FACTOID), reason="data/bioasq/factoid.json not present")
def test_committed_lists_are_the_seed_42_draw():
    _, factoid = make_splits.load_factoid(FACTOID)
    dev, test = make_splits.draw_ids(factoid)
    for name, ids in (("dev_ids.txt", dev), ("test_ids.txt", test)):
        with open(os.path.join(make_splits.DATA, name)) as f:
            assert make_splits.ids_text(ids) == f.read()
        assert make_splits.md5(make_splits.ids_text(ids)) == make_splits.MD5[name]


def test_draw_on_synthetic_questions():
    qs = [{"id": f"q{i}", "type": "factoid"} for i in range(250)]
    dev, test = make_splits.draw_ids(qs)
    assert len(dev) == 200 and len(test) == 50
    assert not set(dev) & set(test) and set(dev) | set(test) == {q["id"] for q in qs}
    assert test == [q["id"] for q in qs if q["id"] not in set(dev)]  # test keeps file order
    assert make_splits.draw_ids(qs) == (dev, test)  # same seed, same split


def test_factoid_filter_on_training_layout(tmp_path):
    questions, factoid = make_splits.load_factoid(training_file(tmp_path / "t.json", 5))
    assert len(questions) == 6 and [q["id"] for q in factoid] == [f"q{i}" for i in range(5)]


def test_integrity_checks():
    qs = [{"id": f"q{i}", "type": "factoid"} for i in range(4)]
    make_splits.check_integrity(qs, ["q0"], ["q1", "q2", "q3"])
    for dev, test in ((["q0"], ["q0", "q1", "q2"]), (["q9"], ["q1", "q2", "q3"]), (["q0"], ["q1", "q2"])):
        with pytest.raises(AssertionError):
            make_splits.check_integrity(qs, dev, test)


def test_write_then_check_then_mismatch(tmp_path, capsys):
    src = training_file(tmp_path / "training.json")
    out = tmp_path / "out"
    out.mkdir()
    args = ["--bioasq", src, "--ids_dir", str(out), "--out_dir", str(out)]

    with pytest.raises(SystemExit):  # nothing written yet
        make_splits.main(args + ["--check"])
    assert not any(out.iterdir())

    make_splits.main(args)  # draws and writes the lists, then the question files
    names = sorted(p.name for p in out.iterdir())
    assert names == ["dev_200.json", "dev_ids.txt", "factoid.json", "test_50.json", "test_ids.txt"]
    mtimes = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}

    make_splits.main(args)  # second run: lists verified, nothing overwritten
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir()} == mtimes
    assert "not overwritten" in capsys.readouterr().out

    with pytest.raises(SystemExit) as e:  # on-disk md5 match, but these are not the thesis files
        make_splits.main(args + ["--check"])
    assert e.value.code == "CHECK FAILED"
    assert "on disk: same  thesis: DIFFERENT" in capsys.readouterr().out

    (out / "test_ids.txt").write_text((out / "test_ids.txt").read_text()[::-1])  # tampered list
    with pytest.raises(SystemExit) as e:
        make_splits.main(args)
    assert "differs from the seed-42 draw" in str(e.value.code)
