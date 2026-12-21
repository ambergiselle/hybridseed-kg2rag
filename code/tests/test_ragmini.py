"""The tracked rag-mini-bioasq copy is the pinned Hub revision's text corpus (md5, row count, columns).

Run from code/:  python -m pytest tests -q
Skipped when data/ragmini_bioasq/passages.parquet is not present (it is not in the public repository).
"""

import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import corpus as C  # noqa: E402


@pytest.mark.skipif(not C.RAGMINI_LOCAL, reason="data/ragmini_bioasq/passages.parquet not present")
def test_local_copy():
    with open(C.RAGMINI_LOCAL, "rb") as f:
        assert hashlib.md5(f.read()).hexdigest() == C.RAGMINI_LOCAL_MD5
    rows = C.ragmini_passages("local")
    assert len(rows) == 40221 and set(rows.column_names) == {"passage", "id"}
