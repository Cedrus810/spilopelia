"""docs/PLUMED_TABLE.md is what the converters do today, and covers every kind (2026-12-22, plan 12-16 ticket T149)."""
import os
import sys

import pytest

from conftest import OUT

pytestmark = [pytest.mark.plumed]


def test_table_is_current():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plumed_table as T
    cv, bias = T.coverage()
    assert set(cv) == set(T.STATIC_REASON) and not bias, (cv, bias)
    wd = os.path.join(OUT, "plumed_table")
    os.makedirs(wd, exist_ok=True)
    rows = T.cv_rows(wd)
    now = T.statuses(T.render(rows, T.bias_rows(wd)))
    was = T.statuses(open(T.DOC, encoding="utf-8").read())
    assert now == was, [(a, b) for a, b in zip(now, was) if a != b][:5] or (len(now), len(was))
    assert not [r for r in rows if isinstance(r["value"], float) and r["value"] > 1e-6]
