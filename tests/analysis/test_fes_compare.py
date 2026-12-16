"""analysis.fes_compare (2026-12-16, TODOLIST 1215 H78).

Hand profiles: B = A + 3.7 (offset) on a shifted / finer grid -> offset 3.7 recovered, RMSD and max |diff| ~ the
linear-interpolation error of a quadratic (h^2 / 8 * F'' = 0.001 for h 0.02, F'' 20); with errors, z and chi^2 from
the formula; opes_dg's {"fes": ...} layout read through the CLI.
"""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_offset_and_interp():
    from om_sampling.analysis.fes_compare import compare
    ba = np.linspace(-1, 1, 21)
    Fa = 10 * ba ** 2
    bb = np.linspace(-1.2, 1.2, 121)
    Fb = 10 * bb ** 2 - 3.7
    r = compare(ba, Fa, None, bb, Fb, None)
    assert abs(r["offset"] - 3.7) < 2e-3 and r["max_abs"] < 2e-3 and r["bins_compared"] == 21


def test_errors_and_cli(tmp_path):
    from om_sampling.analysis.fes_compare import compare, main
    ba = np.linspace(0, 1, 11)
    Fa = ba.copy()
    Fb = ba + 1.0
    Fb[5] += 0.5
    e = np.full(11, 0.1)
    r = compare(ba, Fa, e, ba, Fb, e)
    d = Fa - Fb
    off = d.mean()
    z = (d - off) / np.sqrt(0.02)
    assert abs(r["max_abs_z"] - np.abs(z).max()) < 1e-12 and abs(r["chi2_per_dof"] - (z * z).sum() / 10) < 1e-12
    (tmp_path / "a.json").write_text(json.dumps({"bins": ba.tolist(), "F": Fa.tolist()}))
    (tmp_path / "b.json").write_text(json.dumps({"fes": {"bins": ba.tolist(), "F_mean": (Fa + 2).tolist()}}))
    assert main([str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out", str(tmp_path / "c.json")]) == 0
    c = json.load(open(tmp_path / "c.json"))
    assert abs(c["offset"] + 2.0) < 1e-12 and c["rmsd"] < 1e-12
