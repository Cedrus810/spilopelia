"""analysis.funnel_dg (2026-12-16, TODOLIST 1215 H67): funnel standard binding free energy.

Exact: W(z) = -D for z in a square well of width a (site) and 0 elsewhere (unbound) gives K_b = pi R^2 a exp(D/kT) and
dG0 = -kT ln(C0 K_b) in closed form; on a fine grid (trapezoid over 2001 points in the well) the tool must agree to
1e-6 kJ/mol (the well is flat, the trapezoid is exact there). A Gaussian well W = -D exp(-(z-z0)^2 / 2 s^2) vs direct
quadrature of the same function, to 1e-4 kJ/mol (grid 0.0005 nm). CLI on an umbrella-style JSON.
"""
import json
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
KT = 0.0083144626 * 300


def test_square_well():
    from om_sampling.analysis.funnel_dg import C0_NM3, funnel_dg
    z = np.linspace(0.0, 3.0, 6001)
    W = np.where((z >= 0.5) & (z <= 1.0), -30.0, 0.0)
    r = funnel_dg(z, W, (0.5, 1.0), (2.0, 3.0), 0.1, KT)
    exact = -KT * math.log(C0_NM3 * math.pi * 0.01 * 0.5 * math.exp(30.0 / KT))
    assert abs(r["dG0_kJmol"] - exact) < 1e-6


def test_gaussian_well_and_cli(tmp_path):
    from om_sampling.analysis.funnel_dg import C0_NM3, funnel_dg, main
    z = np.arange(0.0, 3.0, 0.0005)
    W = -25.0 * np.exp(-(z - 0.8) ** 2 / (2 * 0.1 ** 2))
    r = funnel_dg(z, W, (0.2, 1.4), (2.2, 3.0), 0.12, KT)
    zz = np.linspace(0.2, 1.4, 200001)
    integ = np.trapezoid(np.exp(25.0 * np.exp(-(zz - 0.8) ** 2 / 0.02) / KT), zz)
    exact = -KT * math.log(C0_NM3 * math.pi * 0.12 ** 2 * integ)
    print(f"  funnel_dg: {r['dG0_kJmol']:.5f} vs quadrature {exact:.5f} kJ/mol")
    assert abs(r["dG0_kJmol"] - exact) < 1e-4
    p = tmp_path / "fes.json"
    p.write_text(json.dumps({"bins": z.tolist(), "F": (W - W.min()).tolist()}))
    out = tmp_path / "o.json"
    assert main([str(p), "--site=0.2,1.4", "--unbound=2.2,3.0", "--rcyl", "0.12", "--out", str(out)]) == 0
    assert abs(json.load(open(out))["dG0_kJmol"] - r["dG0_kJmol"]) < 1e-9          # the shift of W cancels
