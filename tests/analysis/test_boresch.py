"""analysis.boresch (2026-12-16, TODOLIST 1215 H63): analytic Boresch restraint term vs direct quadrature.

The restrained configurational integral of the six Boresch DOF is separable: Z = int r^2 e^{-b K_r (r-r0)^2/2} dr *
prod_{A,B} int sin(th) e^{-b K (th-th0)^2/2} dth * prod_3 int_{-pi}^{pi} e^{-b K phi^2/2} dphi, and the released state
is V0 8 pi^2, so dG = -kT ln(8 pi^2 V0 / Z) exactly. With stiff constants (K_r 4184 kJ/mol/nm^2, angles / torsions
4184 kJ/mol/rad^2: sd 0.024) the analytic (Gaussian) formula's error is O(sd^2) ~ 1e-3 kT per angle factor, so the
two must agree within 0.01 kJ/mol (measured difference printed). CLI on a config with the six harmonic biases.
"""
import json
import math

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
KT = 0.0083144626 * 300.0


def _quad(f, lo, hi, n=400001):
    x = np.linspace(lo, hi, n)
    y = f(x)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def test_vs_quadrature():
    from om_sampling.analysis.boresch import V0_NM3, boresch_dg
    K = (4184.0, 4184.0, 4184.0, 4184.0, 4184.0, 4184.0)
    r0, a0, b0 = 0.55, 1.4, 1.9
    b = 1 / KT
    Z = _quad(lambda r: r * r * np.exp(-b * K[0] * (r - r0) ** 2 / 2), 0, 2)
    Z *= _quad(lambda t: np.sin(t) * np.exp(-b * K[1] * (t - a0) ** 2 / 2), 0, math.pi)
    Z *= _quad(lambda t: np.sin(t) * np.exp(-b * K[2] * (t - b0) ** 2 / 2), 0, math.pi)
    for k in K[3:]:
        Z *= _quad(lambda p: np.exp(-b * k * p * p / 2), -math.pi, math.pi)
    num = -KT * math.log(8 * math.pi ** 2 * V0_NM3 / Z)
    ana = boresch_dg(K, r0, a0, b0, KT)
    print(f"  Boresch: analytic {ana:.4f}, quadrature {num:.4f} kJ/mol")
    assert abs(ana - num) < 0.01


def test_cli(tmp_path, capsys):
    from om_sampling.analysis.boresch import main
    cvs = [{"name": "r", "kind": "distance", "atoms": [0, 1]}, {"name": "thetaA", "kind": "angle", "atoms": [0, 1, 2]},
           {"name": "thetaB", "kind": "angle", "atoms": [1, 0, 3]},
           {"name": "phiA", "kind": "torsion", "atoms": [0, 1, 2, 4]},
           {"name": "phiB", "kind": "torsion", "atoms": [3, 0, 1, 2]},
           {"name": "phiC", "kind": "torsion", "atoms": [5, 3, 0, 1]}]
    at = {"r": 0.55, "thetaA": 1.4, "thetaB": 1.9, "phiA": 0.3, "phiB": -1.0, "phiC": 2.0}
    raw = {"system": {"loader": "analytic", "model": "harmonic"}, "cvs": cvs,
           "biases": [{"name": f"b{c}", "kind": "harmonic", "cvs": [c], "kappa": 41.84 if c != "r" else 4184.0,
                       "at": at[c]} for c in at],
           "run": {"temperature_K": 300.0}}
    p = tmp_path / "b.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert main([str(p)]) == 0
    out = json.loads(capsys.readouterr().out)
    from om_sampling.analysis.boresch import boresch_dg
    assert abs(out["dG_restraint_off_kJmol"] - boresch_dg((4184.0,) + (41.84,) * 5, 0.55, 1.4, 1.9, KT)) < 1e-12
