"""Nested COMBINE (docs/design_cvgraph.md S6, user decision CG2 2026-11-20: check against `plumed driver` first):
PathABias (TorchForce, CUDA double) and the numpy reference vs PLUMED on the ala2 frames, with combines of combines
(three levels, a diamond, the outer one declared before the inner ones, a periodic argument wrapped inside). Same
tolerance as test_plumed.py: 1e4 * eps64 * max|Q|."""
import os

import numpy as np
import pytest

from ala2_case import context, energy_forces
from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]


def _case(ala2):
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    base = [c for c in ala2.config.to_dict()["cvs"]]
    cvs = base + [
        # outer first: c3 uses c2 and comb; c2 uses comb (itself a combine of dintra, phi), psi (periodic) and ang
        {"name": "c3", "kind": "combine", "args": ["c2", "comb"], "coefficients": [0.8, -0.3],
         "offsets": [0.1, 0.0], "powers": [2, 1]},
        {"name": "c2", "kind": "combine", "args": ["comb", "psi", "ang"], "coefficients": [1.0, 0.4, 0.2],
         "offsets": [0.0, 2.5, 1.9], "powers": [1, 2, 1]},
    ]
    biases = [{"name": "h", "kind": "harmonic", "cvs": ["comb", "c2", "c3"], "kappa": [50.0, 30.0, 20.0],
               "at": [0.2, 0.5, 0.3]}]
    cfg = config_from_dict({"cvs": cvs, "biases": biases})
    rcvs = resolve(cfg.cvs, ala2.topology, len(ala2.masses))
    return rcvs, cfg.biases


def test_nested_combine_vs_plumed(ala2):
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import combine_depth
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    cvs, biases = _case(ala2)
    print(f"\n  combine depths {combine_depth(cvs)}")
    pl = run_driver(os.path.join(OUT, "plumed_combine_nested"), ala2.frames, ala2.box, ala2.masses, cvs, biases)
    frames = pl["frames"]
    system = ala2.make_system()
    bias = PathABias(cvs, biases, system, ala2.topology, force_group=1)
    ctx = context(system, "double")
    S, E, F, S_np = [], [], [], []
    for f in frames:
        e, fr = energy_forces(ctx, f, ala2.box)
        S.append(bias.cv_values(ctx)); E.append(e); F.append(fr)
        S_np.append(list(evaluate(cvs, f, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    ok = True
    for i, c in enumerate(cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][:, i]).max())
        d, dn = np.abs(S[:, i] - pl["cv"][:, i]).max(), np.abs(S_np[:, i] - pl["cv"][:, i]).max()
        print(f"  {c.name:7s} readout-plumed {d:.1e}  numpy-plumed {dn:.1e}  tol {tol:.1e}")
        ok &= d <= tol and dn <= tol
    tolE, tolF = 1e4 * EPS64 * np.abs(pl["bias"]).max(), 1e4 * EPS64 * np.abs(pl["forces"]).max()
    dE, dF = np.abs(E - pl["bias"]).max(), np.abs(F - pl["forces"]).max()
    print(f"  bias energy |E| <= {np.abs(pl['bias']).max():.1f}: dE {dE:.1e} tol {tolE:.1e}; "
          f"forces |F| <= {np.abs(pl['forces']).max():.1f}: dF {dF:.1e} tol {tolF:.1e}")
    assert ok and dE <= tolE and dF <= tolF
    assert np.ptp(S[:, [c.name for c in cvs].index("c3")]) > 0.1      # the outer combine actually varies
