"""PathABias (TorchForce, CUDA, double) vs `plumed driver` on identical coordinates: CV values (readout, §5.5), total
bias energy, per-atom forces. Also the numpy reference semantics vs PLUMED.

Tolerance: double floor 1e4 * eps64 * max|Q| (G0 / path A rule). PLUMED and we both work in float64 on the same
coordinates (re-read from the xyz file), so the only differences are operation order and the %.15e output format.
"""

import pytest

import os

import numpy as np

from ala2_case import context, energy_forces
from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]

def test_vs_plumed(ala2):
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    pl = run_driver(os.path.join(OUT, "plumed"), ala2.frames, ala2.box, ala2.masses, ala2.cvs, ala2.biases)
    frames = pl["frames"]
    print(f"  {len(frames)} frames re-read from xyz; max rounding {np.abs(frames - ala2.frames).max():.1e} nm")
    system = ala2.make_system()
    bias = PathABias(ala2.cvs, ala2.biases, system, ala2.topology, force_group=1)
    ctx = context(system, "double")
    S, E, F, S_np = [], [], [], []
    for f in frames:
        e, fr = energy_forces(ctx, f, ala2.box)
        S.append(bias.cv_values(ctx)); E.append(e); F.append(fr)
        S_np.append(list(evaluate(ala2.cvs, f, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    ok = True
    for i, c in enumerate(ala2.cvs):
        tol = 1e4 * EPS64 * np.abs(pl["cv"][:, i]).max()
        d, dn = np.abs(S[:, i] - pl["cv"][:, i]).max(), np.abs(S_np[:, i] - pl["cv"][:, i]).max()
        print(f"  {c.name:7s} readout-plumed {d:.1e}  numpy-plumed {dn:.1e}  tol {tol:.1e}")
        ok &= d <= tol and dn <= tol
    tolE, tolF = 1e4 * EPS64 * np.abs(pl["bias"]).max(), 1e4 * EPS64 * np.abs(pl["forces"]).max()
    dE, dF = np.abs(E - pl["bias"]).max(), np.abs(F - pl["forces"]).max()
    nz = np.abs(pl["forces"]).max(axis=(0, 2)) > 0
    print(f"  bias energy |E| <= {np.abs(pl['bias']).max():.1f}: dE {dE:.1e} tol {tolE:.1e}")
    print(f"  forces |F| <= {np.abs(pl['forces']).max():.1f} on {nz.sum()} atoms: dF {dF:.1e} tol {tolF:.1e}; "
          f"max |F| on other atoms: torch {np.abs(F[:, ~nz]).max():.1e}")
    assert ok and dE <= tolE and dF <= tolF and np.abs(F[:, ~nz]).max() == 0
