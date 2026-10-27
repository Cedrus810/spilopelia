"""RMSD / PATHMSD (docs/rmsd_path.md) vs `plumed driver` RMSD / PATHMSD on the 21 ala2 frames: CV values (§5.5
readout), restraint energy and per-atom forces through PathABias (TorchForce, CUDA double, CUDA Graphs on: the Jacobi
solver must be capturable), and the numpy reference.

References: solute frames rounded to PLUMED's PDB precision (%8.3f Angstrom, weights %6.2f) before either side sees
them, so both use identical references. Tolerance: double floor 1e4 * eps64 * max|Q| (G0 / path A rule, as
test_plumed.py); PLUMED diagonalises with LAPACK and we with Jacobi, both in float64. Two additions for the forces:
  * CUDA accumulates forces in fixed point with 2^32 steps per kJ/mol/nm: + 2^-31 (two quanta; the same forces from
    CPU autograd agree with PLUMED to 1e-11 where OpenMM shows 2.4e-10);
  * PLUMED normalises its RMSD derivative with 1/sqrt(dist) taken from the eigenvalue, dist = lambda_0 + rr00 + rr11,
    which cancels for d -> 0 (frame 0 is the reference itself, d = 4.3e-5 nm); its error is ~ eps (rr00 + rr11), so a
    per-frame |F| * 100 eps (rr00 + rr11) / dist (100: the eigen-solver's backward error in units of eps (rr00 + rr11)).
    Our force is the exact Hellmann-Feynman form from the rotated displacements (no cancellation);
    experiments/2026-10-19_rmsd_path/s2.log shows a rebuild of PLUMED's formula scattering by the same 1e-7 at frame 0
    and agreeing to 1e-12 elsewhere.
"""

import pytest

import os

import numpy as np

from ala2_case import context, energy_forces
from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed, pytest.mark.gpu]
SOLUTE = list(range(22))


def _cases(ala2):
    from om_sampling.cv import path_cv, resolve
    from om_sampling.spec import BiasSpec, CVSpec
    rnd = lambda x: np.round(np.asarray(x) * 10, 3) / 10
    masses = ala2.masses[SOLUTE]
    align = np.round(masses / masses.max(), 2)                       # mass-like alignment weights
    heavy = np.array([1.0 if m > 2 else 0.0 for m in masses])        # displacement on heavy atoms only
    ref = rnd(ala2.frames[0][SOLUTE])
    frames = [rnd(ala2.frames[k][SOLUTE]) for k in (0, 6, 12, 18)]
    d = [np.sum((frames[i + 1] - frames[i]) ** 2) / len(SOLUTE) for i in range(3)]
    lam = float(np.round(2.3 / np.mean(d), 1))                       # the usual lambda ~ 2.3 / <MSD between frames>
    cvs = resolve([
        CVSpec("ro", "rmsd", SOLUTE, True, {"type": "optimal", "reference": ref}),
        CVSpec("rw", "rmsd", SOLUTE, True, {"type": "optimal", "reference": ref, "align": align, "displace": heavy}),
        CVSpec("rs", "rmsd", SOLUTE, True, {"type": "simple", "reference": ref, "align": align, "displace": heavy,
                                           "squared": True}),
        *path_cv("p", SOLUTE, lam=lam, frames=frames)], n_atoms=ala2.frames.shape[1])
    at = {"ro": 0.05, "rw": 0.05, "rs": 0.01, "ps": 2.0, "pz": 0.01}
    k = {"ro": 3000.0, "rw": 2000.0, "rs": 5e4, "ps": 20.0, "pz": 1e4}
    biases = [BiasSpec(f"b{c.name}", "harmonic", (c.name,), {"kappa": k[c.name], "at": at[c.name]}) for c in cvs]
    return cvs, biases, lam


def test_rmsd_path_vs_plumed(ala2):
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    cvs, biases, lam = _cases(ala2)
    pl = run_driver(os.path.join(OUT, "plumed_rmsd"), ala2.frames, ala2.box, ala2.masses, cvs, biases)
    system = ala2.make_system()
    bias = PathABias(cvs, biases, system, ala2.topology, force_group=1)     # CUDA Graphs on (default)
    ctx = context(system, "double")
    S, E, F, S_np = [], [], [], []
    for f in pl["frames"]:
        e, fr = energy_forces(ctx, f, ala2.box)
        S.append(bias.cv_values(ctx)); E.append(e); F.append(fr)
        S_np.append(list(evaluate(cvs, f, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    print(f"\n  lambda {lam} 1/nm^2; {len(S)} frames")
    ok = True
    for i, c in enumerate(cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][:, i]).max())
        d, dn = np.abs(S[:, i] - pl["cv"][:, i]).max(), np.abs(S_np[:, i] - pl["cv"][:, i]).max()
        print(f"  {c.name:3s} range {pl['cv'][:, i].min():.4f}..{pl['cv'][:, i].max():.4f}  readout-plumed {d:.1e}  "
              f"numpy-plumed {dn:.1e}  tol {tol:.1e}")
        ok &= d <= tol and dn <= tol
    tolE = 1e4 * EPS64 * np.abs(pl["bias"]).max()
    dE = np.abs(E - pl["bias"]).max()
    # per-frame force bound (module docstring): rr00 + rr11 and dist of the uniform-weight OPTIMAL rmsd "ro"
    n, ref = len(SOLUTE), np.array(cvs[0].parameters["reference"])
    y = ref - ref.mean(0)
    cancel = []
    for k, f in enumerate(pl["frames"]):
        x = f[SOLUTE] - f[SOLUTE].mean(0)
        dist = S_np[k, 0] ** 2
        cancel.append(100 * EPS64 * ((x * x).sum() + (y * y).sum()) / n / dist)
    cancel = np.array(cancel)
    fmax = np.abs(pl["forces"]).max(axis=(1, 2))
    tolF = 1e4 * EPS64 * np.abs(pl["forces"]).max() + 2.0 ** -31 + fmax * cancel
    dFk = np.abs(F - pl["forces"]).max(axis=(1, 2))
    dF = dFk.max()
    print(f"  per-frame force bound: frame 0 (d = {S_np[0, 0]:.1e} nm) {tolF[0]:.1e}, other frames <= {tolF[1:].max():.1e}; "
          f"dF frame 0 {dFk[0]:.1e}, others <= {dFk[1:].max():.1e}")
    print(f"  bias energy |E| <= {np.abs(pl['bias']).max():.1f}: dE {dE:.1e} tol {tolE:.1e}")
    print(f"  forces |F| <= {np.abs(pl['forces']).max():.1f}: dF {dF:.1e}; nonzero only on the solute: "
          f"{np.abs(F[:, 22:]).max() == 0}")
    assert ok and dE <= tolE and np.all(dFk <= tolF) and np.abs(F[:, 22:]).max() == 0
