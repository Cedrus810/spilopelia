"""cv.pairs.drmsd_reference (2026-12-16, TODOLIST 1215 H117) vs PLUMED DRMSD REFERENCE=ref.pdb LOWER_CUTOFF
UPPER_CUTOFF TYPE=DRMSD / INTRA-DRMSD / INTER-DRMSD (`plumed driver`): 12 atoms in three TER-separated blocks, the
reference coordinates rounded to the PDB's 0.001 Angstrom first so both sides read the same numbers; values on random
periodic frames. PLUMED's DRMSD shortcut passes the reference distances through Tools::convert (an ostringstream with
the default 6 significant digits): with our d0 rounded the same way the values agree within 1e4 eps64 max(1,
|value|); with the full-precision d0 the difference is bounded by the largest rounding of a d0 (DRMSD is
an RMS of r - d0, so by the triangle inequality |dDRMSD| <= max |d d0|). Also the number of pairs per type against a
direct count."""
import os
import subprocess

import numpy as np
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]


def _pdb(path, X, ends):
    with open(path, "w") as fh:
        start = 0
        for e in ends:
            for i in range(start, e):
                x, y, z = (10 * X[i]).tolist()
                fh.write(f"ATOM  {i + 1:5d}  C   ALA A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  1.00\n")
            fh.write("TER\n")
            start = e
        fh.write("END\n")


@pytest.mark.parametrize("typ", ["DRMSD", "INTRA-DRMSD", "INTER-DRMSD"])
def test_drmsd_reference_vs_plumed(typ):
    from om_sampling.cv import resolve
    from om_sampling.cv.pairs import drmsd_reference
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import PLUMED_ROOT, write_xyz
    rng = np.random.default_rng(17)
    n, ends = 12, [4, 8, 12]
    X = np.round(rng.uniform(0.5, 1.5, (n, 3)) * 1e4) / 1e4            # nm with 0.001 A resolution
    box = np.diag([3.0, 3.0, 3.0])
    frames = X + rng.normal(0, 0.05, (4, n, 3))
    wd = os.path.join(OUT, "plumed_drmsd_ref", typ)
    os.makedirs(wd, exist_ok=True)
    _pdb(os.path.join(wd, "ref.pdb"), X, ends)
    frames = write_xyz(os.path.join(wd, "frames.xyz"), frames, box)
    lo, hi = 0.25, 0.8
    with open(os.path.join(wd, "plumed.dat"), "w") as fh:
        fh.write(f"d: DRMSD REFERENCE=ref.pdb LOWER_CUTOFF={lo} UPPER_CUTOFF={hi} TYPE={typ}\n"
                 "PRINT ARG=d FILE=COLVAR FMT=%.15e\n")
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib"))
    r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed",
                        "plumed.dat", "--length-units", "nm"], cwd=wd, env=env, capture_output=True, text=True)
    open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
    assert r.returncode == 0, f"see {wd}/driver.log"
    got = np.atleast_2d(np.loadtxt(os.path.join(wd, "COLVAR"), comments="#"))[:, 1]
    cv = resolve([drmsd_reference("d", list(range(n)), X, lower=lo, upper=hi, type=typ.lower(), blocks=ends)],
                 None, n)
    ours = np.array([evaluate(cv, f, box, np.full(n, 12.0))["d"] for f in frames])
    blk = np.repeat([0, 1, 2], 4)
    d0 = np.linalg.norm(X[:, None] - X[None, :], axis=-1)
    iu = np.triu_indices(n, 1)
    keep = (d0[iu] > lo) & (d0[iu] < hi)
    same = blk[iu[0]] == blk[iu[1]]
    want = {"DRMSD": keep.sum(), "INTRA-DRMSD": (keep & same).sum(), "INTER-DRMSD": (keep & ~same).sum()}[typ]
    import dataclasses
    d0r = tuple(float(f"{v:.6g}") for v in cv[0].parameters["reference"])
    cvr = [dataclasses.replace(cv[0], parameters={**cv[0].parameters, "reference": d0r})]
    ours_r = np.array([evaluate(cvr, f, box, np.full(n, 12.0))["d"] for f in frames])
    diff, diff_r = float(np.abs(got - ours).max()), float(np.abs(got - ours_r).max())
    bound = max(abs(a - b) for a, b in zip(cv[0].parameters["reference"], d0r))
    print(f"\n{typ}: {len(cv[0].atoms)} pairs (direct count {want}); plumed {got.round(6)}; max diff {diff:.1e} "
          f"(d0 rounding bound {bound:.1e}); with d0 rounded to 6 digits {diff_r:.1e}")
    assert len(cv[0].atoms) == want > 0
    assert diff_r <= 1e4 * EPS64 * max(1.0, float(np.abs(ours).max()))
    assert diff <= bound + 1e4 * EPS64
