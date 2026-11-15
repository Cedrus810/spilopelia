"""MOLINK RMSD / PATHMSD vs `plumed driver` directly (E1 coverage gap, docs/STATUS.md work order item 4; user 2026-11-14
"可以继续往下做"). Until now the chain was indirect: TorchForce leg vs PLUMED (tests/plumed_driver/test_rmsd_plumed.py) and
MOLINK vs TorchForce (tests/molink/test_molink_rmsd.py / _pathmsd.py). Same cases, frames and tolerance as
test_rmsd_plumed.py (ala2, 21 frames; ro / rw / rs RMSD and PATHMSD s / z with restraints; references rounded to PLUMED's
PDB precision), only the force side is PathAMolink (CUDA double) instead of PathABias.

The MOLINK module sees float32 positions (ABI `const float* pos`, also on a double Context) and writes float32 forces
(tests/molink/test_molink_secondary.py / test_molink_steinhardt.py edge cases: "both legs on the same float32 positions",
force bound 2 eps32 max|F|). A first run with the double frames (parity_double_frames.log) differed by dE 1.4e-5,
dF 5.8e-5 (frame 0, d = 4.3e-5 nm from the reference: 3.8e-2) - the float32 input rounding, not comparable at the double
floor. So the frames are rounded to float32 before PLUMED sees them (both sides then use the same coordinates; the xyz
writes %.12f Angstrom, far below the float32 spacing) and the force bound adds 2 eps32 max|F| per frame.

Two machines (plumed4dev runs only on 181, whose GPU is used by other work; MOLINK on the RTX 5090):
  python parity.py plumed   (181, CPU): plumed driver -> plumed_ref.npz (frames as PLUMED re-read them, CVs, bias, forces)
  python parity.py molink   (fulda):    PathAMolink on those frames, compared with plumed_ref.npz -> parity.log
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "plumed_driver")]

import ala2_case                                    # noqa: E402
from conftest import EPS64                          # noqa: E402
from test_rmsd_plumed import SOLUTE, _cases         # noqa: E402


def plumed():
    from om_sampling.diagnostics.plumed_driver import run_driver
    ala2 = ala2_case.load()
    cvs, biases, lam = _cases(ala2)
    frames32 = np.asarray(ala2.frames, dtype=np.float32).astype(np.float64)    # what the module sees (ABI float32)
    pl = run_driver(os.path.join(HERE, "plumed_run"), frames32, ala2.box, ala2.masses, cvs, biases)
    assert np.array_equal(np.asarray(pl["frames"], dtype=np.float32).astype(np.float64), frames32)
    np.savez(os.path.join(HERE, "plumed_ref.npz"), frames=pl["frames"], cv=pl["cv"], bias=pl["bias"],
             forces=pl["forces"], box=ala2.box, lam=lam)
    print(f"plumed: {len(pl['frames'])} frames, |F| <= {np.abs(pl['forces']).max():.1f}, lambda {lam}")


def molink():
    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.molink_force import PathAMolink
    ala2 = ala2_case.load()
    cvs, biases, lam = _cases(ala2)
    ref = np.load(os.path.join(HERE, "plumed_ref.npz"))
    assert float(ref["lam"]) == lam
    system = ala2.make_system()
    bias = PathAMolink(cvs, biases, system, ala2.topology, force_group=1, readout_device="cpu")
    ctx = ala2_case.context(system, "double")
    S, E, F, S_np = [], [], [], []
    for f in ref["frames"]:
        e, fr = ala2_case.energy_forces(ctx, f, ala2.box)
        S.append(bias.cv_values(ctx)); E.append(e); F.append(fr)
        S_np.append(list(evaluate(cvs, f, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    out = [f"MOLINK modules {os.environ.get('OM_ES_MOLINK_MODULES', 'build/molink (default)')}; lambda {lam} 1/nm^2; {len(S)} frames"]
    ok = True
    for i, c in enumerate(cvs):                                   # readout = the same float64 CVSet graph (contract §5.5)
        tol = 1e4 * EPS64 * max(1.0, np.abs(ref["cv"][:, i]).max())
        d = np.abs(S[:, i] - ref["cv"][:, i]).max()
        out.append(f"  {c.name:3s} range {ref['cv'][:, i].min():.4f}..{ref['cv'][:, i].max():.4f}  readout-plumed {d:.1e}  tol {tol:.1e}")
        ok &= d <= tol
    tolE = 1e4 * EPS64 * np.abs(ref["bias"]).max()
    dE = np.abs(E - ref["bias"]).max()
    n, y = len(SOLUTE), np.array(cvs[0].parameters["reference"])  # per-frame force bound as test_rmsd_plumed.py
    y = y - y.mean(0)
    cancel = np.array([100 * EPS64 * (((f[SOLUTE] - f[SOLUTE].mean(0)) ** 2).sum() + (y * y).sum()) / n / S_np[k, 0] ** 2
                       for k, f in enumerate(ref["frames"])])
    fmax = np.abs(ref["forces"]).max(axis=(1, 2))
    EPS32 = float(np.finfo(np.float32).eps)
    tolF = 1e4 * EPS64 * np.abs(ref["forces"]).max() + 2.0 ** -31 + fmax * cancel + 2 * EPS32 * fmax   # + float32 forces
    dFk = np.abs(F - ref["forces"]).max(axis=(1, 2))
    out.append(f"  bias energy |E| <= {np.abs(ref['bias']).max():.1f}: dE {dE:.1e} tol {tolE:.1e}")
    out.append(f"  forces |F| <= {np.abs(ref['forces']).max():.1f}: dF frame 0 (d = {S_np[0, 0]:.1e} nm) {dFk[0]:.1e} "
               f"(bound {tolF[0]:.1e}), other frames <= {dFk[1:].max():.1e} (bound <= {tolF[1:].max():.1e}); "
               f"frames within bound {int((dFk <= tolF).sum())}/{len(dFk)}; nonzero only on the solute: {np.abs(F[:, 22:]).max() == 0}")
    ok &= dE <= tolE and bool(np.all(dFk <= tolF)) and np.abs(F[:, 22:]).max() == 0
    out.append(f"RESULT {'PASS' if ok else 'FAIL'}")
    text = "\n".join(out)
    print(text)
    open(os.path.join(HERE, "parity.log"), "w").write(text + "\n")


if __name__ == "__main__":
    {"plumed": plumed, "molink": molink}[sys.argv[1]]()
