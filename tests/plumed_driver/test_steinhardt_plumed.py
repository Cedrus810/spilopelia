"""Steinhardt q4 / q6 (contract §1.5, docs/design_steinhardt.md V6) vs `plumed driver` (plumed4dev, PLUMED host only: symfunc
is a default-off module, present there; plumed_portable lacks it, experiments/2026-11-13_steinhardt/probe_portable.log).

PLUMED input: `Q<l> SPECIES=... SWITCH={CUSTOM FUNC=<the §1.1 switch in x2> R_0=1 D_MAX=cutoff NOSTRETCH}` (exactly 0
beyond the cutoff, so D_MAX drops nothing), then our CV from PLUMED's own per-atom vectors: SUM(q<l>_norm) /
SUM(q<l>_denom) (the coordination-weighted mean, user decision S1 = (b)), a RESTRAINT on it, and PLUMED's MEAN of the
per-atom Q_l(i) (compared with the numpy per-atom values). Frames: a random cluster in an orthorhombic periodic box,
every centre with neighbours (PLUMED's per-atom 0/0 and the sqrt derivative at |q~| = 0 would be NaN); two-group case
with disjoint groups (whether PLUMED's GROUPA / GROUPB matrix drops shared atoms was not checked).
Ours: numpy reference (values, per-atom Q) and CVSet on CPU double (restraint energy and forces by autograd).
Tolerance: the double floor 1e4 eps64 * scale (test_plumed.py / test_rmsd_plumed.py).
"""
import os
import subprocess

import numpy as np
import pytest
import torch

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]
PLUMED_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "plumed4dev")
BOX = np.diag([2.2, 2.3, 2.4])
SW = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.45}


def _switch_expr(sw):
    a2, b2 = sw["cutoff_start"] ** 2, sw["cutoff"] ** 2
    t = f"min(1,max(0,(x2-{a2!r})/{b2 - a2!r}))"
    return f"1/(1+(x2/{sw['r0'] ** 2!r})^{sw['nn'] // 2})*(1-{t})^3*(1+3*{t}+6*{t}^2)"


def _frames(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(4):
        x = rng.uniform(0, 1, (n, 3)) * np.diag(BOX) * 0.35 + 0.7          # dense: every centre has neighbours
        out.append(x + rng.integers(-1, 2, (n, 3)) * np.diag(BOX))        # wrapped by lattice vectors
    return np.array(out)


@pytest.mark.parametrize("l,two_groups", [(4, False), (6, False), (6, True)])
def test_steinhardt_vs_plumed(l, two_groups):
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import steinhardt_atoms, steinhardt_value
    from om_sampling.diagnostics.plumed_driver import read_xyz, write_xyz
    from om_sampling.spec import CVSpec
    n = 40
    A, B = (list(range(20)), list(range(20, 40))) if two_groups else (list(range(n)), list(range(n)))
    atoms = (tuple(A), tuple(B)) if two_groups else (tuple(A),)
    cv = resolve([CVSpec("q", f"q{l}", atoms, True, dict(SW))], n_atoms=n)[0]
    at, kappa = 0.2, 500.0
    wd = os.path.join(OUT, f"plumed_steinhardt_q{l}_{'ab' if two_groups else 'a'}")
    os.makedirs(wd, exist_ok=True)
    frames = write_xyz(os.path.join(wd, "frames.xyz"), _frames(n, l + 10 * two_groups), BOX)
    sp = (f"SPECIESA={A[0] + 1}-{A[-1] + 1} SPECIESB={B[0] + 1}-{B[-1] + 1}" if two_groups
          else f"SPECIES={A[0] + 1}-{A[-1] + 1}")
    lab = f"q{l}"
    text = "\n".join([
        f"{lab}: Q{l} {sp} SWITCH={{CUSTOM FUNC={_switch_expr(SW)} R_0=1 D_MAX={SW['cutoff']!r} NOSTRETCH}}",
        f"sn: SUM ARG={lab}_norm PERIODIC=NO",
        f"sd: SUM ARG={lab}_denom PERIODIC=NO",
        "qv: CUSTOM ARG=sn,sd FUNC=x/y PERIODIC=NO",
        f"qm: MEAN ARG={lab} PERIODIC=NO",
        f"b: RESTRAINT ARG=qv AT={at!r} KAPPA={kappa!r}",
        "PRINT ARG=qv,qm,b.bias FILE=COLVAR FMT=%.15e"]) + "\n"
    open(os.path.join(wd, "plumed.dat"), "w").write(text)
    for f in ("COLVAR", "forces.dat"):
        if os.path.exists(os.path.join(wd, f)):
            os.remove(os.path.join(wd, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib"))
    r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed",
                        "plumed.dat", "--dump-forces", "forces.dat", "--dump-forces-fmt", "%.15e"],
                       cwd=wd, env=env, capture_output=True, text=True)
    open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
    assert r.returncode == 0, f"plumed driver rc={r.returncode}, see {wd}/driver.log"
    col = np.atleast_2d(np.loadtxt(os.path.join(wd, "COLVAR"), comments="#"))
    fpl = read_xyz(os.path.join(wd, "forces.dat"))
    model = CVSet([cv], np.ones(n), True)
    rows = []
    for k, x in enumerate(frames):
        norms, ns = steinhardt_atoms(cv, x, BOX, True)
        assert np.all(ns > 0)
        q_np = steinhardt_value(cv, x, BOX, True)
        mean_np = float(np.mean(norms / ns))
        t = torch.tensor(x, requires_grad=True)
        q_t = model(t, torch.tensor(BOX))[0]
        e_t = 0.5 * kappa * (q_t - at) ** 2
        f_t = -torch.autograd.grad(e_t, t)[0].numpy()
        rows.append((abs(col[k, 1] - q_np), abs(col[k, 2] - mean_np), abs(col[k, 3] - e_t.item()),
                     np.abs(fpl[k] - f_t).max(), np.abs(f_t).max(), q_np, abs(e_t.item())))
    rows = np.array(rows)
    print(f"\n  q{l} two_groups={two_groups}: Q {rows[:, 5].min():.4f}..{rows[:, 5].max():.4f}; vs PLUMED: Q "
          f"{rows[:, 0].max():.1e}, MEAN of Q_l(i) {rows[:, 1].max():.1e}, E {rows[:, 2].max():.1e}, F "
          f"{rows[:, 3].max():.1e} (|F| <= {rows[:, 4].max():.1f})")
    assert rows[:, 0].max() <= 1e4 * EPS64 and rows[:, 1].max() <= 1e4 * EPS64
    assert rows[:, 2].max() <= 1e4 * EPS64 * max(1.0, rows[:, 6].max())
    assert rows[:, 3].max() <= 1e4 * EPS64 * max(1.0, rows[:, 4].max())
