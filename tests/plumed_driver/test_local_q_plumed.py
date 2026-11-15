"""local_q4 / local_q6 (docs/design_steinhardt.md §6, L-V3; user decision S2 = (c), 2026-11-14) vs `plumed driver`
(plumed4dev, 181 only: symfunc is default-off; experiments/2026-11-13_steinhardt/probe_lq.log shows LOCAL_Q6 runs there).

PLUMED input: `Q<l> SPECIES=...` and `LOCAL_Q<l> SPECIES=q<l>`, both with `SWITCH={CUSTOM FUNC=<the §1.1 switch in x2>
R_0=1 D_MAX=cutoff NOSTRETCH}` (exactly 0 beyond the cutoff). Our CV from PLUMED's own matrices:
sum(cmap * dpmat * |q~_i| |q~_j|) / sum(cmap * |q~_i| |q~_j|) (cmap = LOCAL's contact matrix, dpmat = its matrix of
unit-vector dot products, |q~| = q<l>_norm), a RESTRAINT on it, and PLUMED's MEAN of the per-atom s_i (compared with
numpy per-atom s_i). One group only (PLUMED's LOCAL SPECIESA / SPECIESB form is not supported, §6.2 L2). Frames: a
random dense cluster in an orthorhombic periodic box, every centre with q~ and LOCAL neighbours (PLUMED's per-atom 0/0
would be NaN). Ours: numpy reference and CVSet on CPU double. Tolerance: 1e4 eps64 * scale (test_steinhardt_plumed.py).
"""
import os
import subprocess

import numpy as np
import pytest
import torch

from conftest import EPS64, OUT
from test_steinhardt_plumed import BOX, PLUMED_ROOT, _frames, _switch_expr

pytestmark = [pytest.mark.plumed]
SW = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.45}
LSW = {"r0": 0.35, "nn": 8, "cutoff_start": 0.40, "cutoff": 0.55}


@pytest.mark.parametrize("l", [4, 6])
def test_local_q_vs_plumed(l):
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import local_q_value, mic, pair_switch, steinhardt_vectors
    from om_sampling.diagnostics.plumed_driver import read_xyz, write_xyz
    from om_sampling.spec import CVSpec
    n = 40
    params = {**SW, **{"local_" + k: v for k, v in LSW.items()}}
    cv = resolve([CVSpec("q", f"local_q{l}", (tuple(range(n)),), True, params)], n_atoms=n)[0]
    at, kappa = 0.2, 500.0
    wd = os.path.join(OUT, f"plumed_local_q{l}")
    os.makedirs(wd, exist_ok=True)
    frames = write_xyz(os.path.join(wd, "frames.xyz"), _frames(n, 100 + l), BOX)
    text = "\n".join([
        f"q: Q{l} SPECIES=1-{n} SWITCH={{CUSTOM FUNC={_switch_expr(SW)} R_0=1 D_MAX={SW['cutoff']!r} NOSTRETCH}}",
        f"lq: LOCAL_Q{l} SPECIES=q SWITCH={{CUSTOM FUNC={_switch_expr(LSW)} R_0=1 D_MAX={LSW['cutoff']!r} NOSTRETCH}}",
        "nn: OUTER_PRODUCT ARG=q_norm,q_norm",
        "wn: CUSTOM ARG=lq_cmap,lq_dpmat,nn FUNC=x*y*z PERIODIC=NO",
        "wd: CUSTOM ARG=lq_cmap,nn FUNC=x*y PERIODIC=NO",
        "sn: SUM ARG=wn PERIODIC=NO",
        "sd: SUM ARG=wd PERIODIC=NO",
        "qv: CUSTOM ARG=sn,sd FUNC=x/y PERIODIC=NO",
        "qm: MEAN ARG=lq_av PERIODIC=NO",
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
        qs, ns = steinhardt_vectors(cv, x, BOX, True)
        v = qs / np.sqrt((np.abs(qs) ** 2).sum(1))[:, None]
        d = mic(x[None, :, :] - x[:, None, :], BOX)
        s = pair_switch((d * d).sum(-1), LSW["r0"], LSW["nn"], LSW["cutoff_start"], LSW["cutoff"])
        np.fill_diagonal(s, 0.0)
        assert np.all(ns > 0) and np.all(s.sum(1) > 0)
        s_i = (s * np.real(v.conj() @ v.T)).sum(1) / s.sum(1)          # PLUMED's per-atom LOCAL_Q (unit vectors)
        q_np = local_q_value(cv, x, BOX, True)
        t = torch.tensor(x, requires_grad=True)
        q_t = model(t, torch.tensor(BOX))[0]
        e_t = 0.5 * kappa * (q_t - at) ** 2
        f_t = -torch.autograd.grad(e_t, t)[0].numpy()
        rows.append((abs(col[k, 1] - q_np), abs(col[k, 2] - s_i.mean()), abs(col[k, 3] - e_t.item()),
                     np.abs(fpl[k] - f_t).max(), np.abs(f_t).max(), q_np, abs(e_t.item()), abs(q_t.item() - q_np)))
    rows = np.array(rows)
    print(f"\n  local_q{l}: Q_loc {rows[:, 5].min():.4f}..{rows[:, 5].max():.4f}; vs PLUMED: Q_loc "
          f"{rows[:, 0].max():.1e}, MEAN of s_i {rows[:, 1].max():.1e}, E {rows[:, 2].max():.1e}, F "
          f"{rows[:, 3].max():.1e} (|F| <= {rows[:, 4].max():.1f}); CVSet vs numpy {rows[:, 7].max():.1e}")
    assert rows[:, 0].max() <= 1e4 * EPS64 and rows[:, 1].max() <= 1e4 * EPS64 and rows[:, 7].max() <= 1e4 * EPS64
    assert rows[:, 2].max() <= 1e4 * EPS64 * max(1.0, rows[:, 6].max())
    assert rows[:, 3].max() <= 1e4 * EPS64 * max(1.0, rows[:, 4].max())
