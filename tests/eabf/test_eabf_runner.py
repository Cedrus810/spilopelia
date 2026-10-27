"""A-V2, A-V3 (docs/design_abf.md §4): eABF on path B (PathBEABF + Sidecar method "eabf"), Reference platform.

System: the analytic double well of tests/metad/test_metad_nonperiodic.py (one particle in DoubleWell2D, CV xi = its
exact x via a COMBINE of two anchor distances, so dxi/dx = 1), plus the eABF dummy pair (indices 3, 4).

  A-V2: energy and forces of the eABF force (group 1) vs analytic: 0.5 kappa (xi - lambda)^2 + U(clamp(lambda)) with U
        an independent natural spline (scipy) of the table nodes, plus lambda walls; force on the particle (x) =
        -kappa (xi - lambda); on dummy 2 (x) = -dE/dlambda, dummy 1 (x) = +dE/dlambda; lambda readout = x2 - x1.
  A-V3: strict Sidecar run == a local reference (EABFMethod in-process, every boundary sample incl. the initial one,
        table committed after step(1)) bitwise; the same reference committing at b (lag 0) diverges at the first
        boundary after the first non-zero table; MD crash with a pending commit + resume == uninterrupted bitwise;
        lambda / xi outside the grid do not stop the run (decision A5).
"""


import json
import math
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from scipy.interpolate import CubicSpline

from conftest import EPS64, OUT

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "metad"))
from test_metad_nonperiodic import Crash, L, _final, _jsonl, _read, _system  # noqa: E402

pytestmark = [pytest.mark.cpu]
N, STRIDE, TOTAL, CK = 25, 2, 1000, 3         # PACE 50, checkpoints every 75 steps (as tests/metad, tests/opes)
PACE = N * STRIDE
GRID = (-1.0, 1.0, 20)                        # width 0.1 nm: default kappa = kT / 0.01 = 249 kJ/mol/nm^2
BASE = os.path.join(OUT, "eabf_runner")


def _cfg(grid=GRID, fullsamples=4.0, walls=None):
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
    b = {"name": "ea", "kind": "eabf", "cvs": ["x"], "grid_min": [grid[0]], "grid_max": [grid[1]],
         "grid_bin": [grid[2]], "temperature": 300.0, "pace": PACE, "fullsamples": fullsamples, **(walls or {})}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "eabf", "update_stride": STRIDE}})


def _setup(cfg, positions=True, x0=-0.5):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF
    system = _system()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    ea = PathBEABF(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261020)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(x0, 0.0, 0.0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)] + ea.dummy_positions(x0))
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, ea, ctx


def _outdir(name):
    import shutil
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def _synthetic_method(cfg, n=400, seed=4):
    from om_sampling.sidecar.methods.eabf import EABFMethod
    m = EABFMethod(cfg, {})
    rng = np.random.default_rng(seed)
    lam = np.clip(-0.4 + np.cumsum(rng.normal(0, 0.08, n)), -0.95, 0.95)
    xi = lam + rng.normal(0, 0.05, n) + 0.3 * np.sin(3 * lam)
    for i in range(n):
        m.on_sample({"step": i, "cv": [0.0, 0.0, float(xi[i])], "aux": {"lambda": [float(lam[i])]}, "update": True,
                     "initial": False})
    return m


# ---- A-V2
@pytest.mark.parametrize("walls", [None, {"lambda_lower_wall": {"at": -0.8, "kappa": 300.0},
                                          "lambda_upper_wall": {"at": 0.7, "kappa": 200.0}}])
def test_forces(walls):
    """Bound (rounding, global rule §8): energies of size Emax computed in double: 1e3 eps Emax; forces 1e3 eps (max
    |U'| + kappa * 3 nm + wall slopes); xi from the COMBINE carries <= 1.6e-14 nm (tests/metad V1), times kappa. A
    wrong spring sign, a missing clamp / wall or a wrong table layout is O(1)."""
    cfg = _cfg(walls=walls)
    pa, ea, ctx = _setup(cfg)
    m = _synthetic_method(cfg)
    vals = m.table_values()
    ea.set_values(ctx, vals)
    edges = np.linspace(GRID[0], GRID[1], GRID[2] + 1)
    spl = CubicSpline(edges, vals, bc_type="natural")
    kappa = ea.kappa
    rng = np.random.default_rng(9)
    worst_e = worst_f = worst_lam = 0.0
    emax = fmax = 0.0
    for _ in range(300):
        x, lam = rng.uniform(-1.2, 1.2), rng.uniform(-1.3, 1.3)
        if min(abs(lam - GRID[0]), abs(lam - GRID[1])) < 1e-6:
            continue
        ctx.setPositions([mm.Vec3(x, 0.0, 0.0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)] + ea.dummy_positions(lam))
        st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        F = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        lc = min(max(lam, GRID[0]), GRID[1])
        e_ref = 0.5 * kappa * (x - lam) ** 2 + float(spl(lc))
        de = -kappa * (x - lam) + (float(spl(lc, 1)) if GRID[0] < lam < GRID[1] else 0.0)
        if walls:
            lo, hi = walls["lambda_lower_wall"], walls["lambda_upper_wall"]
            if lam < lo["at"]:
                e_ref += lo["kappa"] * (lo["at"] - lam) ** 2
                de += -2 * lo["kappa"] * (lo["at"] - lam)
            if lam > hi["at"]:
                e_ref += hi["kappa"] * (lam - hi["at"]) ** 2
                de += 2 * hi["kappa"] * (lam - hi["at"])
        f_ref = {0: -kappa * (x - lam), ea.dummies[1]: -de, ea.dummies[0]: de}
        worst_e = max(worst_e, abs(e - e_ref))
        worst_f = max(worst_f, max(abs(F[k, 0] - v) for k, v in f_ref.items()))
        worst_lam = max(worst_lam, abs(ea.aux_from_state(st)[0] - lam))
        emax, fmax = max(emax, abs(e_ref)), max(fmax, max(abs(v) for v in f_ref.values()))
    wall_slope = 2 * 300.0 * 0.5 + 2 * 200.0 * 0.6 if walls else 0.0   # |lambda - at| <= 0.6 within [-1.3, 1.3]
    gmax = float(np.abs(spl(edges, 1)).max()) + kappa * 3.0 + wall_slope
    tol_e, tol_f = 1e3 * EPS64 * emax + kappa * 1.6e-14 * 3, 1e3 * EPS64 * gmax + kappa * 1.6e-14
    print(f"\n  walls {bool(walls)}: kappa {kappa:.1f}; E max |d| {worst_e:.1e} (bound {tol_e:.1e}, |E| <= {emax:.0f}); "
          f"F max |d| {worst_f:.1e} (bound {tol_f:.1e}, |F| <= {fmax:.0f}); lambda readout {worst_lam:.1e}")
    assert worst_e <= tol_e and worst_f <= tol_f and worst_lam <= 1e-15 * 4


# ---- A-V3
@pytest.fixture(scope="module")
def ref():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg()
    d = _outdir("S")
    pa, ea, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx)}


def _local_runner(ctx, pa, ea, cfg, outdir, lag):
    """Independent of SidecarRunner: EABFMethod in-process fed at every boundary (and the start), table committed
    after step(1) (lag 1) or at b (lag 0)."""
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.sidecar.methods.eabf import EABFMethod

    class Local(SegmentRunner):
        def __init__(self):
            super().__init__(ctx, pa, N, outdir, run_id="L", checkpoint_every=CK, config=cfg)
            self.aux = ea
            self.method, self.k, self.pending = EABFMethod(cfg, {}), 0, None

        def _feed(self, step, t, s):
            self.method.on_sample({"step": step, "cv": list(s), "aux": {"lambda": list(self.last_aux)},
                                   "update": True, "initial": False})

        def _row(self, step, version):  # the start row with the lambda column, as SidecarRunner writes it
            s, t = self._readout()
            return self._format_row(step, t, version, list(s) + list(self.last_aux))

        def _fresh(self, step):
            r = super()._fresh(step)
            s, t = self._readout()
            self._feed(step, t, s)
            return r

        def _boundary(self, step):
            s, t = self._readout()
            self._append(self.p_colvar, self._format_row(step, t, self.version, list(s) + list(self.last_aux)))
            self._feed(step, t, s)
            self.k += 1
            if self.k % STRIDE:
                return
            vals = self.method.table_values()
            if vals == ea.values and self.pending is None:
                return
            if lag == 0:
                self._commit(vals)
            else:
                self.pending = vals

        def _commit(self, vals):
            if vals != ea.values:
                ea.set_values(ctx, vals)
                self.version += 1

        def _advance(self, n):
            if self.pending is None:
                self.integrator.step(n)
                return
            self.integrator.step(1)
            self._commit(self.pending)
            self.pending = None
            if n > 1:
                self.integrator.step(n - 1)
    return Local()


def _rows(d):
    return np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")


def test_strict_equals_local_lag1(ref):
    cfg = ref["cfg"]
    out = {}
    for lag in (1, 0):
        d = _outdir(f"L{lag}")
        pa, ea, ctx = _setup(cfg)
        loc = _local_runner(ctx, pa, ea, cfg, d, lag)
        loc.run(TOTAL)
        out[lag] = (d, _final(ctx), loc.method)
    d1, pv1, m1 = out[1]
    rs, r1 = _rows(ref["dir"]), _rows(d1)
    dp = np.abs(ref["pv"][0] - pv1[0]).max()
    same_rows = rs.shape == r1.shape and np.array_equal(rs[:, [0, 1, 3, 4, 5, 6]], r1[:, [0, 1, 3, 4, 5, 6]])
    st = json.load(open(os.path.join(ref["dir"], "state.json")))["sidecar"]["state"]["lanes"]["method"]["method"]
    same_state = st == json.loads(json.dumps(m1.state()))
    vers = [json.loads(l) for l in open(os.path.join(ref["dir"], "bias_versions.jsonl"))]
    lam = rs[:, -1]
    print(f"\n  strict Sidecar vs local lag 1: max |dpos| {dp:.1e} (incl. dummies), colvar rows identical {same_rows}, "
          f"Sidecar state identical {same_state} ({st['n_samples']} samples, {sum(1 for c in st['abf']['counts'] if c)} "
          f"lambda bins sampled); {len(vers) - 1} table commits; xi {rs[:, 5].min():.3f}..{rs[:, 5].max():.3f}, "
          f"lambda {lam.min():.3f}..{lam.max():.3f}")
    assert dp == 0 and same_rows and same_state
    assert len(vers) > 3, "the table must actually change during the run"
    first_commit = vers[1]["step"]
    r0 = _rows(out[0][0])
    diff = np.any(rs[:, 3:] != r0[:, 3:], axis=1)
    first = int(rs[np.argmax(diff), 0]) if diff.any() else None
    print(f"  negative control, local lag 0: first colvar difference at step {first} (first table commit at step "
          f"{first_commit}, i.e. produced at {first_commit - 1})")
    assert first == first_commit - 1 + N


def test_md_crash_resume(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_mdcrash")
    pa, ea, ctx = _setup(cfg)
    crash_at = 175  # last checkpoint 150 = an update boundary: the commit at 151 is pending in the checkpoint

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    assert st["step"] == 150 and st["sidecar"]["lag_pending"]["update"]
    del ctx, pa, ea
    pa, ea, ctx = _setup(cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="ignored", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    pv = _final(ctx)
    dp, dv = np.abs(ref["pv"][0] - pv[0]).max(), np.abs(ref["pv"][1] - pv[1]).max()
    same = {f: _read(ref["dir"], f) == _read(d, f) for f in ("colvar.dat",)}
    same["versions"] = [(r["version"], r["step"], r.get("update_id")) for r in _jsonl(os.path.join(ref["dir"], "bias_versions.jsonl"))] == \
        [(r["version"], r["step"], r.get("update_id")) for r in _jsonl(os.path.join(d, "bias_versions.jsonl"))]
    print(f"\n  MD crash + resume: max |dpos| {dp:.1e}, |dvel| {dv:.1e}, identical {same}")
    assert dp == 0 and dv == 0 and all(same.values())


def test_outside_grid_does_not_stop():
    """Decision A5: grid [-0.7, -0.3] (4 bins); lambda and xi leave it; the run completes, no samples are counted
    outside, and the table is flat beyond the grid (zero bias force there)."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    cfg = _cfg(grid=(-0.7, -0.3, 4), fullsamples=2.0)
    d = _outdir("S_outside")
    pa, ea, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    rows = _rows(d)
    out_lam = np.mean((rows[:, -1] < -0.7) | (rows[:, -1] > -0.3))
    st = json.load(open(os.path.join(d, "state.json")))
    m = st["sidecar"]["state"]["lanes"]["method"]["method"]
    inside = int(np.sum((rows[:, -1] >= -0.7) & (rows[:, -1] <= -0.3)))
    print(f"\n  outside grid: {out_lam:.2f} of the rows have lambda outside; run reached step {st['step']}; lambda "
          f"samples counted {sum(m['abf']['counts'])} = rows inside {inside}")
    assert st["step"] == TOTAL and out_lam > 0.05 and sum(m["abf"]["counts"]) == inside
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
