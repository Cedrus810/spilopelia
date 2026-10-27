"""Path B MetaD on a non-periodic CV (docs/design_nonperiodic_tables.md §6 V1, V5; user decisions N1-N4, 2026-10-19).

System (N4): the analytic double well of src/om_sampling/models (one particle, U = B((x/a)^2 - 1)^2 + confining y, z)
plus two fixed anchors (mass 0) at (+-L, 0, 0). The CV is the particle's exact x coordinate written with existing CV
kinds: x = (d_A^2 - d_B^2) / (4 L), d_A = |r - (-L,0,0)|, d_B = |r - (L,0,0)| (COMBINE, powers 2). Reference platform
(deterministic, no GPU), TorchForce on CPU.

  1. V1: the path B force on this CV: readout == x; table energy / force vs an independent natural spline of the node
     values (scipy) at clamp(x); outside the grid (or the interval) energy = boundary value, force 0 (decision N1).
  2. strict Sidecar run == local reference (MetaDMethod in-process, commit after step(1)) bitwise; the same reference
     committing at b diverges at the first boundary after the first hill (D1 timing resolved, as for periodic CVs).
  3. hills vs `plumed driver` METAD replay of the run's samples; also with INTERVAL (decision N2).
  4. MD crash with a commit pending at b + 1, then resume == the uninterrupted run bitwise.
  5. N1: a CV read outside the grid stops the run with CVOutsideGridError before anything is written or sent; no
     Sidecar relaunch; the last checkpoint is a clean resume point.
  6. N3: a MetaD bias mixing a periodic and a non-periodic CV is refused at construction.
"""


import json
import math
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from scipy.interpolate import CubicSpline

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]
L = 2.0                                       # anchors at (+-L, 0, 0), nm
N, STRIDE, TOTAL, CK = 25, 2, 1000, 3         # PACE 50, checkpoints every 75 steps (as test_metad_runner)
PACE = N * STRIDE
GRID = (-1.0, 1.0, 80)                        # dx 0.025 nm; U(+-1) = 72 kJ/mol, never reached at 300 K
BASE = os.path.join(OUT, "metad_nonperiodic")


class Crash(Exception):
    pass


def _cfg(grid=GRID, interval=None, extra_cvs=(), sidecar=None, sigma=0.05):
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}] \
        + list(extra_cvs)
    b = {"name": "mtd", "kind": "metad", "cvs": ["x"], "sigma": [sigma], "height": 1.0, "pace": PACE,
         "biasfactor": 8.0, "temperature": 300.0, "grid_min": [grid[0]], "grid_max": [grid[1]], "grid_bin": [grid[2]]}
    if interval is not None:
        b["interval"] = list(interval)
    return config_from_dict({"cvs": cvs, "biases": [b],
                             "sidecar": dict({"method": "metad", "update_stride": STRIDE}, **(sidecar or {}))})


def _system(n_extra=0):
    from om_sampling.models import DoubleWell2D
    system = DoubleWell2D().create_system()       # particle 0, the CustomExternalForce acts on it only
    for _ in range(2 + n_extra):
        system.addParticle(0.0)                   # fixed anchors
    return system


def _setup(cfg, positions=True, x0=-0.5):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    system = _system()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    mt = PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261019)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(x0, 0.0, 0.0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)])
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, mt, ctx


def _outdir(name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def _read(d, f):
    return open(os.path.join(d, f)).read()


def _jsonl(path):
    return [json.loads(l) for l in open(path)]


def _versions(d):
    return [(r["version"], r["step"], r.get("update_id"), r.get("produced_at_step"), r.get("tables"))
            for r in _jsonl(os.path.join(d, "bias_versions.jsonl"))]


def _cmp(ref, d, pv, what):
    dp, dv = np.abs(ref["pv"][0] - pv[0]).max(), np.abs(ref["pv"][1] - pv[1]).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d, "colvar.dat")
    same_hills = _read(os.path.join(ref["dir"], "sidecar"), "hills.jsonl") == _read(os.path.join(d, "sidecar"), "hills.jsonl")
    same_versions = _versions(ref["dir"]) == _versions(d)
    print(f"  {what}: max |dpos| {dp:.1e} nm, |dvel| {dv:.1e}, colvar identical {same_colvar}, hills identical "
          f"{same_hills}, versions identical {same_versions}")
    assert dp == 0 and dv == 0 and same_colvar and same_hills and same_versions


# ---- 1. V1
@pytest.mark.parametrize("interval", [None, (-0.7, 0.6)])
def test_table_force_readout_clamp(interval):
    """Energy/force of the path B force (group 1) on particle 0 vs an independent natural spline of the node values,
    evaluated at clamp(x) with the clamp limits = the interval or the grid range.
    Bound (rounding, global rule §8): x from the COMBINE carries |dx| <= ~8 eps (L + |x|)^2 / (4 L) = 1.6e-14 nm
    (squares of distances ~3 nm, a difference and a division); the table itself rounds like the S1 smoke (<= 1e-14
    relative to max |V|, |V'|). E: max|V'| dx + 1e3 eps Vmax; F: 1e3 eps (max |V'| + max |V''| * 3 nm); the force's
    chain factor dx/dR = 1 is exact up to the same rounding. A missing clamp gives O(V) outside, a wrong spline or
    periodic flag O(1e-1) (S1: natural vs not-a-knot 0.10). Negative controls: without an interval, a not-a-knot spline
    of the same nodes; with one, the unclamped spline outside the interval (both must be > 100x the bound)."""
    from om_sampling.sidecar.methods.metad import MetaDMethod
    cfg = _cfg(interval=interval)
    pa, mt, ctx = _setup(cfg)
    m = MetaDMethod(cfg, {})
    rng = np.random.default_rng(5)
    for k, x in enumerate(np.clip(np.cumsum(rng.normal(0, 0.08, 120)) * 0.5 - 0.3, -0.95, 0.95)):
        m.on_sample({"step": k * PACE, "sim_time_ps": 0.0, "cv": [0.0, 0.0, float(x)], "update": True,
                     "initial": k == 0})
    vals = m.grid.table_values()
    mt.set_values(ctx, vals)
    nodes = m.grid.axes[0]
    spl = CubicSpline(nodes, vals, bc_type="natural")
    nak = CubicSpline(nodes, vals, bc_type="not-a-knot")
    lo, hi = interval if interval is not None else (GRID[0], GRID[1])
    xs = np.concatenate([rng.uniform(GRID[0] - 0.3, GRID[1] + 0.3, 300), [lo - 0.01, hi + 0.01, 0.0]])
    xs = xs[(np.abs(xs - lo) > 1e-6) & (np.abs(xs - hi) > 1e-6)]   # the min/max tie at a limit: either one-sided slope
    e_err, f_err, ro_err, nak_err, rest = [], [], [], [], []
    for x in xs:
        ctx.setPositions([mm.Vec3(x, 0.03, -0.02), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)])
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[0]
        xc = min(max(x, lo), hi)
        dref = float(spl(xc, 1)) if lo < x < hi else 0.0
        e_err.append(abs(e - float(spl(xc))))
        f_err.append(abs(f[0] + dref))
        rest.append(max(abs(f[1]), abs(f[2])))
        ro_err.append(abs(mt.cv_values(ctx)[0] - x))
        if interval is None and lo < x < hi:
            nak_err.append(abs(e - float(nak(xc))))
        if interval is not None and GRID[0] < x < GRID[1] and not lo <= x <= hi:
            nak_err.append(abs(e - float(spl(x))))   # what a missing interval clamp would give
    vmax = float(np.abs(vals).max())
    d1 = float(np.abs(spl(nodes, 1)).max())
    d2 = float(np.abs(spl(nodes, 2)).max())
    dx = 8 * EPS64 * (L + 1.3) ** 2 / (4 * L)
    tol_e = d1 * dx + 1e3 * EPS64 * vmax
    tol_f = 1e3 * EPS64 * (d1 + d2 * 3.0)
    print(f"\n  interval {interval}: {len(xs)} points ({np.sum((xs < lo) | (xs > hi))} outside [{lo}, {hi}]); "
          f"readout max |CV - x| {max(ro_err):.1e} nm; E max |d| {max(e_err):.1e} kJ/mol (bound {tol_e:.1e}); "
          f"F_x max |d| {max(f_err):.1e} (bound {tol_f:.1e}); |F_y|,|F_z| <= {max(rest):.1e}; "
          f"negative control ({'not-a-knot spline' if interval is None else 'no interval clamp'}) {max(nak_err):.1e}")
    assert max(ro_err) <= dx and max(e_err) <= tol_e and max(f_err) <= tol_f and max(rest) <= tol_f
    assert max(nak_err) > 100 * tol_e and np.sum(xs < lo) > 0 and np.sum(xs > hi) > 0


# ---- 2.-4. runs
@pytest.fixture(scope="module")
def ref():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg()
    d = _outdir("S")
    pa, mt, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx)}


def _local_runner(ctx, pa, mt, cfg, outdir, lag):
    """Independent of SidecarRunner: MetaDMethod in-process; hill b committed after step(1) (lag 1) or at b (lag 0)."""
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.sidecar.methods.metad import MetaDMethod

    class Local(SegmentRunner):
        def __init__(self):
            super().__init__(ctx, pa, N, outdir, run_id="L", checkpoint_every=CK, config=cfg)
            self.method, self.k, self.pending = MetaDMethod(cfg, {}), 0, None

        def _boundary(self, step):
            s, t = self._readout()
            self._append(self.p_colvar, self._format_row(step, t, self.version, s))
            self.k += 1
            if self.k % STRIDE:
                return
            self.method.on_sample({"step": step, "sim_time_ps": t, "cv": list(s), "update": True, "initial": False})
            if lag == 0:
                self._commit(self.method.grid.table_values())
            else:
                self.pending = self.method.grid.table_values()

        def _commit(self, vals):
            mt.set_values(ctx, vals)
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


def test_strict_equals_local_lag1(ref):
    cfg = ref["cfg"]
    out = {}
    for lag in (1, 0):
        d = _outdir(f"L{lag}")
        pa, mt, ctx = _setup(cfg)
        loc = _local_runner(ctx, pa, mt, cfg, d, lag)
        loc.run(TOTAL)
        out[lag] = (d, _final(ctx), loc.method)
    d1, pv1, m1 = out[1]
    dp = np.abs(ref["pv"][0] - pv1[0]).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d1, "colvar.dat")
    hills_s = _jsonl(os.path.join(ref["dir"], "sidecar", "hills.jsonl"))
    same_hills = [(h["step"], h["center"], h["height"]) for h in hills_s] == [(s, c, h) for s, _, c, h, _w in m1.hills]
    xs = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")[:, -1]
    print(f"\n  strict Sidecar vs local lag 1: max |dpos| {dp:.1e}, colvar identical {same_colvar}, hills identical "
          f"{same_hills} ({len(hills_s)} hills, heights {min(h['height'] for h in hills_s):.3f}.."
          f"{max(h['height'] for h in hills_s):.3f}); x range {xs.min():.3f}..{xs.max():.3f} nm")
    assert dp == 0 and same_colvar and same_hills
    assert [h["step"] for h in hills_s] == list(range(PACE, TOTAL + 1, PACE))
    d0, pv0, _ = out[0]
    rows_s = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")
    rows_0 = np.loadtxt(os.path.join(d0, "colvar.dat"), comments="#")
    diff = np.any(rows_s[:, 3:] != rows_0[:, 3:], axis=1)
    first = int(rows_s[np.argmax(diff), 0]) if diff.any() else None
    print(f"  negative control, local lag 0: first colvar difference at step {first} (first hill at {PACE})")
    assert first == PACE + N


def _replay_vs_plumed(d, cfg, tag):
    from om_sampling.diagnostics.plumed_driver import metad_replay
    from test_metad_grid import TOL_CENTRE, rounding_bound
    bias = cfg.biases[0]
    samples = _jsonl(os.path.join(d, "sidecar", "samples.jsonl"))
    steps = [s["step"] for s in samples]
    times = [s["sim_time_ps"] for s in samples]
    cv = np.array([[s["cv"][2]] for s in samples])     # the sample carries every CV (dA, dB, x)
    pl = metad_replay(os.path.join(d, "plumed_replay"), steps, times, cv, ["x"], [0.0], bias, N, times[1] / N)
    ours = _jsonl(os.path.join(d, "sidecar", "hills.jsonl"))
    H = pl["hills"]
    assert len(H) == len(ours)
    dc = np.abs(H[:, 1:2] - np.array([h["center"] for h in ours])).max()
    h = np.array([x["height"] for x in ours])
    rel = (np.abs(H[:, -1] - h) / h).max()
    _, tol_h = rounding_bound(len(ours), 1.0, float(max(np.abs(pl["bias"]).max(), 1.0)), 1, 8.0)
    print(f"\n  {tag}: {len(ours)} hills vs plumed driver METAD replay: centres max |d| {dc:.1e} nm (bound "
          f"{TOL_CENTRE:.1e}), heights max rel d {rel:.1e} (bound {tol_h:.1e}); heights {h.min():.3f}..{h.max():.3f}")
    assert dc <= TOL_CENTRE and rel <= tol_h
    assert h.min() < 0.9 * h.max(), "WT heights must decay for the comparison to have power"


def test_hills_vs_plumed(ref):
    _replay_vs_plumed(ref["dir"], ref["cfg"], "no interval")


def test_interval_run_vs_plumed():
    """A strict run with INTERVAL [-0.6, 0.4] (the left well's outer side and the right well lie outside it)."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(interval=(-0.6, 0.4))
    d = _outdir("S_interval")
    pa, mt, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    xs = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")[:, -1]
    print(f"\n  interval run: x outside the interval in {np.mean((xs < -0.6) | (xs > 0.4)):.2f} of the rows")
    assert np.any((xs < -0.6) | (xs > 0.4))
    _replay_vs_plumed(d, cfg, "interval (-0.6, 0.4)")


def test_md_crash_resume(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_mdcrash")
    pa, mt, ctx = _setup(cfg)
    crash_at = 175  # last checkpoint 150 = an update boundary: the commit at 151 is pending in the checkpoint

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    assert st["step"] == 150 and st["sidecar"]["lag_pending"]["update"]
    del ctx, pa, mt
    pa, mt, ctx = _setup(cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="ignored", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    print()
    _cmp(ref, d, _final(ctx), "MD crash + resume (pending commit restored)")


# ---- 5. N1
def test_cv_outside_grid_stops_cleanly():
    """Grid [-0.8, -0.3]: the particle starts in the left well (x ~ -0.5 +- 0.1) and soon leaves the grid. The run must
    stop with CVOutsideGridError at the first boundary whose readout lies outside, before the colvar row or the sample
    of that step; the Sidecar is not relaunched; state.json is a checkpoint at or before that step."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.methods.metad import CVOutsideGridError
    cfg = _cfg(grid=(-0.8, -0.3, 20), sigma=0.04)
    d = _outdir("S_outside")
    pa, mt, ctx = _setup(cfg)
    r = SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt)
    with pytest.raises(CVOutsideGridError) as ei:
        r.run(TOTAL)
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#", ndmin=2)
    st = json.load(open(os.path.join(d, "state.json")))
    stop = int(rows[-1, 0]) + N
    sent = [m["step"] for m in r.client.pending if m["message"] == "CV_SAMPLE"]  # not yet covered by a Sidecar ckpt
    print(f"\n  stopped: {str(ei.value)[:160]}...\n  last colvar row step {int(rows[-1, 0])} (x {rows[-1, -1]:.3f}), "
          f"checkpoint {st['step']}, relaunches {r.client.relaunches}, newest pending sample {max(sent, default=None)}")
    assert f"at step {stop}" in str(ei.value)
    assert np.all((rows[:, -1] >= -0.8) & (rows[:, -1] < -0.3 + 0.025))
    assert r.client.relaunches == 0 and st["step"] <= stop and max(sent, default=-1) < stop
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))  # the Sidecar was killed: its /dev/shm dir is left


def test_sidecar_outside_grid_error_code():
    """Second line (protocol §3): with the MD check switched off, the Sidecar's method lane meets the CV outside the
    grid, answers ERROR CV_OUTSIDE_GRID and exits; the MD raises SidecarError naming the code and does not relaunch
    (a replay would fail the same way). Before 2026-10-19 this was ERROR INTERNAL followed by relaunches."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.runtime.sidecar_client import SidecarError
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    cfg = _cfg(grid=(-0.8, -0.3, 20), sigma=0.04)
    d = _outdir("S_outside_sidecar")
    pa, mt, ctx = _setup(cfg)
    mt.check_inside = lambda s, step: None
    r = SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt)
    with pytest.raises(SidecarError, match="CV_OUTSIDE_GRID") as ei:
        r.run(TOTAL)
    print(f"\n  MD: {str(ei.value)[:120]}...; relaunches {r.client.relaunches}")
    assert r.client.relaunches == 0
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))


# ---- 6. N3
def test_mixed_periodicity_refused():
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict
    cfg = _cfg(extra_cvs=[{"name": "t", "kind": "torsion", "atoms": [1, 0, 2, 3]}])
    d = cfg.to_dict()
    d["biases"][0].update({"cvs": ["x", "t"], "sigma": [0.05, 0.3], "grid_min": [-1.0, "-pi"], "grid_max": [1.0, "pi"],
                           "grid_bin": [80, 30]})
    cfg = config_from_dict(d)
    system = _system(n_extra=1)
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    with pytest.raises(ValueError, match="mix periodic and non-periodic"):
        PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False)
