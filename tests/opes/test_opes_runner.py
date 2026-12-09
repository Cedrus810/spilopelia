"""OPES_METAD on path B with the Sidecar (docs/design_opes.md §4 O-V2, O-V3; decisions P1-P4, 2026-10-19).

System: the analytic double well of tests/metad/test_metad_nonperiodic.py (one particle in src/om_sampling/models'
DoubleWell2D, CV = its exact x through a COMBINE of two anchor distances), Reference platform (deterministic, no GPU).

  O-V2: the path B table (OpenMM's natural cubic spline through V at the grid nodes, clamped) vs
        (a) an independent natural spline of the same nodes (the force path itself), and
        (b) the direct kernel sum of the Sidecar (PLUMED's V and force): a stated difference (v0.3 §7.2), reported
            for interior cells and the two cells at each grid edge, not a pass/fail criterion. The node values must
            equal the direct sum at the nodes up to rounding.
  O-V3: strict Sidecar run == a local reference (OPESMethod in-process, table committed after step(1)) bitwise; the
        same reference committing at b (lag 0) diverges at the first boundary after the first kernel; the run's
        kernels vs `plumed driver` OPES_METAD replay of its samples; MD crash with a pending commit + resume == the
        uninterrupted run bitwise; a CV read outside the grid stops the run cleanly (contract §5, N1).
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
from test_metad_nonperiodic import Crash, L, _cmp, _final, _jsonl, _read, _system  # noqa: E402

pytestmark = [pytest.mark.plumed]
N, STRIDE, TOTAL, CK = 25, 2, 1000, 3         # PACE 50, checkpoints every 75 steps (as tests/metad)
PACE = N * STRIDE
GRID = (-1.0, 1.0, 80)                        # dx 0.025 nm
BASE = os.path.join(OUT, "opes_runner")


def _cfg(grid=GRID, sigma=0.05, barrier=20.0, extra=None):
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
    b = {"name": "op", "kind": "opes_metad", "cvs": ["x"], "sigma": [sigma], "barrier": barrier, "pace": PACE,
         "temperature": 300.0, "grid_min": [grid[0]], "grid_max": [grid[1]], "grid_bin": [grid[2]], **(extra or {})}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "opes", "update_stride": STRIDE}})


def _setup(cfg, positions=True, x0=-0.5):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    system = _system()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    mt = PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261020)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(x0, 0.0, 0.0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)])
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, mt, ctx


def _outdir(name):
    import shutil
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def _kernels_log(d):
    return [(h["step"], h["center"], h["sigma"], h["height"], h["logweight"])
            for h in _jsonl(os.path.join(d, "sidecar", "hills.jsonl"))]


# ---- O-V2
def test_table_vs_direct_sum():
    """Group-1 energy/force of particle 0 at x (y = z = 0, so the CV is x and dV/dR_x = dV/dx) on the table of an OPES
    state built from 150 deposits of a random walk.
    (a) vs an independent natural spline of the node values: bound as tests/metad V1 (1e3 eps of the scale).
    (b) node values vs the direct sum at the nodes: both evaluate the same kernels; rounding of a sum of M terms of a
        log: M * 20 eps * |V| scale (stated, a fitted number would hide a wrong layout, which gives O(V)).
    (c) table vs direct sum between nodes: reported (interior cells / the two edge cells at each end)."""
    from om_sampling.sidecar.methods.opes import OPESMethod
    cfg = _cfg()
    pa, mt, ctx = _setup(cfg)
    m = OPESMethod(cfg, {})
    rng = np.random.default_rng(7)
    xs_walk = np.clip(np.cumsum(rng.normal(0, 0.08, 150)) * 0.5 - 0.3, -0.95, 0.95)
    for k, x in enumerate(xs_walk):
        m.on_sample({"step": k * PACE, "sim_time_ps": 0.0, "cv": [0.0, 0.0, float(x)], "update": True,
                     "initial": k == 0})
    vals = m.prepare(0)["op"]
    mt.set_values(ctx, vals)
    nodes = m.grid.axes[0]
    direct_nodes = np.array([m.bias_and_derivatives([float(a)])[0] for a in nodes])
    vmax = float(np.abs(vals).max())
    tol_nodes = len(m.kernels) * 20 * EPS64 * vmax
    d_nodes = float(np.abs(np.array(vals) - direct_nodes).max())
    spl = CubicSpline(nodes, vals, bc_type="natural")
    dx = (GRID[1] - GRID[0]) / GRID[2]
    xs = rng.uniform(GRID[0] + 1e-6, GRID[1] - 1e-6, 600)
    e_tab, f_tab = [], []
    for x in xs:
        ctx.setPositions([mm.Vec3(float(x), 0.0, 0.0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)])
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        e_tab.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        f_tab.append(st.getForces(asNumpy=True)._value[0, 0])
    e_tab, f_tab = np.array(e_tab), np.array(f_tab)
    gmax = float(np.abs(spl(nodes, 1)).max())
    tol_e = 1e3 * EPS64 * vmax + gmax * 16 * EPS64
    tol_f = 1e3 * EPS64 * (gmax + float(np.abs(spl(nodes, 2)).max()) * 3.0)
    de_spl = float(np.abs(e_tab - spl(xs)).max())
    df_spl = float(np.abs(f_tab + spl(xs, 1)).max())
    direct = np.array([m.bias_and_derivatives([float(x)]) for x in xs], dtype=object)
    v_dir = np.array([float(a) for a, _ in direct])
    g_dir = np.array([float(g[0]) for _, g in direct])
    edge = (xs < GRID[0] + 2 * dx) | (xs > GRID[1] - 2 * dx)
    dv, dg = np.abs(e_tab - v_dir), np.abs(-f_tab - g_dir)
    print(f"\n  {len(m.kernels)} kernels, |V| <= {vmax:.1f} kJ/mol, max |dV/dx| {np.abs(g_dir).max():.1f} kJ/mol/nm")
    print(f"  (b) nodes vs direct sum: max |d| {d_nodes:.1e} (bound {tol_nodes:.1e})")
    print(f"  (a) table vs independent natural spline: E {de_spl:.1e} (bound {tol_e:.1e}), F {df_spl:.1e} "
          f"(bound {tol_f:.1e})")
    print(f"  (c) stated difference, table vs direct kernel sum (PLUMED's V and force): interior V <= "
          f"{dv[~edge].max():.1e} kJ/mol (rms {np.sqrt(np.mean(dv[~edge] ** 2)):.1e}), dV/dx <= {dg[~edge].max():.1e} "
          f"(rms {np.sqrt(np.mean(dg[~edge] ** 2)):.1e}); two edge cells V <= {dv[edge].max():.1e}, dV/dx <= "
          f"{dg[edge].max():.1e} ({edge.sum()} points)")
    assert d_nodes <= tol_nodes and de_spl <= tol_e and df_spl <= tol_f


# ---- O-V3
@pytest.fixture(scope="module")
def ref():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg()
    d = _outdir("S")
    pa, mt, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx)}


def _local_runner(ctx, pa, mt, cfg, outdir, lag):
    """Independent of SidecarRunner: OPESMethod in-process; the initial table at the start (version 0, as the Sidecar's
    initial RESULT), kernel b committed after step(1) (lag 1) or at b (lag 0)."""
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.sidecar.methods.opes import OPESMethod

    class Local(SegmentRunner):
        def __init__(self):
            super().__init__(ctx, pa, N, outdir, run_id="L", checkpoint_every=CK, config=cfg)
            self.method, self.k, self.pending = OPESMethod(cfg, {}), 0, None
            mt.set_values(ctx, self.method.prepare(0)["op"])

        def _boundary(self, step):
            s, t = self._readout()
            self._append(self.p_colvar, self._format_row(step, t, self.version, s))
            self.k += 1
            if self.k % STRIDE:
                return
            self.method.on_sample({"step": step, "sim_time_ps": t, "cv": list(s), "update": True, "initial": False})
            if lag == 0:
                self._commit(self.method.prepare(step)["op"])
            else:
                self.pending = self.method.prepare(step)["op"]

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
    ks = _kernels_log(ref["dir"])
    same_kernels = ks == [(h["step"], h["center"], h["sigma"], h["height"], h["logweight"]) for h in m1.new_hills]
    xs = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")[:, -1]
    st = json.load(open(os.path.join(ref["dir"], "state.json")))
    nker = len(st["sidecar"]["state"]["lanes"]["method"]["method"]["kernels"])
    print(f"\n  strict Sidecar vs local lag 1: max |dpos| {dp:.1e}, colvar identical {same_colvar}, kernels identical "
          f"{same_kernels} ({len(ks)} deposited, {nker} after compression, heights "
          f"{min(k[3] for k in ks):.3g}..{max(k[3] for k in ks):.3g}); x range {xs.min():.3f}..{xs.max():.3f} nm")
    assert dp == 0 and same_colvar and same_kernels
    assert [k[0] for k in ks] == list(range(PACE, TOTAL + 1, PACE))
    assert nker < len(ks), "compression must be exercised"
    d0 = out[0][0]
    rows_s = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")
    rows_0 = np.loadtxt(os.path.join(d0, "colvar.dat"), comments="#")
    diff = np.any(rows_s[:, 3:] != rows_0[:, 3:], axis=1)
    first = int(rows_s[np.argmax(diff), 0]) if diff.any() else None
    print(f"  negative control, local lag 0: first colvar difference at step {first} (first kernel at {PACE})")
    assert first == PACE + N


def test_kernels_vs_plumed(ref):
    """The kernels the run deposited vs `plumed driver` OPES_METAD on the run's samples. Tolerance as in
    test_opes_replay: 10 x the measured rounding noise (kernel sums in reverse order), floor 64 eps."""
    from om_sampling.diagnostics.plumed_driver import opes_replay
    from om_sampling.sidecar.methods.opes import OPESMethod
    from test_opes_replay import _Reversed
    cfg, d = ref["cfg"], ref["dir"]
    samples = _jsonl(os.path.join(d, "sidecar", "samples.jsonl"))
    upd = [s for s in samples if s["step"] % PACE == 0]
    steps = [s["step"] for s in upd]
    times = [s["sim_time_ps"] for s in upd]
    cv = np.array([[s["cv"][2]] for s in upd])
    pl = opes_replay(os.path.join(d, "plumed_replay"), steps, times, cv, ["x"], [0.0], cfg.biases[0], PACE,
                     times[1] / PACE)
    ours = np.array([[k[1][0], k[2][0], k[3], k[4]] for k in _kernels_log(d)])

    def feed(cls):
        m = cls(cfg, {})
        for s in upd:
            m.on_sample(dict(s, update=True, initial=s["step"] == 0))
        return np.array([[h["center"][0], h["sigma"][0], h["height"], h["logweight"]] for h in m.new_hills])
    plain, rev = feed(OPESMethod), feed(_Reversed)
    P = pl["kernels"][:, 1:]
    assert P.shape == ours.shape and np.array_equal(plain, ours)
    dc = float(np.abs(P[:, 0] - ours[:, 0]).max())
    rel_h = float((np.abs(P[:, 2] - ours[:, 2]) / ours[:, 2]).max())
    noise_h = float((np.abs(rev[:, 2] - plain[:, 2]) / plain[:, 2]).max())
    tol_h = max(10 * noise_h, 64 * EPS64)
    rel_s = float((np.abs(P[:, 1] - ours[:, 1]) / ours[:, 1]).max())
    noise_s = float((np.abs(rev[:, 1] - plain[:, 1]) / plain[:, 1]).max())
    tol_s = max(10 * noise_s, 64 * EPS64)
    print(f"\n  {len(ours)} kernels vs plumed driver OPES_METAD: centres max |d| {dc:.1e}, sigma rel {rel_s:.1e} "
          f"(tol {tol_s:.1e}), heights rel {rel_h:.1e} (tol {tol_h:.1e}); heights {ours[:, 2].min():.3g}.."
          f"{ours[:, 2].max():.3g}")
    assert dc == 0.0 and rel_s <= tol_s and rel_h <= tol_h
    from molink.runtime.sidecar_runner import read_checkpoint_state   # kernels live in tables_<step>.npz since C2/C3
    assert int(pl["colvar"][-1, -1]) == len(read_checkpoint_state(os.path.join(d, "state.json"))
                                               ["sidecar"]["state"]["lanes"]["method"]["method"]["kernels"])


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


def test_cv_outside_grid_stops_cleanly():
    """Grid [-0.8, -0.3]: the particle starts in the left well and soon leaves the grid; the run stops with
    CVOutsideGridError at that boundary, before its colvar row or sample; no Sidecar relaunch."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.methods.metad import CVOutsideGridError
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    cfg = _cfg(grid=(-0.8, -0.3, 20), sigma=0.04)
    d = _outdir("S_outside")
    pa, mt, ctx = _setup(cfg)
    r = SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt)
    with pytest.raises(CVOutsideGridError) as ei:
        r.run(TOTAL)
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#", ndmin=2)
    stop = int(rows[-1, 0]) + N
    print(f"\n  stopped: {str(ei.value)[:150]}...; last colvar row {int(rows[-1, 0])}, relaunches {r.client.relaunches}")
    assert f"at step {stop}" in str(ei.value) and r.client.relaunches == 0
    assert np.all((rows[:, -1] >= -0.8) & (rows[:, -1] < -0.3 + 0.025))
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))


def test_method_mismatch_refused():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.spec import config_from_dict
    cfg = _cfg()
    dd = cfg.to_dict()
    dd["sidecar"]["method"] = "metad"
    bad = config_from_dict(dd)
    pa, mt, ctx = _setup(cfg)
    with pytest.raises(ValueError, match="needs sidecar method 'opes'"):
        SidecarRunner(ctx, pa, N, _outdir("bad"), run_id="S", checkpoint_every=CK, config=bad, metad=mt)
