"""EX-V2 / EX-V3 (docs/design_opes_expanded.md §4, §7): OPES_EXPANDED (umbrella line) on path B (PathBMetaD host,
table opesexp_<bias>) with the Sidecar. Same structure as tests/ves/test_ves_runner.py.
Reference platform, no GPU, TorchForce on CPU. System as tests/pbmetad: the analytic double well (particle 0) plus fixed
anchors A = (-L, 0, 0), B = (L, 0, 0); x = (d_A^2 - d_B^2) / (4 L) = the particle's exact x (non-periodic).

  1. EX-V2: during the observation phase the table is all zeros (no bias); afterwards the table nodes equal the analytic
     log-sum-exp V (rounding) and between nodes the natural cubic spline error (>= 0.3 nm from the ends) falls ~h^4.
  2. EX-V3: strict Sidecar run == local in-process reference (OPESExpandedMethod, commit after step(1)) bitwise;
     committing at b (lag 0) diverges at the first boundary after the initialisation (negative control).
  3. MD crash with a commit pending at b + 1 (after the initialisation), and a crash inside the observation phase, then
     resume == the uninterrupted run bitwise.
  4. A CV read outside the table grid stops the run with CVOutsideGridError (N1, as METAD / OPES).
"""
import json
import math
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.cpu]
L = 2.0
N, STRIDE, TOTAL, CK = 10, 5, 1000, 5        # segments of 10 steps, a coefficient iteration every 5 samples (PACE 50)
PACE = N * STRIDE
BASE = os.path.join(OUT, "opes_expanded")
ANCHORS = [mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)]


class Crash(Exception):
    pass


OBS = 4      # observation PACE steps: the bias starts at step OBS * PACE + 1


def _cfg(grid=(-1.3, 1.3, 104), cv_range=(-0.7, 0.7), sigma=0.1):
    # grid wider than the umbrella line: the umbrellas push the particle past the barrier (it reached x = 0.99 with
    # a [-0.9, 0.9] grid); U(+-1.3) = 265 kJ/mol is out of reach
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
    b = {"name": "v", "kind": "opes_expanded", "cvs": ["x"], "cv_min": cv_range[0], "cv_max": cv_range[1],
         "sigma": sigma, "add_p0": True, "observation_steps": OBS, "pace": PACE, "temperature": 300.0,
         "grid_min": grid[0], "grid_max": grid[1], "grid_bin": grid[2]}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "opes_expanded",
                                                                    "update_stride": STRIDE}})


def _system():
    from om_sampling.models import DoubleWell2D
    system = DoubleWell2D().create_system()
    for _ in range(2):
        system.addParticle(0.0)
    return system


def _setup(cfg, positions=True, x0=-0.5):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    system = _system()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    vb = PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261118)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(x0, 0.05, -0.03)] + ANCHORS)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, vb, ctx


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


def _trained(cfg, n=300, seed=4):
    """An OPESExpandedMethod after n samples of a random walk of x (initialised, DeltaF moving)."""
    from om_sampling.sidecar.methods.opes_expanded import OPESExpandedMethod
    m = OPESExpandedMethod(cfg, {})
    rng = np.random.default_rng(seed)
    x = -0.5
    for k in range(n):
        x = float(np.clip(x + rng.normal(0, 0.08), -0.95, 0.95))
        m.on_sample({"step": k * N, "sim_time_ps": 0.0, "cv": [0.0, 0.0, x], "update": k % STRIDE == 0,
                     "initial": k == 0})
    return m


# ---- 1. VE-V2
def test_table_vs_analytic():
    """Bound for the nodes: the table stores the analytic values (same summation); OpenMM's spline reproduces its nodes
    to ~1e3 eps max|V|. Between nodes: the natural cubic spline error is O(h^4 V'''') in the interior, so refining the
    grid 2x divides the max interior error by ~16 (asserted >= 8); the 0.3 nm next to the ends carry the natural end
    condition (contract §5 V4) and are reported, not asserted."""
    from om_sampling.sidecar.methods.opes_expanded import OPESExpandedMethod
    m0 = OPESExpandedMethod(_cfg(), {})
    assert set(m0.prepare(0)["v"]) == {0.0}, "the observation phase commits an all-zero table"
    errs = {}
    for nbin in (52, 104):
        cfg = _cfg(grid=(-1.3, 1.3, nbin))
        pa, vb, ctx = _setup(cfg)
        m = _trained(cfg)
        table = m.prepare(0)["v"]
        vb.set_values(ctx, table)
        lo, hi = -1.3, 1.3
        dx = (hi - lo) / nbin
        node_err, interior, edge = [], [], []
        rng = np.random.default_rng(1)
        for i in range(nbin + 1):
            x = lo + i * dx            # the end nodes too: the clamp pulls them 8 ulp inside (|V'| * 8 ulp ~ 1e-14)
            ctx.setPositions([mm.Vec3(x, 0.02, 0.01)] + ANCHORS)
            e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            node_err.append(abs(e - m.bias_value([x])))
        for x in rng.uniform(lo + 1e-6, hi - 1e-6, 400):
            ctx.setPositions([mm.Vec3(x, 0.02, 0.01)] + ANCHORS)
            e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            # interior = >= 0.3 nm from the ends: the natural end condition's error decays by ~(2 - sqrt 3) = 0.27 per
            # cell into the interior (6 cells at 40 bins: 0.27^6 ~ 4e-4 of the edge error), leaving the O(h^4) part
            (edge if (x < lo + 0.3 or x > hi - 0.3) else interior).append(abs(e - m.bias_value([x])))
        vmax = float(np.abs(table).max())
        errs[nbin] = max(interior)
        print(f"\n  nbin {nbin}: |V| <= {vmax:.2f} kJ/mol; nodes max|d| {max(node_err):.1e}; interior max|d| "
              f"{max(interior):.2e}, edge cells {max(edge):.2e}")
        assert m.deltaF is not None and max(node_err) <= 1e3 * EPS64 * vmax
    print(f"  interior error ratio 52 -> 104 bins: {errs[52] / errs[104]:.1f}")
    assert errs[52] / errs[104] >= 8.0


# ---- 2.-4. runs
@pytest.fixture(scope="module")
def ref():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg()
    d = _outdir("S")
    pa, vb, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=vb).run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx)}


def _local_runner(ctx, pa, vb, cfg, outdir, lag):
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.sidecar.methods.opes_expanded import OPESExpandedMethod

    class Local(SegmentRunner):
        def __init__(self):
            super().__init__(ctx, pa, N, outdir, run_id="L", checkpoint_every=CK, config=cfg)
            self.method, self.k, self.pending = OPESExpandedMethod(cfg, {}), 0, None

        def _fresh(self, step):
            # SegmentRunner writes the step-0 row without calling _boundary; the Sidecar runner sends that readout as
            # the initial sample (OPES_EXPANDED skips it, as PLUMED's first step) - feed it here the same way
            out = super()._fresh(step)
            s, t = self._readout()
            self.method.on_sample({"step": step, "sim_time_ps": t, "cv": list(s), "update": True, "initial": True})
            return out

        def _boundary(self, step):
            s, t = self._readout()
            self._append(self.p_colvar, self._format_row(step, t, self.version, s))
            self.k += 1
            update = self.k % STRIDE == 0
            self.method.on_sample({"step": step, "sim_time_ps": t, "cv": list(s), "update": update,
                                   "initial": False})
            if not update:
                return
            vals = self.method.prepare(step)["v"]
            if lag == 0:
                self._commit(vals)
            else:
                self.pending = vals

        def _commit(self, vals):
            # as SidecarRunner._set_target: an unchanged table (the observation phase's zeros) is not committed and
            # does not bump the version
            if list(vals) != list(vb.values):
                vb.set_values(ctx, vals)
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
        pa, vb, ctx = _setup(cfg)
        loc = _local_runner(ctx, pa, vb, cfg, d, lag)
        loc.run(TOTAL)
        out[lag] = (d, _final(ctx), loc.method)
    d1, pv1, m1 = out[1]
    dp = np.abs(ref["pv"][0] - pv1[0]).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d1, "colvar.dat")
    st = json.load(open(os.path.join(ref["dir"], "state.json")))
    side = st["sidecar"]["state"]["lanes"]["method"]["method"]
    same_df = side["deltaF"] == m1.deltaF and side["rct"] == m1.rct
    rows = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")
    print(f"\n  strict Sidecar vs local lag 1: max |dpos| {dp:.1e}, colvar identical {same_colvar}, DeltaF / rct "
          f"identical {same_df} (counter {m1.counter}, max |DeltaF| {max(abs(f) for f in m1.deltaF):.2f}); "
          f"x {rows[:, -1].min():.2f}..{rows[:, -1].max():.2f} nm")
    assert dp == 0 and same_colvar and same_df and max(abs(f) for f in m1.deltaF) > 0.1
    d0, _, _ = out[0]
    rows_0 = np.loadtxt(os.path.join(d0, "colvar.dat"), comments="#")
    diff = np.any(rows[:, 3:] != rows_0[:, 3:], axis=1)
    first = int(rows[np.argmax(diff), 0]) if diff.any() else None
    init = OBS * PACE
    print(f"  negative control, local lag 0: first colvar difference at step {first} (initialisation at {init}; "
          f"before it every table is zero, so lag 0 and lag 1 coincide)")
    assert first == init + N


@pytest.mark.parametrize("crash_at,ck", [(110, 100), (260, 250)])   # inside the observation phase / after the init
def test_md_crash_resume(ref, crash_at, ck):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir(f"S_mdcrash_{crash_at}")
    pa, vb, ctx = _setup(cfg)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=vb).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    assert st["step"] == ck and st["sidecar"]["lag_pending"]["update"]
    del ctx, pa, vb
    pa, vb, ctx = _setup(cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="ignored", checkpoint_every=CK, config=cfg, metad=vb).run(TOTAL)
    p, v = _final(ctx)
    dp, dv = np.abs(ref["pv"][0] - p).max(), np.abs(ref["pv"][1] - v).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d, "colvar.dat")
    print(f"\n  MD crash at {crash_at} + resume: max |dpos| {dp:.1e}, |dvel| {dv:.1e}, colvar identical {same_colvar}")
    assert dp == 0 and dv == 0 and same_colvar


def test_cv_outside_grid_stops_cleanly():
    """Table grid [-0.6, -0.4] (the particle explores about [-0.72, -0.25]): the run stops with CVOutsideGridError at the
    first boundary whose readout lies outside, before the colvar row or the sample of that step (N1)."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.methods.metad import CVOutsideGridError
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    cfg = _cfg(grid=(-0.6, -0.4, 16), cv_range=(-0.55, -0.45), sigma=0.02)
    d = _outdir("S_outside")
    pa, vb, ctx = _setup(cfg)
    r = SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=vb)
    with pytest.raises(CVOutsideGridError) as ei:
        r.run(TOTAL)
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#", ndmin=2)
    stop = int(rows[-1, 0]) + N
    sent = [m["step"] for m in r.client.pending if m["message"] == "CV_SAMPLE"]
    print(f"\n  stopped: {str(ei.value)[:140]}...")
    assert f"at step {stop}" in str(ei.value) and max(sent, default=-1) < stop
    assert np.all((rows[:, -1] >= -0.6) & (rows[:, -1] < -0.4 + 0.0125))
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
