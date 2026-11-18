"""PB-V2 / PB-V3 (docs/design_pbmetad.md §4): PathBPBMetaD (the MD-side log-sum-exp combiner) and the strict Sidecar
run with method pbmetad. Reference platform, no GPU, TorchForce on CPU.

System: the analytic double well of src/om_sampling/models (particle 0; U = B((x/a)^2 - 1)^2 + 0.5 k (y^2 + z^2))
plus three fixed anchors (mass 0): A = (-L, 0, 0), B = (L, 0, 0), R = (-L, 1, 0). Two CVs of different periodicity,
which PBMetaD allows (each family has its own 1-D table):
  x = (d_A^2 - d_B^2) / (4 L)   (COMBINE of two distances, = the particle's exact x; non-periodic, grid [-1, 1])
  t = TORSION(R, A, B, particle) (the particle's angle around the x axis; periodic, grid [-pi, pi])

  1. PB-V2: energy / force of group 1 vs an independent evaluation (scipy splines of each family's nodes, natural with
     the clamp for x and periodic for t, combined by a numerically stable log-sum-exp; the CV gradients by central
     differences of the float64 readout); the bmin shift keeps tables of ~800 kT finite where the unshifted formula
     underflows.
  2. PB-V3: strict Sidecar run == a local in-process reference (PBMetaDMethod, commit after step(1)) bitwise; the same
     reference committing at b diverges at the first boundary after the first hills (negative control).
  3. MD crash with a commit pending at b + 1, then resume == the uninterrupted run bitwise.
  4. A CV read outside its grid stops the run with CVOutsideGridError before anything of that step is written or sent.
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

pytestmark = [pytest.mark.cpu]
L = 2.0
N, STRIDE, TOTAL, CK = 25, 2, 1000, 3         # PACE 50, checkpoints every 75 steps (as tests/metad)
PACE = N * STRIDE
XGRID, TBIN = (-1.0, 1.0, 80), 60
T = 300.0
BASE = os.path.join(OUT, "pbmetad")


class Crash(Exception):
    pass


def _cfg(xgrid=XGRID, sigma=(0.05, 0.3)):
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]},
           {"name": "t", "kind": "torsion", "atoms": [3, 1, 2, 0]}]
    b = {"name": "pb", "kind": "pbmetad", "cvs": ["x", "t"], "sigma": list(sigma), "height": 1.0, "pace": PACE,
         "biasfactor": 8.0, "temperature": T, "grid_min": [xgrid[0], "-pi"], "grid_max": [xgrid[1], "pi"],
         "grid_bin": [xgrid[2], TBIN]}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "pbmetad", "update_stride": STRIDE}})


def _system():
    from om_sampling.models import DoubleWell2D
    system = DoubleWell2D().create_system()
    for _ in range(3):
        system.addParticle(0.0)
    return system


ANCHORS = [mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0), mm.Vec3(-L, 1.0, 0)]


def _setup(cfg, positions=True, x0=-0.5):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBPBMetaD
    system = _system()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    pb = PathBPBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261118)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(x0, 0.15, -0.1)] + ANCHORS)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, pb, ctx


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


def _filled_method(cfg, n=150, seed=5):
    """A PBMetaDMethod with hills from a random walk of (x, t) (the CV vector of the config: dA, dB, x, t)."""
    from om_sampling.sidecar.methods.pbmetad import PBMetaDMethod
    m = PBMetaDMethod(cfg, {})
    rng = np.random.default_rng(seed)
    xs = np.clip(np.cumsum(rng.normal(0, 0.08, n)) * 0.5 - 0.3, -0.95, 0.95)
    ts = (np.cumsum(rng.normal(0, 0.4, n)) + math.pi) % (2 * math.pi) - math.pi
    for k in range(n):
        m.on_sample({"step": k * PACE, "sim_time_ps": 0.0, "cv": [0.0, 0.0, float(xs[k]), float(ts[k])],
                     "update": True, "initial": k == 0})
    return m


def _lse(v, kbt):
    v = np.asarray(v, dtype=np.float64)
    b = v.min()
    return b - kbt * math.log(np.mean(np.exp(-(v - b) / kbt)))


# ---- 1. PB-V2
def test_combiner_energy_force():
    """Bound (global rule §8). Readouts: x carries <= 8 eps (L + |x|)^2/(4L) (tests/metad V1), the torsion a few ulp
    of pi; the tables round like V1 (1e3 eps of max |V|, |V'|); the log-sum-exp adds O(N) flops on numbers <= Vmax + kT.
    E: sum_i max|V_i'| ds_i + 1e3 eps (Vmax + kT). F (particle 0): the reference's CV gradients come from central
    differences with h = 1e-6 nm, error <= 4 eps pi / h + h^2 |t'''| / 6 with |t'''| <= 2 / r^3 (r >= 0.1 nm from the
    axis, enforced), times max |dV/ds|; plus 1e3 eps (max|V'| + 3 nm max|V''|) as V1. A wrong softmax (equal weights)
    or a missing clamp moves E / F by >> 100x the bound (negative control: equal weights)."""
    cfg = _cfg()
    pa, pb, ctx = _setup(cfg)
    m = _filled_method(cfg)
    table = m.prepare(0)["pb"]
    pb.set_values(ctx, table)
    kbt = pb.kbt
    nodes = [np.linspace(XGRID[0], XGRID[1], pb.sizes[0]), np.linspace(-math.pi, math.pi, pb.sizes[1])]
    vals = [np.array(table[pb.offsets[i]:pb.offsets[i] + pb.sizes[i]]) for i in range(2)]
    spl = [CubicSpline(nodes[0], vals[0], bc_type="natural"), CubicSpline(nodes[1], vals[1], bc_type="periodic")]
    m8 = 8 * math.ulp(1.0)
    lo, hi = XGRID[0] + m8, XGRID[1] - m8

    def fam(s):          # (V_i, dV_i/ds_i) at the readout s = (x, t); x clamped as the MD's argument
        xc = min(max(s[0], lo), hi)
        return [float(spl[0](xc)), float(spl[1](s[1]))], [float(spl[0](xc, 1)) if lo < s[0] < hi else 0.0,
                                                           float(spl[1](s[1], 1))]

    def cvs(p):
        return pa.evaluate_cvs(np.array([p] + [[a.x, a.y, a.z] for a in ANCHORS]), None)[[2, 3]]

    rng = np.random.default_rng(7)
    h = 1e-6
    e_err, f_err, eq_err, gmax = [], [], [], 1.0
    for _ in range(200):
        while True:
            p = np.array([rng.uniform(-1.2, 1.2), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)])
            if math.hypot(p[1], p[2]) >= 0.1:
                break
        ctx.setPositions([mm.Vec3(*p)] + ANCHORS)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[0]
        s = cvs(p)
        v, dv = fam(s)
        w = np.exp(-(np.array(v) - min(v)) / kbt)
        w /= w.sum()
        grad = np.zeros((2, 3))
        for k in range(3):
            dp = np.zeros(3)
            dp[k] = h
            grad[:, k] = (cvs(p + dp) - cvs(p - dp)) / (2 * h)
        f_ref = -(w[0] * dv[0] * grad[0] + w[1] * dv[1] * grad[1])
        e_err.append(abs(e - _lse(v, kbt)))
        f_err.append(float(np.abs(f - f_ref).max()))
        eq_err.append(abs(e - float(np.mean(v))))            # negative control: equal weights instead of softmax
        gmax = max(gmax, abs(dv[0]), abs(dv[1]))
    vmax = float(max(np.abs(vals[0]).max(), np.abs(vals[1]).max()))
    d1 = max(float(np.abs(spl[i](nodes[i], 1)).max()) for i in range(2))
    d2 = max(float(np.abs(spl[i](nodes[i], 2)).max()) for i in range(2))
    dx = 8 * EPS64 * (L + 1.3) ** 2 / (4 * L)
    tol_e = d1 * (dx + 8 * EPS64 * math.pi) + 1e3 * EPS64 * (vmax + kbt)
    g_err = 4 * EPS64 * math.pi / h + h * h * 2 / (6 * 0.1 ** 3)
    tol_f = 3 * gmax * g_err + 1e3 * EPS64 * (d1 + d2 * 3.0)
    print(f"\n  combiner: 200 points, Vmax {vmax:.2f} kJ/mol, max|dV/ds| {gmax:.1f}; E max|d| {max(e_err):.1e} "
          f"(bound {tol_e:.1e}); F max|d| {max(f_err):.1e} (bound {tol_f:.1e}); equal-weights control "
          f"{max(eq_err):.1e}")
    assert max(e_err) <= tol_e and max(f_err) <= tol_f
    assert max(eq_err) > 100 * tol_e


def test_shift_keeps_large_tables_finite():
    """Tables near 2000 kJ/mol (~800 kT) in every family: exp(-V/kT) underflows to 0 in double, so the unshifted
    -kT log(mean exp(-V/kT)) is inf; the bmin-shifted expression (PLUMED's arithmetic) stays finite and equal to the
    stable log-sum-exp."""
    cfg = _cfg()
    pa, pb, ctx = _setup(cfg)
    rng = np.random.default_rng(3)
    big = []
    for i in range(2):
        v = 2000.0 + 5.0 * np.cos(np.linspace(0, 2 * math.pi, pb.sizes[i])) + rng.uniform(0, 1e-3, pb.sizes[i])
        if i == 1:
            v[-1] = v[0]  # periodic family: first and last node coincide
        big += list(v)
    pb.set_values(ctx, big)
    ctx.setPositions([mm.Vec3(0.2, 0.3, 0.1)] + ANCHORS)
    e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    with np.errstate(divide="ignore", over="ignore"):
        naive = -pb.kbt * np.log(np.mean(np.exp(-np.array([2000.0, 2000.0]) / pb.kbt)))
    print(f"\n  large tables: MD energy {e:.6f} kJ/mol; unshifted formula at V = 2000: {naive}")
    assert math.isfinite(e) and 1990.0 < e < 2010.0 and not math.isfinite(naive)


# ---- 2.-4. runs
@pytest.fixture(scope="module")
def ref():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg()
    d = _outdir("S")
    pa, pb, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx)}


def _local_runner(ctx, pa, pb, cfg, outdir, lag):
    """Independent of SidecarRunner: PBMetaDMethod in-process; hills of b committed after step(1) (lag 1) or at b."""
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.sidecar.methods.pbmetad import PBMetaDMethod

    class Local(SegmentRunner):
        def __init__(self):
            super().__init__(ctx, pa, N, outdir, run_id="L", checkpoint_every=CK, config=cfg)
            self.method, self.k, self.pending = PBMetaDMethod(cfg, {}), 0, None

        def _boundary(self, step):
            s, t = self._readout()
            self._append(self.p_colvar, self._format_row(step, t, self.version, s))
            self.k += 1
            if self.k % STRIDE:
                return
            self.method.on_sample({"step": step, "sim_time_ps": t, "cv": list(s), "update": True, "initial": False})
            if lag == 0:
                self._commit(self.method.prepare(step)["pb"])
            else:
                self.pending = self.method.prepare(step)["pb"]

        def _commit(self, vals):
            pb.set_values(ctx, vals)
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
        pa, pb, ctx = _setup(cfg)
        loc = _local_runner(ctx, pa, pb, cfg, d, lag)
        loc.run(TOTAL)
        out[lag] = (d, _final(ctx), loc.method)
    d1, pv1, m1 = out[1]
    dp = np.abs(ref["pv"][0] - pv1[0]).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d1, "colvar.dat")
    hills_s = _jsonl(os.path.join(ref["dir"], "sidecar", "hills.jsonl"))
    same_hills = [(h["step"], h["family"], h["center"], h["height"]) for h in hills_s] == \
        [(s, f, c, h) for s, _t, f, c, h, _w in m1.hills]
    rows = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")
    print(f"\n  strict Sidecar vs local lag 1: max |dpos| {dp:.1e}, colvar identical {same_colvar}, hills identical "
          f"{same_hills} ({len(hills_s)} hills, heights {min(h['height'] for h in hills_s):.3f}.."
          f"{max(h['height'] for h in hills_s):.3f}); x {rows[:, -2].min():.2f}..{rows[:, -2].max():.2f} nm, "
          f"t {rows[:, -1].min():.2f}..{rows[:, -1].max():.2f} rad")
    assert dp == 0 and same_colvar and same_hills
    assert sorted({h["step"] for h in hills_s}) == list(range(PACE, TOTAL + 1, PACE))
    assert {h["family"] for h in hills_s} == {0, 1}
    d0, _, _ = out[0]
    rows_0 = np.loadtxt(os.path.join(d0, "colvar.dat"), comments="#")
    diff = np.any(rows[:, 3:] != rows_0[:, 3:], axis=1)
    first = int(rows[np.argmax(diff), 0]) if diff.any() else None
    print(f"  negative control, local lag 0: first colvar difference at step {first} (first hills at {PACE})")
    assert first == PACE + N


def test_md_crash_resume(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_mdcrash")
    pa, pb, ctx = _setup(cfg)
    crash_at = 175  # last checkpoint 150 = an update boundary: the commit at 151 is pending in the checkpoint

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    assert st["step"] == 150 and st["sidecar"]["lag_pending"]["update"]
    del ctx, pa, pb
    pa, pb, ctx = _setup(cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="ignored", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    p, v = _final(ctx)
    dp, dv = np.abs(ref["pv"][0] - p).max(), np.abs(ref["pv"][1] - v).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d, "colvar.dat")
    same_hills = _read(os.path.join(ref["dir"], "sidecar"), "hills.jsonl") == _read(os.path.join(d, "sidecar"),
                                                                                     "hills.jsonl")
    print(f"\n  MD crash + resume: max |dpos| {dp:.1e}, |dvel| {dv:.1e}, colvar identical {same_colvar}, hills "
          f"identical {same_hills}")
    assert dp == 0 and dv == 0 and same_colvar and same_hills


def test_cv_outside_grid_stops_cleanly():
    """x grid [-0.6, -0.4] (the particle explores x in about [-0.64, -0.33] in the reference run): it starts at
    x = -0.5 and soon leaves the grid. The run stops with CVOutsideGridError at
    the first boundary whose readout lies outside, before the colvar row or the sample of that step."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.methods.metad import CVOutsideGridError
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    cfg = _cfg(xgrid=(-0.6, -0.4, 16), sigma=(0.02, 0.3))
    d = _outdir("S_outside")
    pa, pb, ctx = _setup(cfg)
    r = SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=pb)
    with pytest.raises(CVOutsideGridError) as ei:
        r.run(TOTAL)
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#", ndmin=2)
    p_st = os.path.join(d, "state.json")   # absent if the stop comes before the first checkpoint: resume = fresh start
    ck = json.load(open(p_st))["step"] if os.path.exists(p_st) else -1
    stop = int(rows[-1, 0]) + N
    sent = [m["step"] for m in r.client.pending if m["message"] == "CV_SAMPLE"]
    print(f"\n  stopped: {str(ei.value)[:150]}...\n  last colvar row step {int(rows[-1, 0])} (x {rows[-1, -2]:.3f}), "
          f"checkpoint {ck if ck >= 0 else 'none yet'}, relaunches {r.client.relaunches}")
    assert f"at step {stop}" in str(ei.value) and "CV x" in str(ei.value)
    assert np.all((rows[:, -2] >= -0.6) & (rows[:, -2] < -0.4 + 0.0125))
    assert r.client.relaunches == 0 and ck <= stop and max(sent, default=-1) < stop
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
