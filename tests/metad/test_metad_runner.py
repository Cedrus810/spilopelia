"""WT-MetaD on path B with the Sidecar (Phase 3 step 1): ala2 phi/psi, CUDA mixed, DeterministicForces, CUDA Graphs.
Contract: docs/physics_contract.md §5 (decision D1: hill b acts from the force at R_{b+1}, as PLUMED).

  1. strict Sidecar MetaD == a local reference written here (MetaDMethod in-process, table committed after step(1))
     bitwise (positions, velocities, colvar); Sidecar hills == local hills exactly. Negative control: the same local
     reference committing at b (lag 0) diverges -- the test can see a one-step timing error.
  2. hill history vs `plumed driver` METAD (same parameters, GRID_*) replayed on the Sidecar's samples: centres and
     heights within the rounding bound of tests/metad/test_metad_grid.py.
  3. the OpenMM table (Continuous2DFunction, Reference platform, double) at every grid node equals the Sidecar grid
     value (layout / axis order / periodic duplicate). Between nodes the OpenMM spline vs the exact kernel sum and vs
     PLUMED's spline is reported (v0.3 §7.2: quantified, not a pass/fail).
  4. restart: MD crash after a checkpoint with a commit pending at b + 1; and a Sidecar crash + relaunch: bitwise == 1.
  5. extension: run(T1) then run(T2) with a fresh runner == run(T2) bitwise (the final checkpoint holds a pending
     commit).
  6. async: versions record produced_at_step <= activation - 1; every update sample deposited one hill.
  Added after the opus review (2026-10-16):
  7. async with a slow analysis lane (the method lane runs ahead of a CHECKPOINT): every Sidecar state the MD
     receives holds exactly the hills up to its own step (P0-1: states were captured by reference); an MD crash +
     resume from such a state deposits every hill exactly once;
  8. a short last segment then an extension (run(510), run(1000)) == run(1000) bitwise; hills stay on the PACE grid
     (P1-1);
  9. negative control: a pending commit whose update_id was tampered with in state.json raises SidecarStateConflict.
"""


import json
import math
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from ala2_case import context
from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu, pytest.mark.crash]
N, STRIDE, TOTAL, CK = 25, 2, 1000, 3       # PACE = N * STRIDE = 50; checkpoints every 75 steps
PACE = N * STRIDE
BASE = os.path.join(OUT, "metad_runner")


class Crash(Exception):
    pass


def _cfg(ala2, sidecar=None):
    from om_sampling.spec import config_from_dict
    d = ala2.config.to_dict()
    d["cvs"] = [c for c in d["cvs"] if c["name"] in ("phi", "psi")]
    d["biases"] = [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.3], "height": 1.2,
                    "pace": PACE, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [60, 50]}]
    d["sidecar"] = dict({"method": "metad", "update_stride": STRIDE}, **(sidecar or {}))
    return config_from_dict(d)


def _setup(ala2, cfg, positions=True):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    system = ala2.make_system()
    pa = PathABias.from_config(cfg, system, ala2.topology)
    mt = PathBMetaD(pa, cfg.biases[0], system)
    ctx = context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    if positions:
        ctx.setPositions(ala2.frames[0] * u.nanometer)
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


def _cmp(ref, d, pv, what, versions=True):
    dp, dv = np.abs(ref["pv"][0] - pv[0]).max(), np.abs(ref["pv"][1] - pv[1]).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d, "colvar.dat")
    same_hills = _read(os.path.join(ref["dir"], "sidecar"), "hills.jsonl") == _read(os.path.join(d, "sidecar"), "hills.jsonl")
    same_versions = (not versions) or _versions(ref["dir"]) == _versions(d)
    print(f"  {what}: max |dpos| {dp:.1e} nm, |dvel| {dv:.1e}, colvar identical {same_colvar}, hills identical "
          f"{same_hills}, versions identical {same_versions}")
    assert dp == 0 and dv == 0 and same_colvar and same_hills and same_versions


def _local_runner(ctx, pa, mt, cfg, outdir, lag):
    """Reference for check 1, written independently of SidecarRunner: MetaDMethod in-process; the table with hill b
    is committed after step(1) (lag 1, D1) or right at b (lag 0, negative control)."""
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


@pytest.fixture(scope="module")
def ref(ala2):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(ala2)
    d = _outdir("S")
    pa, mt, ctx = _setup(ala2, cfg)
    r = SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt)
    r.run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx), "table": list(mt.values)}


def test_strict_equals_local_lag1(ala2, ref):
    cfg = ref["cfg"]
    out = {}
    for lag in (1, 0):
        d = _outdir(f"L{lag}")
        pa, mt, ctx = _setup(ala2, cfg)
        loc = _local_runner(ctx, pa, mt, cfg, d, lag)
        loc.run(TOTAL)
        out[lag] = (d, _final(ctx), loc.method)
    d1, pv1, m1 = out[1]
    dp = np.abs(ref["pv"][0] - pv1[0]).max()
    dv = np.abs(ref["pv"][1] - pv1[1]).max()
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d1, "colvar.dat")
    hills_s = _jsonl(os.path.join(ref["dir"], "sidecar", "hills.jsonl"))
    same_hills = [(h["step"], h["center"], h["height"]) for h in hills_s] == [(s, c, h) for s, _, c, h, _w in m1.hills]
    print(f"\n  strict Sidecar vs local lag 1: max |dpos| {dp:.1e}, |dvel| {dv:.1e}, colvar identical {same_colvar}, "
          f"hills identical {same_hills} ({len(hills_s)} hills, heights {hills_s[-1]['height']:.3f}..{hills_s[0]['height']:.3f})")
    assert dp == 0 and dv == 0 and same_colvar and same_hills
    assert [h["step"] for h in hills_s] == list(range(PACE, TOTAL + 1, PACE))  # no hill at the first step (PLUMED)
    d0, pv0, _ = out[0]
    dp0 = np.abs(ref["pv"][0] - pv0[0]).max()
    rows_s = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")
    rows_0 = np.loadtxt(os.path.join(d0, "colvar.dat"), comments="#")
    first = int(rows_s[np.argmax(np.any(rows_s[:, 3:] != rows_0[:, 3:], axis=1)), 0])
    print(f"  negative control, local lag 0 (hill b already in the force at R_b): max |dpos| {dp0:.2e} nm; first "
          f"colvar difference at step {first} (first hill at {PACE})")
    assert dp0 > 0 and first == PACE + N  # the first boundary after the first hill


@pytest.mark.plumed  # plumed4dev + mpirun (PLUMED host only)
def test_hills_vs_plumed(ref):
    from om_sampling.diagnostics.plumed_driver import metad_replay
    from test_metad_grid import TOL_CENTRE, rounding_bound
    cfg = ref["cfg"]
    bias = cfg.biases[0]
    samples = _jsonl(os.path.join(ref["dir"], "sidecar", "samples.jsonl"))
    steps = [s["step"] for s in samples]
    times = [s["sim_time_ps"] for s in samples]
    cv = np.array([s["cv"] for s in samples])
    pl = metad_replay(os.path.join(ref["dir"], "plumed_replay"), steps, times, cv, ["phi", "psi"],
                      [2 * math.pi] * 2, bias, N, times[1] / N)
    ours = _jsonl(os.path.join(ref["dir"], "sidecar", "hills.jsonl"))
    H = pl["hills"]
    assert len(H) == len(ours)
    dc = np.abs(H[:, 1:3] - np.array([h["center"] for h in ours])).max()
    h = np.array([x["height"] for x in ours])
    rel = (np.abs(H[:, -1] - h) / h).max()
    _, tol_h = rounding_bound(len(ours), 1.2, float(max(np.abs(pl["bias"]).max(), 1.0)), 2, 6.0)
    print(f"\n  {len(ours)} hills vs plumed driver METAD replay: centres max |d| {dc:.1e} rad (bound {TOL_CENTRE:.1e}), "
          f"heights max rel d {rel:.1e} (bound {tol_h:.1e}); PLUMED bias at the last sample {pl['bias'][-1]:.3f} kJ/mol")
    assert dc <= TOL_CENTRE and rel <= tol_h


def test_table_layout_and_interpolation(ref):
    """OpenMM table of the final grid evaluated on a 1-particle Reference system (x, y = phi, psi), double."""
    from om_sampling.sidecar.methods.metad import DP2CUTOFF, STRETCH_A, STRETCH_B, MetaDMethod
    cfg = ref["cfg"]
    p = cfg.biases[0].parameters
    m = MetaDMethod(cfg, {})
    hl = [[h["step"], h["time_ps"], h["center"], h["height"]] for h in _jsonl(os.path.join(ref["dir"], "sidecar", "hills.jsonl"))]
    m.load({"hills": hl[:-1]})  # the hill of the last step (TOTAL) is pending for TOTAL + 1, not committed
    assert np.array_equal(m.grid.table_values(), np.asarray(ref["table"])), "the MD's committed table is the Sidecar grid without the last hill"
    m.load({"hills": hl})
    vals = m.grid.table_values()
    nx, ny = m.grid.table_shape()
    sys_ = mm.System()
    sys_.addParticle(1.0)
    cvf = mm.CustomCVForce("t(cx, cy)")
    for name, expr in (("cx", "x"), ("cy", "y")):
        f = mm.CustomExternalForce(expr)
        f.addParticle(0, [])
        cvf.addCollectiveVariable(name, f)
    cvf.addTabulatedFunction("t", mm.Continuous2DFunction(nx, ny, vals, -math.pi, math.pi, -math.pi, math.pi, True))
    sys_.addForce(cvf)
    ctx = mm.Context(sys_, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))

    def V(x, y):
        ctx.setPositions([mm.Vec3(x, y, 0.0)])
        return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    def dV(x, y):  # the table gradient the MD uses (chain rule through the CVs was validated in G0)
        ctx.setPositions([mm.Vec3(x, y, 0.0)])
        f = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        return -np.array(f[0][:2])

    gx, gy = m.grid.axes
    node = np.array([[V(x, y) - m.grid.value[i + len(gx) * j] for i, x in enumerate(gx)] for j, y in enumerate(gy)])
    vmax = float(np.abs(m.grid.value).max())
    tol = 1e3 * EPS64 * vmax
    print(f"\n  OpenMM table at all {node.size} nodes vs Sidecar grid: max |d| {np.abs(node).max():.1e} kJ/mol "
          f"(Vmax {vmax:.2f}; rounding bound 1e3 eps Vmax = {tol:.1e})")
    assert np.abs(node).max() <= tol

    hills = m.hills
    sig = np.array(p["sigma"])

    def exact(x, grad=False):
        v, g = 0.0, np.zeros(2)
        for _, _, c, h, _w in hills:
            dp = np.array([(x[i] - c[i] + math.pi) % (2 * math.pi) - math.pi for i in range(2)]) / sig
            dp2 = 0.5 * float(dp @ dp)
            if dp2 < DP2CUTOFF:
                e = h * math.exp(-dp2)
                v += STRETCH_A * e + h * STRETCH_B
                g -= STRETCH_A * e * dp / sig
        return g if grad else v

    rng = np.random.default_rng(3)
    pts = rng.uniform(-math.pi, math.pi, size=(400, 2))
    e_omm = np.array([V(*x) - exact(x) for x in pts])
    e_pl = np.array([m.grid.get_value(list(x)) - exact(x) for x in pts])
    g_omm = np.array([dV(*x) - exact(x, True) for x in pts])
    g_pl = np.array([np.array(m.grid.get_value_and_derivatives(list(x))[1]) - exact(x, True) for x in pts])
    gmax = np.abs(np.array([exact(x, True) for x in pts])).max()
    print(f"  between nodes (400 random points), vs the exact truncated-kernel sum: OpenMM periodic spline max |d| "
          f"{np.abs(e_omm).max():.2e} kJ/mol (rms {np.sqrt((e_omm ** 2).mean()):.1e}); PLUMED spline max |d| "
          f"{np.abs(e_pl).max():.2e} (rms {np.sqrt((e_pl ** 2).mean()):.1e}); grid {p['grid_bin']}, sigma {list(sig)}")
    print(f"  dV/ds: OpenMM max |d| {np.abs(g_omm).max():.2e} kJ/mol/rad (rms {np.sqrt((g_omm ** 2).mean()):.1e}); "
          f"PLUMED spline max |d| {np.abs(g_pl).max():.2e} (rms {np.sqrt((g_pl ** 2).mean()):.1e}); "
          f"max |dV/ds| {gmax:.2f}")


def test_md_crash_resume(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_mdcrash")
    pa, mt, ctx = _setup(ala2, cfg)
    crash_at = 175  # last checkpoint 150 = an update boundary: the commit at 151 is pending in the checkpoint

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    lp = st["sidecar"]["lag_pending"]
    print(f"\n  MD crashed at {crash_at}; checkpoint {st['step']}, pending commit {lp}, sidecar state step "
          f"{st['sidecar']['ckpt_step']} with {len(st['sidecar']['state']['lanes']['method']['method']['hills'])} hills")
    assert st["step"] == 150 and lp["update"] and lp["update_id"] is not None
    del ctx, pa, mt
    pa, mt, ctx = _setup(ala2, cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="ignored", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    _cmp(ref, d, _final(ctx), "MD crash + resume (pending commit restored from the Sidecar state)")


def test_sidecar_crash_relaunch(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(ala2, {"inject": {"crash": [{"lane": "method", "step": 250, "incarnation": 1}]}})
    d = _outdir("S_sccrash")
    pa, mt, ctx = _setup(ala2, cfg)
    r = SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt)
    r.run(TOTAL)
    print(f"\n  sidecar crashed at 250: relaunches {r.client.relaunches}, incarnation {r.client.incarnation}")
    assert r.client.relaunches == 1
    _cmp(ref, d, _final(ctx), "Sidecar crash + relaunch + resync")


def test_extension(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_ext")
    pa, mt, ctx = _setup(ala2, cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(500)
    st = json.load(open(os.path.join(d, "state.json")))
    assert st["step"] == 500 and st["sidecar"]["lag_pending"]["update"]
    del ctx, pa, mt
    pa, mt, ctx = _setup(ala2, cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    _cmp(ref, d, _final(ctx), "run(500) then run(1000)")


def test_async(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    delays = [{"lane": "method", "step": s, "seconds": 0.5} for s in (200, 400, 600)]
    cfg = _cfg(ala2, {"inject": {"delay": delays}})
    d = _outdir("A")
    pa, mt, ctx = _setup(ala2, cfg)
    SidecarRunner(ctx, pa, N, d, run_id="A", mode="async", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    recs = _jsonl(os.path.join(d, "bias_versions.jsonl"))
    lags = [(x["step"], x["produced_at_step"]) for x in recs[1:]]
    hills = _jsonl(os.path.join(d, "sidecar", "hills.jsonl"))
    waits = sorted({w["what"] for w in _jsonl(os.path.join(d, "sidecar_sync.jsonl"))})
    print(f"\n  async MetaD: {len(recs)} versions; (activated, produced) first {lags[:4]} ...; hills {len(hills)}; "
          f"MD waits at {waits}")
    assert all(p <= s - 1 for s, p in lags) and len(hills) == TOTAL // PACE
    assert [h["step"] for h in hills] == list(range(PACE, TOTAL + 1, PACE))


def _hill_steps(d):
    return [h["step"] for h in _jsonl(os.path.join(d, "sidecar", "hills.jsonl"))]


def test_async_slow_analysis_states_and_resume(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(ala2, {"inject": {"delay": [{"lane": "analysis", "step": 150, "seconds": 1.5}]}})
    d = _outdir("A_slowan")
    pa, mt, ctx = _setup(ala2, cfg)
    states = []
    crash_at = 900  # after the delayed DONE(150) and later states have reached the MD

    class R(SidecarRunner):
        def _connect(self):  # record every CHECKPOINT_DONE state as it arrives (a resync may use any of them)
            super()._connect()
            real = self.client._handle

            def handle(m):
                if m["message"] == "CHECKPOINT_DONE" and m["session"] == self.client.session:
                    states.append(m["state"])
                real(m)
            self.client._handle = handle

        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="A", mode="async", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    bad = []
    for st in states:
        hs = [h[0] for h in st["lanes"]["method"]["method"]["hills"]]
        if hs != list(range(PACE, st["step"] + 1, PACE)) or st["lanes"]["method"]["logs"]["hills"] != len(hs) \
                or st["lanes"]["analysis"]["stats"]["last_step"] != st["step"]:
            bad.append((st["step"], hs[-3:], st["lanes"]["analysis"]["stats"]["last_step"]))
    print(f"\n  async, analysis lane 1.5 s late at 150: {len(states)} CHECKPOINT_DONE states received, steps "
          f"{sorted({st['step'] for st in states})}; inconsistent: {bad}")
    assert states and not bad
    del ctx, pa, mt
    pa, mt, ctx = _setup(ala2, cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="A", mode="async", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    hs = _hill_steps(d)
    final = json.load(open(os.path.join(d, "state.json")))["sidecar"]["state"]["lanes"]["method"]["method"]["hills"]
    print(f"  MD crash at {crash_at} + resume: hills.jsonl steps each once on the PACE grid: "
          f"{hs == list(range(PACE, TOTAL + 1, PACE))}; final state {len(final)} hills")
    assert hs == list(range(PACE, TOTAL + 1, PACE)) and [h[0] for h in final] == hs


def test_short_segment_extension(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_short")
    pa, mt, ctx = _setup(ala2, cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(510)
    del ctx, pa, mt
    pa, mt, ctx = _setup(ala2, cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    pv = _final(ctx)
    dp, dv = np.abs(ref["pv"][0] - pv[0]).max(), np.abs(ref["pv"][1] - pv[1]).max()
    rows = [l for l in _read(d, "colvar.dat").splitlines(True) if l.startswith("#") or int(l.split()[0]) != 510]
    same_colvar = "".join(rows) == _read(ref["dir"], "colvar.dat")
    print(f"\n  run(510) + run(1000) vs run(1000): max |dpos| {dp:.1e}, |dvel| {dv:.1e}; colvar identical apart from "
          f"the extra row at 510: {same_colvar}; hills {_hill_steps(d) == _hill_steps(ref['dir'])}; versions "
          f"{_versions(d) == _versions(ref['dir'])}")
    assert dp == 0 and dv == 0 and same_colvar and _hill_steps(d) == _hill_steps(ref["dir"])
    assert _versions(d) == _versions(ref["dir"])


def test_pending_commit_conflict(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.runtime.sidecar_client import SidecarStateConflict
    cfg = ref["cfg"]
    d = _outdir("S_conflict")
    pa, mt, ctx = _setup(ala2, cfg)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == 175:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    p = os.path.join(d, "state.json")
    st = json.load(open(p))
    st["sidecar"]["lag_pending"]["update_id"] += 1
    json.dump(st, open(p, "w"))
    del ctx, pa, mt
    pa, mt, ctx = _setup(ala2, cfg, positions=False)
    with pytest.raises(SidecarStateConflict, match="pending commit"):
        SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    print("\n  tampered pending update_id in state.json -> SidecarStateConflict at resume")
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))  # killed: no BYE cleanup
