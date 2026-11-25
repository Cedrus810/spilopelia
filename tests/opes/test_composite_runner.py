"""Sidecar method composite: two OPES_METAD biases in one method (docs/design_multibias.md §2 / §4, TODOLIST 1120-08).

System: the analytic double well of tests/metad/test_metad_nonperiodic.py (DoubleWell2D, particle 0) with two more
anchors on the y axis, CV x = (dA^2 - dB^2) / 4L and y = (dC^2 - dD^2) / 4L (exact), Reference platform. Bias "ox" =
OPES on x with PACE = segment * stride, bias "oy" = OPES on y with PACE 2x that (§4 item 3: different paces).

  1. strict composite run == a local reference that knows nothing of CompositeMethod: two independent OPESMethods,
     each fed only at the update samples that are multiples of its pace, two PathBMetaD tables committed after
     step(1) (D1): positions / velocities bitwise, colvar identical, each component's kernels identical (and logged
     in hills_<bias>.jsonl);
  2. the kernel steps: ox at every PACE, oy at every 2 PACE;
  3. MD crash with a pending commit + resume == the uninterrupted run bitwise (§4 item 4);
  4. each component's kernels vs `plumed driver` OPES_METAD replayed on that component's samples alone (§4 item 5;
     independent PLUMED actions without EXTRA_BIAS weight with their own bias only, OPESmetad.cpp:1013-1015);
  5. refusals: two table biases without method composite; a pace that is not a multiple of segment * stride;
  6. frozen component (sidecar.frozen_after_step, design §2 "冻结"): oy frozen after step 300 deposits at 100, 200,
     300 only, ox goes on; up to step 400 (oy's next deposit would act from 401) colvar and ox's kernels equal the
     unfrozen run bitwise; MD crash + resume of the frozen run == uninterrupted; the frozen step is in the identity
     and the state, and a resume with another frozen step or a non-component name is refused.
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "metad"))
from test_metad_nonperiodic import Crash, L, _final, _jsonl, _read, _system  # noqa: E402

pytestmark = [pytest.mark.plumed]
N, STRIDE, TOTAL, CK = 25, 2, 1000, 3
PACE = N * STRIDE
BASE = os.path.join(OUT, "composite_runner")


def _cfg(pace_y=2 * PACE, method="composite", frozen=None):
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "dC", "kind": "distance", "atoms": [3, 0]}, {"name": "dD", "kind": "distance", "atoms": [4, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]},
           {"name": "y", "kind": "combine", "args": ["dC", "dD"], "coefficients": [c, -c], "powers": [2, 2]}]
    common = {"barrier": 20.0, "temperature": 300.0, "grid_bin": [80]}
    bx = {"name": "ox", "kind": "opes_metad", "cvs": ["x"], "sigma": [0.05], "pace": PACE, "grid_min": [-1.0],
          "grid_max": [1.0], **common}
    by = {"name": "oy", "kind": "opes_metad", "cvs": ["y"], "sigma": [0.04], "pace": pace_y, "grid_min": [-1.0],
          "grid_max": [1.0], **common}
    sc = {"method": method, "update_stride": STRIDE}
    if frozen is not None:
        sc["frozen_after_step"] = frozen
    return config_from_dict({"cvs": cvs, "biases": [bx, by], "sidecar": sc})


def _setup(cfg, positions=True):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD, PathBMulti
    system = _system(n_extra=2)
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    mt = PathBMulti([PathBMetaD(pa, b, system, cuda_graphs=False, force_group=1) for b in cfg.biases])
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261123)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(-0.5, 0.05, 0.0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0), mm.Vec3(0, -L, 0),
                          mm.Vec3(0, L, 0)])
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, mt, ctx


def _outdir(name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def _klog(d, bias):
    return [(h["step"], h["center"], h["sigma"], h["height"], h["logweight"])
            for h in _jsonl(os.path.join(d, "sidecar", f"hills_{bias}.jsonl"))]


@pytest.fixture(scope="module")
def ref():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg()
    d = _outdir("S")
    pa, mt, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx)}


def _local(cfg, d):
    """Independent of CompositeMethod / SidecarRunner's method wiring: two OPESMethods in-process."""
    from dataclasses import replace
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.sidecar.methods.opes import OPESMethod
    pa, mt, ctx = _setup(cfg)
    ms = {b.name: OPESMethod(replace(cfg, biases=[b]), {}) for b in cfg.biases}
    paces = {b.name: b.parameters["pace"] for b in cfg.biases}

    class Local(SegmentRunner):
        def __init__(self):
            super().__init__(ctx, pa, N, d, run_id="L", checkpoint_every=CK, config=cfg)
            self.k, self.pending = 0, None
            for name, m in ms.items():
                mt.component(name).set_values(ctx, m.prepare(0)[name])

        def _boundary(self, step):
            s, t = self._readout()
            self._append(self.p_colvar, self._format_row(step, t, self.version, s))
            self.k += 1
            if self.k % STRIDE:
                return
            pend = {}
            for name, m in ms.items():
                if step % paces[name] == 0:
                    m.on_sample({"step": step, "sim_time_ps": t, "cv": list(s), "update": True, "initial": False})
                    pend[name] = m.prepare(step)[name]
            self.pending = pend

        def _advance(self, n):
            if not self.pending:
                self.integrator.step(n)
                return
            self.integrator.step(1)
            for name, vals in self.pending.items():
                mt.component(name).set_values(ctx, vals)
            self.version += 1
            self.pending = None
            if n > 1:
                self.integrator.step(n - 1)
    loc = Local()
    loc.run(TOTAL)
    return loc, ms, _final(ctx)


def test_strict_equals_local(ref):
    cfg = ref["cfg"]
    d = _outdir("L")
    loc, ms, pv = _local(cfg, d)
    dp = max(np.abs(ref["pv"][0] - pv[0]).max(), np.abs(ref["pv"][1] - pv[1]).max())
    same_colvar = _read(ref["dir"], "colvar.dat") == _read(d, "colvar.dat")
    same = {}
    for name, m in ms.items():
        same[name] = _klog(ref["dir"], name) == [(h["step"], h["center"], h["sigma"], h["height"], h["logweight"])
                                                  for h in m.new_hills]
    rows = np.loadtxt(os.path.join(ref["dir"], "colvar.dat"), comments="#")
    kx, ky = _klog(ref["dir"], "ox"), _klog(ref["dir"], "oy")
    print(f"\n  composite strict vs two independent OPESMethods: max |d pos/vel| {dp:.1e}, colvar identical "
          f"{same_colvar}, kernels identical {same}; ox {len(kx)} kernels, oy {len(ky)}; x {rows[:, -2].min():.3f}.."
          f"{rows[:, -2].max():.3f}, y {rows[:, -1].min():.3f}..{rows[:, -1].max():.3f} nm")
    assert dp == 0 and same_colvar and all(same.values())
    assert [k[0] for k in kx] == list(range(PACE, TOTAL + 1, PACE))
    assert [k[0] for k in ky] == list(range(2 * PACE, TOTAL + 1, 2 * PACE))
    vers = _jsonl(os.path.join(ref["dir"], "bias_versions.jsonl"))
    assert set(vers[-1]["tables"]) == {"ox", "oy"}   # the version record names both components


def test_md_crash_resume(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_mdcrash")
    pa, mt, ctx = _setup(cfg)
    crash_at = 175   # last checkpoint 150 = an update boundary of ox only (oy at 200): its commit at 151 is pending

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
    pv = _final(ctx)
    dp = max(np.abs(ref["pv"][0] - pv[0]).max(), np.abs(ref["pv"][1] - pv[1]).max())
    same = _read(ref["dir"], "colvar.dat") == _read(d, "colvar.dat") and all(
        _klog(ref["dir"], b) == _klog(d, b) for b in ("ox", "oy"))
    print(f"\n  MD crash at 175 (pending commit of ox) + resume: max |d pos/vel| {dp:.1e}, colvar and kernels identical "
          f"{same}")
    assert dp == 0 and same


def test_components_vs_plumed(ref):
    """Each component's kernels vs `plumed driver` OPES_METAD on its own update samples; tolerance as
    test_opes_replay (10x the rounding noise of reversed kernel sums, floor 64 eps)."""
    from dataclasses import replace
    from om_sampling.diagnostics.plumed_driver import opes_replay
    from om_sampling.sidecar.methods.opes import OPESMethod
    from test_opes_replay import _Reversed
    cfg, d = ref["cfg"], ref["dir"]
    samples = _jsonl(os.path.join(d, "sidecar", "samples.jsonl"))
    for col, b in ((4, cfg.biases[0]), (5, cfg.biases[1])):
        pace = b.parameters["pace"]
        upd = [s for s in samples if s["step"] % pace == 0]
        steps = [s["step"] for s in upd]
        times = [s["sim_time_ps"] for s in upd]
        cv = np.array([[s["cv"][col]] for s in upd])
        pl = opes_replay(os.path.join(d, f"plumed_replay_{b.name}"), steps, times, cv, [b.cvs[0]], [0.0], b, pace,
                         times[1] / pace)
        ours = np.array([[k[1][0], k[2][0], k[3], k[4]] for k in _klog(d, b.name)])
        sub = replace(cfg, biases=[b])

        def feed(cls):
            m = cls(sub, {})
            for s in upd:
                m.on_sample(dict(s, update=True, initial=s["step"] == 0))
            return np.array([[h["center"][0], h["sigma"][0], h["height"], h["logweight"]] for h in m.new_hills])
        plain, rev = feed(OPESMethod), feed(_Reversed)
        P = pl["kernels"][:, 1:]
        assert P.shape == ours.shape and np.array_equal(plain, ours)
        dc = float(np.abs(P[:, 0] - ours[:, 0]).max())
        rel_h = float((np.abs(P[:, 2] - ours[:, 2]) / ours[:, 2]).max())
        tol_h = max(10 * float((np.abs(rev[:, 2] - plain[:, 2]) / plain[:, 2]).max()), 64 * EPS64)
        rel_s = float((np.abs(P[:, 1] - ours[:, 1]) / ours[:, 1]).max())
        tol_s = max(10 * float((np.abs(rev[:, 1] - plain[:, 1]) / plain[:, 1]).max()), 64 * EPS64)
        print(f"\n  {b.name}: {len(ours)} kernels vs plumed driver OPES_METAD (PACE {pace}): centres max |d| {dc:.1e}, "
              f"sigma rel {rel_s:.1e} (tol {tol_s:.1e}), heights rel {rel_h:.1e} (tol {tol_h:.1e})")
        assert dc == 0.0 and rel_s <= tol_s and rel_h <= tol_h


def test_refusals():
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    with pytest.raises(ValueError, match="sidecar method composite"):
        Job._check_bias_kinds(_cfg(method="opes"))
    cfg = _cfg(pace_y=PACE + N)   # 75: not a multiple of 50
    pa, mt, ctx = _setup(cfg)
    with pytest.raises(ValueError, match="not a multiple"):
        SidecarRunner(ctx, pa, N, _outdir("bad_pace"), run_id="B", checkpoint_every=CK, config=cfg, metad=mt).run(PACE)
    print("\n  refused: two table biases without composite; a component pace 75 with segment 25 x stride 2")


FROZEN = 3 * 2 * PACE   # oy (pace 100) deposits at 100, 200, 300, then stays


def _rows(d, upto):
    return [r for r in _read(d, "colvar.dat").splitlines() if r and not r.startswith("#") and int(r.split()[0]) <= upto]


def test_frozen_component(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(frozen={"oy": FROZEN})
    d = _outdir("F")
    pa, mt, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="F", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    pv_f = _final(ctx)
    kx, ky = _klog(d, "ox"), _klog(d, "oy")
    kx0 = _klog(ref["dir"], "ox")
    upto = FROZEN + 2 * PACE   # 400: the first step at which the unfrozen oy deposits and the frozen one does not
    same_before = _rows(d, upto) == _rows(ref["dir"], upto) and [k for k in kx if k[0] <= upto] == \
        [k for k in kx0 if k[0] <= upto]
    ident = json.load(open(os.path.join(d, "identity.json")))
    print(f"\n  frozen oy after {FROZEN}: oy kernels at {[k[0] for k in ky]}, ox {len(kx)} kernels; colvar and ox "
          f"kernels up to {upto} equal the unfrozen run {same_before}; identity oy frozen_after_step "
          f"{ident['biases']['oy'].get('frozen_after_step')}")
    assert [k[0] for k in ky] == list(range(2 * PACE, FROZEN + 1, 2 * PACE))
    assert [k[0] for k in kx] == list(range(PACE, TOTAL + 1, PACE))
    assert same_before and _rows(d, TOTAL) != _rows(ref["dir"], TOTAL)
    assert ident["biases"]["oy"]["frozen_after_step"] == FROZEN and "frozen_after_step" not in ident["biases"]["ox"]

    # MD crash after the freeze (last checkpoint 450, ox's commit pending) + resume == the uninterrupted frozen run
    d2 = _outdir("F_mdcrash")
    pa, mt, ctx = _setup(cfg)
    crash_at = 475

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d2, run_id="F", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    del ctx, pa, mt
    pa, mt, ctx = _setup(cfg, positions=False)
    SidecarRunner(ctx, pa, N, d2, run_id="ignored", checkpoint_every=CK, config=cfg, metad=mt).run(TOTAL)
    pv = _final(ctx)
    dp = max(np.abs(pv_f[0] - pv[0]).max(), np.abs(pv_f[1] - pv[1]).max())
    same = _read(d, "colvar.dat") == _read(d2, "colvar.dat") and all(_klog(d, b) == _klog(d2, b) for b in ("ox", "oy"))
    print(f"  frozen run, MD crash at {crash_at} + resume: max |d pos/vel| {dp:.1e}, colvar and kernels identical {same}")
    assert dp == 0 and same

    # a resume with another frozen step is refused (identity), as is a name that is not a component
    pa, mt, ctx = _setup(_cfg(frozen={"oy": FROZEN + 2 * PACE}), positions=False)
    with pytest.raises(ValueError, match="frozen_after_step"):
        SidecarRunner(ctx, pa, N, d2, run_id="x", checkpoint_every=CK, config=_cfg(frozen={"oy": FROZEN + 2 * PACE}),
                      metad=mt).run(TOTAL + PACE)
    pa, mt, ctx = _setup(_cfg(frozen={"nope": 10}))
    with pytest.raises(ValueError, match="not components"):
        SidecarRunner(ctx, pa, N, _outdir("F_bad"), run_id="x", checkpoint_every=CK, config=_cfg(frozen={"nope": 10}),
                      metad=mt).run(PACE)
    print("  refused: resume with frozen_after_step changed; a frozen name that is not a component")
