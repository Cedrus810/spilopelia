"""Several walkers on sidecar method composite (docs/design_multibias.md §3a, TODOLIST 1120-08; contract §5.1f): 2 ala2
walkers as separate processes started by runtime.multiwalker.run_walkers (tests/metad/mw_walker.py builds a PathBMulti
for method composite), CUDA mixed, DeterministicForces. Components: "op" = OPES_METAD on phi (PACE = segment x stride),
"mp" = well-tempered METAD on psi (PACE 2x that).

  1. strict == a local reference that knows nothing of CompositeMethod: both walkers' Contexts in this process, an
     OPESMethod and a MetaDMethod, each given the round (walker order, rescale=True) only at steps that are multiples
     of its PACE, tables committed after step(1) (D1): every walker's positions / velocities bitwise; each
     component's kernels (hills_<bias>.jsonl) identical to its reference method's;
  2. each component vs `plumed driver --multi 2` on the run's samples: op vs OPES_METAD WALKERS_MPI (tolerance as
     test_composite_runner: 10x the reversed-kernel-sum noise, floor 64 eps), mp vs METAD WALKERS_MPI (centres
     identical, heights within test_metad_grid.rounding_bound);
  3. walker 1's MD crashes after its checkpoint, the same command resumes both walkers: bitwise == 1;
  4. a frozen component (sidecar.frozen_after_step) takes no walker's samples after its step (CompositeMethod.on_round
     on synthetic rounds; no GPU);
  5. the same with op frozen after step 300 in the real multi-walker run (user 2026-11-25 "直接 <gpu-host-a> 验收吧"): strict ==
     the local reference with the same freeze, bitwise; walker crash + resume of the frozen run bitwise; async: every
     (step, walker) deposits once in each component (op only up to 300), every commit produced <= activation - 1.
The api / MOLINK multi-walker Jobs: tests/api/test_api.py, tests/molink/test_molink_composite.py.
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import pytest

from conftest import EPS64, OUT

HERE = os.path.dirname(os.path.abspath(__file__))
MW = os.path.join(HERE, "..", "metad", "mw_walker.py")
NW, N, STRIDE, TOTAL, CK = 2, 25, 2, 600, 3   # N, CK must equal mw_walker's
PACE = N * STRIDE
BASE = os.path.join(OUT, "composite_mw")


def _cfg_dict(ala2, sidecar=None):
    d = ala2.config.to_dict()
    d["cvs"] = [c for c in d["cvs"] if c["name"] in ("phi", "psi")]
    d["biases"] = [{"name": "op", "kind": "opes_metad", "cvs": ["phi"], "sigma": [0.35], "barrier": 30.0,
                    "pace": PACE, "temperature": 300.0, "grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [60]},
                   {"name": "mp", "kind": "metad", "cvs": ["psi"], "sigma": [0.3], "height": 1.2, "pace": 2 * PACE,
                    "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi"], "grid_max": ["pi"],
                    "grid_bin": [50]}]
    d["sidecar"] = dict({"method": "composite", "update_stride": STRIDE, "walkers": NW}, **(sidecar or {}))
    return d


def _launch(ala2, name, sidecar=None, mode="strict", crash=None, fresh=True):
    from om_sampling.runtime.multiwalker import run_walkers
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import config_from_dict, dump_config
    out = os.path.join(BASE, name)
    if fresh:
        shutil.rmtree(out, ignore_errors=True)
        remove_workdir(default_workdir(os.path.join(out, "sidecar")))
    os.makedirs(out, exist_ok=True)
    cfg = config_from_dict(_cfg_dict(ala2, sidecar))
    p_cfg = os.path.join(out, "config.yaml")
    dump_config(cfg, p_cfg)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (os.path.join(HERE, "..", "..", "src"),
                                                         os.environ.get("PYTHONPATH")) if p))

    def argv(k, ep, resume):
        a = [sys.executable, MW, "--config", p_cfg, "--outdir", os.path.join(out, f"w{k}"),
             "--walker-id", str(k), "--endpoint", ep, "--total", str(TOTAL), "--mode", mode]
        if resume is not None:
            a += ["--resume-from", str(resume)]
        if crash and crash[0] == k:
            a += ["--crash-at", str(crash[1])]
        return a
    rc = run_walkers(cfg, NW, out, argv, run_id="mw", env=env, log=lambda m: print(f"  [launcher] {m}", flush=True))
    return out, rc


def _final(out):
    return [(np.load(os.path.join(out, f"w{k}", "final_pos.npy")), np.load(os.path.join(out, f"w{k}", "final_vel.npy")))
            for k in range(NW)]


def _hills(out, bias):
    return [json.loads(l) for l in open(os.path.join(out, "sidecar", f"hills_{bias}.jsonl"))]


def _key_op(h):
    return (h["step"], h["walker"], h["center"], h["height"], h["logweight"])


def _norm(h):
    """A hills-log record as a comparable tuple (dict records: sorted items; list records: as is)."""
    return json.dumps(h, sort_keys=True)


def _local(ala2, frozen=None):
    sys.path.insert(0, os.path.dirname(MW))
    import mw_walker
    from dataclasses import replace
    from om_sampling.sidecar.methods.metad import MetaDMethod
    from om_sampling.sidecar.methods.opes import OPESMethod
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict(_cfg_dict(ala2))
    frozen = dict(frozen or {})
    ws = [mw_walker.setup(ala2, cfg, k) for k in range(NW)]
    ops = {"op": OPESMethod, "mp": MetaDMethod}
    ms = {b.name: ops[b.name](replace(cfg, biases=[b]), {}) for b in cfg.biases}
    paces = {b.name: int(b.parameters["pace"]) for b in cfg.biases}
    for pa, mt, ctx in ws:
        pa.cv_values_from_state(ctx.getState(getPositions=True))  # the fresh-start readout
    pending, step, seg = None, 0, 0
    while step < TOTAL:
        for pa, mt, ctx in ws:
            integ = ctx.getIntegrator()
            if not pending:
                integ.step(N)
            else:
                integ.step(1)
                for name, vals in pending.items():
                    mt.component(name).set_values(ctx, vals)
                integ.step(N - 1)
        pending = None
        step += N
        seg += 1
        samples = []
        for k, (pa, mt, ctx) in enumerate(ws):
            st = ctx.getState(getPositions=True)
            s = pa.cv_values_from_state(st)
            samples.append({"step": step, "sim_time_ps": st.getTime()._value, "cv": list(s), "update": seg % STRIDE == 0,
                            "initial": False, "walker_id": k})
        if seg % STRIDE == 0:
            pending = {}
            for name, m in ms.items():
                if step % paces[name] == 0 and step <= frozen.get(name, step):
                    m.on_round(samples, rescale=True)
                    pending[name] = m.prepare(step)[name]
        if seg % CK == 0 or step >= TOTAL:
            for pa, mt, ctx in ws:
                ctx.createCheckpoint()
    out = []
    for pa, mt, ctx in ws:
        st = ctx.getState(getPositions=True, getVelocities=True)
        out.append((st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value))
    return out, ms


@pytest.fixture(scope="module")
def ref(ala2):
    out, rc = _launch(ala2, "S")
    assert rc == 0
    return {"dir": out, "final": _final(out), "op": _hills(out, "op"), "mp": _hills(out, "mp")}


def _same(ref, out, what):
    fin = _final(out)
    dp = max(np.abs(a[0] - b[0]).max() for a, b in zip(ref["final"], fin))
    dv = max(np.abs(a[1] - b[1]).max() for a, b in zip(ref["final"], fin))
    same = all([_norm(h) for h in _hills(out, b)] == [_norm(h) for h in ref[b]] for b in ("op", "mp"))
    print(f"  {what}: max |dpos| {dp:.1e}, |dvel| {dv:.1e} over {NW} walkers; both components' kernels identical {same}")
    assert dp == 0 and dv == 0 and same


@pytest.mark.gpu
@pytest.mark.crash
def test_strict_equals_local(ala2, ref):
    loc, ms = _local(ala2)
    dp = max(np.abs(a[0] - b[0]).max() for a, b in zip(ref["final"], loc))
    dv = max(np.abs(a[1] - b[1]).max() for a, b in zip(ref["final"], loc))
    op_same = [_key_op(h) for h in ref["op"]] == [(h["step"], h["walker"], h["center"], h["height"], h["logweight"])
                                                  for h in ms["op"].new_hills]
    mp_same = [_norm(h) for h in ref["mp"]] == [_norm({"step": r[0], "time_ps": r[1], "center": r[2], "height": r[3],
                                                        "walker": r[4]}) for r in ms["mp"].new_hills]
    print(f"\n  composite, {NW} walkers via launcher vs local OPESMethod + MetaDMethod: max |dpos| {dp:.1e}, |dvel| "
          f"{dv:.1e}; op kernels identical {op_same} ({len(ref['op'])}), mp hills identical {mp_same} ({len(ref['mp'])})")
    assert dp == 0 and dv == 0 and op_same and mp_same
    assert [h["step"] for h in ref["op"]] == [s for s in range(PACE, TOTAL + 1, PACE) for _ in range(NW)]
    assert [h["walker"] for h in ref["op"]] == [k for _ in range(PACE, TOTAL + 1, PACE) for k in range(NW)]
    assert len(ref["mp"]) == NW * (TOTAL // (2 * PACE))
    assert np.abs(ref["final"][0][0] - ref["final"][1][0]).max() > 0.1  # the walkers really are different


@pytest.mark.gpu
@pytest.mark.plumed   # plumed4dev + mpirun (181)
def test_components_vs_plumed_walkers_mpi(ref):
    from dataclasses import replace
    from om_sampling.diagnostics.plumed_driver import metad_replay_multi, opes_replay_multi
    from om_sampling.sidecar.methods.opes import OPESMethod
    from om_sampling.spec import load_config
    sys.path.insert(0, os.path.join(HERE, "..", "metad"))
    from test_metad_grid import TOL_CENTRE, rounding_bound
    from test_opes_replay import _Reversed
    cfg = load_config(os.path.join(ref["dir"], "config.yaml"))
    samples = [json.loads(l) for l in open(os.path.join(ref["dir"], "sidecar", "samples.jsonl"))]
    per = [[s for s in samples if s["walker"] == k] for k in range(NW)]
    steps = [s["step"] for s in per[0]]
    times = [s["sim_time_ps"] for s in per[0]]
    dt = times[1] / N
    # op: OPES_METAD WALKERS_MPI on phi
    b = cfg.biases[0]
    pl = opes_replay_multi(os.path.join(ref["dir"], "plumed_replay_op"), steps, times,
                           [np.array([[s["cv"][0]] for s in p]) for p in per], ["phi"], [2 * math.pi], b, N, dt)
    ours = np.array([[h["center"][0], h["sigma"][0], h["height"], h["logweight"]] for h in ref["op"]])

    def feed(cls):
        m = cls(replace(cfg, biases=[b]), {})
        for i, st in enumerate(steps):
            if st > 0 and st % PACE == 0:
                m.on_round([dict(per[k][i], update=True, initial=False, walker_id=k) for k in range(NW)], rescale=True)
        return np.array([[h["center"][0], h["sigma"][0], h["height"], h["logweight"]] for h in m.new_hills])
    plain, rev = feed(OPESMethod), feed(_Reversed)
    P = pl["kernels"][:, 1:]
    assert P.shape == ours.shape and np.array_equal(plain, ours)
    dc = float(np.abs(P[:, 0] - ours[:, 0]).max())
    rel_s = float((np.abs(P[:, 1] - ours[:, 1]) / ours[:, 1]).max())
    tol_s = max(10 * float((np.abs(rev[:, 1] - plain[:, 1]) / plain[:, 1]).max()), 64 * EPS64)
    rel_h = float((np.abs(P[:, 2] - ours[:, 2]) / ours[:, 2]).max())
    tol_h = max(10 * float((np.abs(rev[:, 2] - plain[:, 2]) / plain[:, 2]).max()), 64 * EPS64)
    print(f"\n  op: {len(ours)} kernels vs plumed driver --multi {NW} OPES_METAD WALKERS_MPI: centres max |d| {dc:.1e}, "
          f"sigma rel {rel_s:.1e} (tol {tol_s:.1e}), heights rel {rel_h:.1e} (tol {tol_h:.1e})")
    assert dc == 0.0 and rel_s <= tol_s and rel_h <= tol_h
    # mp: METAD WALKERS_MPI on psi (its PACE = 2 x segment x stride: PLUMED deposits at the multiples of PACE)
    b = cfg.biases[1]
    pl = metad_replay_multi(os.path.join(ref["dir"], "plumed_replay_mp"), steps, times,
                            [np.array([[s["cv"][1]] for s in p]) for p in per], ["psi"], [2 * math.pi], b, N, dt)
    H = pl["hills"]
    centres = np.array([h[2][0] if isinstance(h, list) else h["center"][0] for h in ref["mp"]])
    heights = np.array([h[3] if isinstance(h, list) else h["height"] for h in ref["mp"]])
    assert len(H) == len(heights)
    dcm = float(np.abs(H[:, 1] - centres).max())
    relm = float((np.abs(H[:, -1] - heights) / heights).max())
    vmax = float(max(max(np.abs(x).max() for x in pl["bias"]), 1.0))
    _, tol_hm = rounding_bound(len(heights), 1.2, vmax, 1, 6.0)
    print(f"  mp: {len(heights)} hills vs plumed driver --multi {NW} METAD WALKERS_MPI: centres max |d| {dcm:.1e} "
          f"(bound {TOL_CENTRE:.1e}), heights max rel d {relm:.1e} (bound {tol_hm:.1e})")
    assert dcm <= TOL_CENTRE and relm <= tol_hm


@pytest.mark.gpu
@pytest.mark.crash
def test_walker_crash_resume(ala2, ref):
    out, rc = _launch(ala2, "S_wcrash", crash=(1, 175))
    print(f"\n  walker 1 crashed at 175: launcher rc {rc}")
    assert rc == 3
    out, rc = _launch(ala2, "S_wcrash", fresh=False)
    assert rc == 0
    _same(ref, out, "walker crash + resume of all walkers")


def test_frozen_on_round():
    """No GPU: CompositeMethod.on_round on synthetic 2-walker rounds, op frozen after step 2 PACE."""
    from om_sampling.sidecar.methods.composite import CompositeMethod
    from om_sampling.spec import config_from_dict
    cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]}, {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}]
    raw = {"cvs": cvs, "biases": [
        {"name": "op", "kind": "opes_metad", "cvs": ["phi"], "sigma": [0.35], "barrier": 30.0, "pace": PACE,
         "temperature": 300.0, "grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [60]},
        {"name": "mp", "kind": "metad", "cvs": ["psi"], "sigma": [0.3], "height": 1.2, "pace": PACE, "biasfactor": 6.0,
         "temperature": 300.0, "grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [50]}],
        "sidecar": {"method": "composite", "update_stride": STRIDE, "walkers": NW, "frozen_after_step": {"op": 2 * PACE}}}
    m = CompositeMethod(config_from_dict(raw), {})
    rng = np.random.default_rng(1125)
    for k in range(1, 7):
        rnd = [{"step": k * PACE, "sim_time_ps": k * PACE * 0.002, "cv": list(rng.uniform(-3, 3, 2)), "update": True,
                "initial": False, "walker_id": w} for w in range(NW)]
        m.on_round(rnd, rescale=True)
        m.prepare(k * PACE)
    op_steps = [h["step"] for h in m.comps["op"].new_hills]
    mp_n = len(m.comps["mp"].new_hills)
    print(f"\n  frozen op after {2 * PACE}: op kernels at {op_steps}; mp hills {mp_n}; state frozen "
          f"{m.state().get('frozen_after_step')}")
    assert op_steps == [s for s in (PACE, 2 * PACE) for _ in range(NW)]
    assert mp_n == 6 * NW
    assert m.state()["frozen_after_step"] == {"op": 2 * PACE}


FROZEN = {"op": 6 * PACE}   # op deposits at 50 .. 300, then stays; mp goes on to 600


@pytest.fixture(scope="module")
def ref_frozen(ala2):
    out, rc = _launch(ala2, "F", sidecar={"frozen_after_step": FROZEN})
    assert rc == 0
    return {"dir": out, "final": _final(out), "op": _hills(out, "op"), "mp": _hills(out, "mp")}


@pytest.mark.gpu
@pytest.mark.crash
def test_frozen_strict_equals_local(ala2, ref_frozen):
    ref = ref_frozen
    loc, ms = _local(ala2, frozen=FROZEN)
    dp = max(np.abs(a[0] - b[0]).max() for a, b in zip(ref["final"], loc))
    dv = max(np.abs(a[1] - b[1]).max() for a, b in zip(ref["final"], loc))
    op_same = [_key_op(h) for h in ref["op"]] == [(h["step"], h["walker"], h["center"], h["height"], h["logweight"])
                                                  for h in ms["op"].new_hills]
    mp_same = [_norm(h) for h in ref["mp"]] == [_norm({"step": r[0], "time_ps": r[1], "center": r[2], "height": r[3],
                                                        "walker": r[4]}) for r in ms["mp"].new_hills]
    ident = [json.load(open(os.path.join(ref["dir"], f"w{k}", "identity.json"))) for k in range(NW)]
    print(f"\n  composite, {NW} walkers, op frozen after {FROZEN['op']}: vs local reference max |dpos| {dp:.1e}, |dvel| "
          f"{dv:.1e}; op kernels identical {op_same} at {sorted(set(h['step'] for h in ref['op']))}, mp hills identical "
          f"{mp_same} ({len(ref['mp'])}); identity op frozen_after_step "
          f"{[i['biases']['op'].get('frozen_after_step') for i in ident]}")
    assert dp == 0 and dv == 0 and op_same and mp_same
    assert [(h["step"], h["walker"]) for h in ref["op"]] == [(s, k) for s in range(PACE, FROZEN["op"] + 1, PACE)
                                                            for k in range(NW)]
    assert [(h["step"], h["walker"]) for h in ref["mp"]] == [(s, k) for s in range(2 * PACE, TOTAL + 1, 2 * PACE)
                                                            for k in range(NW)]
    assert all(i["biases"]["op"]["frozen_after_step"] == FROZEN["op"] for i in ident)


@pytest.mark.gpu
@pytest.mark.crash
def test_frozen_walker_crash_resume(ala2, ref_frozen):
    sc = {"frozen_after_step": FROZEN}
    out, rc = _launch(ala2, "F_wcrash", sidecar=sc, crash=(1, 475))   # after the freeze (last checkpoint 450)
    print(f"\n  frozen run, walker 1 crashed at 475: launcher rc {rc}")
    assert rc == 3
    out, rc = _launch(ala2, "F_wcrash", sidecar=sc, fresh=False)
    assert rc == 0
    _same(ref_frozen, out, "frozen run, walker crash + resume of all walkers")


@pytest.mark.gpu
@pytest.mark.crash
def test_frozen_async_each_sample_once(ala2):
    out, rc = _launch(ala2, "F_async", mode="async", sidecar={
        "frozen_after_step": FROZEN, "inject": {"delay": [{"lane": "method", "step": s, "seconds": 0.5} for s in (200, 400)]}})
    assert rc == 0
    keys = {b: sorted((h["step"], h["walker"]) for h in _hills(out, b)) for b in ("op", "mp")}
    want = {"op": [(s, k) for s in range(PACE, FROZEN["op"] + 1, PACE) for k in range(NW)],
            "mp": [(s, k) for s in range(2 * PACE, TOTAL + 1, 2 * PACE) for k in range(NW)]}
    lags = []
    for k in range(NW):
        recs = [json.loads(l) for l in open(os.path.join(out, f"w{k}", "bias_versions.jsonl"))][1:]
        lags += [(r["step"], r["produced_at_step"]) for r in recs]
    print(f"\n  async composite, {NW} walkers, op frozen after {FROZEN['op']}: op {len(keys['op'])} kernels, mp "
          f"{len(keys['mp'])} hills; each (step, walker) once per component {keys == want}; commits produced <= "
          f"activation - 1: {all(p <= s - 1 for s, p in lags)} ({len(lags)} commits)")
    assert keys == want
    assert all(p <= s - 1 for s, p in lags)
