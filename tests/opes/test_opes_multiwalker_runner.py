"""Multiple-walker OPES_METAD with one shared Sidecar (docs/design_multibias.md §3, TODOLIST 1120-08; contract §6):
2 ala2 walkers as separate processes started by runtime.multiwalker.run_walkers (tests/metad/mw_walker.py, the same
walker script as the MetaD test: PathBMetaD carries the kind opes_metad), CUDA mixed, DeterministicForces.

  1. strict == a local reference written here (both walkers' Contexts in this process, OPESMethod.on_round on each
     round in walker order, table committed after step(1), D1): every walker's positions and velocities bitwise; the
     Sidecar's kernels (hills.jsonl: step, walker, centre, height, logweight) identical to the reference's;
  2. walker 1's MD crashes after its checkpoint: the same command resumes both walkers: bitwise == 1;
  3. the Sidecar crashes (injected) and the launcher relaunches it: bitwise == 1;
  4. async: every walker's update sample deposits one kernel (each (step, walker) exactly once); every commit was
     produced at p <= activation - 1.
The kernel values themselves are checked against PLUMED OPES_METAD WALKERS_MPI in test_opes_multiwalker_replay.py.
"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

from conftest import OUT

pytestmark = [pytest.mark.gpu, pytest.mark.crash]
HERE = os.path.dirname(os.path.abspath(__file__))
MW = os.path.join(HERE, "..", "metad", "mw_walker.py")
NW, N, STRIDE, TOTAL, CK = 2, 25, 2, 600, 3   # N, CK must equal mw_walker's
PACE = N * STRIDE
BASE = os.path.join(OUT, "opes_mw")


def _cfg_dict(ala2, sidecar=None):
    d = ala2.config.to_dict()
    d["cvs"] = [c for c in d["cvs"] if c["name"] in ("phi", "psi")]
    d["biases"] = [{"name": "op", "kind": "opes_metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.3], "barrier": 30.0,
                    "pace": PACE, "temperature": 300.0, "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"],
                    "grid_bin": [60, 50]}]
    d["sidecar"] = dict({"method": "opes", "update_stride": STRIDE, "walkers": NW}, **(sidecar or {}))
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
                                                         os.environ.get("PYTHONPATH")) if p))  # keeps molink (R5-1)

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


def _kernels(out):
    return [json.loads(l) for l in open(os.path.join(out, "sidecar", "hills.jsonl"))]


def _key(h):
    return (h["step"], h["walker"], h["center"], h["height"], h["logweight"])


def _local(ala2):
    """Reference: the two walkers' Contexts in this process with SidecarRunner's API call sequence per Context
    (readout at every boundary, createCheckpoint every CK segments, table commit after step(1) at update boundaries)."""
    sys.path.insert(0, os.path.dirname(MW))
    import mw_walker
    from om_sampling.sidecar.methods.opes import OPESMethod
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict(_cfg_dict(ala2))
    ws = [mw_walker.setup(ala2, cfg, k) for k in range(NW)]
    m = OPESMethod(cfg, {})
    for pa, mt, ctx in ws:
        pa.cv_values_from_state(ctx.getState(getPositions=True))  # the fresh-start readout
    m.on_round([{"step": 0, "update": True, "initial": True}] * NW, rescale=True)
    pending, step, seg = None, 0, 0
    while step < TOTAL:
        for pa, mt, ctx in ws:
            integ = ctx.getIntegrator()
            if pending is None:
                integ.step(N)
            else:
                integ.step(1)
                mt.set_values(ctx, pending)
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
            m.on_round(samples, rescale=True)
            pending = m.prepare(step)[m.bias.name]
        if seg % CK == 0 or step >= TOTAL:
            for pa, mt, ctx in ws:
                ctx.createCheckpoint()
    out = []
    for pa, mt, ctx in ws:
        st = ctx.getState(getPositions=True, getVelocities=True)
        out.append((st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value))
    return out, m


@pytest.fixture(scope="module")
def ref(ala2):
    out, rc = _launch(ala2, "S")
    assert rc == 0
    return {"dir": out, "final": _final(out), "kernels": _kernels(out)}


def _same(ref, out, what):
    fin = _final(out)
    dp = max(np.abs(a[0] - b[0]).max() for a, b in zip(ref["final"], fin))
    dv = max(np.abs(a[1] - b[1]).max() for a, b in zip(ref["final"], fin))
    same_k = [_key(h) for h in _kernels(out)] == [_key(h) for h in ref["kernels"]]
    print(f"  {what}: max |dpos| {dp:.1e}, |dvel| {dv:.1e} over {NW} walkers; kernels identical {same_k}")
    assert dp == 0 and dv == 0 and same_k


def test_strict_equals_local(ala2, ref):
    loc, m = _local(ala2)
    dp = max(np.abs(a[0] - b[0]).max() for a, b in zip(ref["final"], loc))
    dv = max(np.abs(a[1] - b[1]).max() for a, b in zip(ref["final"], loc))
    mine = [_key(h) for h in ref["kernels"]]
    theirs = [(h["step"], h["walker"], h["center"], h["height"], h["logweight"]) for h in m.new_hills]
    print(f"\n  {NW} OPES walkers via launcher vs local reference: max |dpos| {dp:.1e}, |dvel| {dv:.1e}; kernels "
          f"identical {mine == theirs} ({len(mine)} kernels, {len(mine) // NW} rounds, {len(m.kernels)} after compression)")
    assert dp == 0 and dv == 0 and mine == theirs
    assert [h["step"] for h in ref["kernels"]] == [s for s in range(PACE, TOTAL + 1, PACE) for _ in range(NW)]
    assert [h["walker"] for h in ref["kernels"]] == [k for _ in range(PACE, TOTAL + 1, PACE) for k in range(NW)]
    assert np.abs(ref["final"][0][0] - ref["final"][1][0]).max() > 0.1  # the walkers really are different


def test_walker_crash_resume(ala2, ref):
    out, rc = _launch(ala2, "S_wcrash", crash=(1, 175))
    print(f"\n  walker 1 crashed at 175: launcher rc {rc}")
    assert rc == 3
    out, rc = _launch(ala2, "S_wcrash", fresh=False)
    assert rc == 0
    _same(ref, out, "walker crash + resume of all walkers")


def test_sidecar_crash_relaunch(ala2, ref):
    out, rc = _launch(ala2, "S_sccrash", sidecar={"inject": {"crash": [{"lane": "method", "step": 250, "incarnation": 1}]}})
    assert rc == 0
    pids = open(os.path.join(out, "pids.txt")).read()
    print(f"\n  sidecar crashed at 250: relaunches by the launcher {pids.count('sidecar relaunch')}")
    assert pids.count("sidecar relaunch") == 1
    _same(ref, out, "sidecar crash + relaunch + resync")


def test_async(ala2):
    out, rc = _launch(ala2, "A", mode="async",
                      sidecar={"inject": {"delay": [{"lane": "method", "step": s, "seconds": 0.5} for s in (200, 400)]}})
    assert rc == 0
    keys = sorted((h["step"], h["walker"]) for h in _kernels(out))
    lags = []
    for k in range(NW):
        recs = [json.loads(l) for l in open(os.path.join(out, f"w{k}", "bias_versions.jsonl"))][1:]
        lags += [(r["step"], r["produced_at_step"]) for r in recs]
    want = [(s, k) for s in range(PACE, TOTAL + 1, PACE) for k in range(NW)]
    print(f"\n  async {NW} OPES walkers: {len(keys)} kernels; each (step, walker) once: {keys == want}; commits produced "
          f"<= activation - 1: {all(p <= s - 1 for s, p in lags)} ({len(lags)} commits)")
    assert keys == want
    assert all(p <= s - 1 for s, p in lags)
