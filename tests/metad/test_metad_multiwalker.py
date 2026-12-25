"""Multiple-walker WT-MetaD with one shared Sidecar (decision D2; Phase 3): 2 ala2 walkers as separate processes
started by runtime.multiwalker.run_walkers (tests/metad/mw_walker.py), CUDA mixed, DeterministicForces.
Contract: docs/physics_contract.md §6.

  1. strict == a local reference written here (both walkers' Contexts in this process, MetaDMethod.on_round with
     the rescale, table committed after step(1), D1): every walker's positions and velocities bitwise; the Sidecar's
     hills identical to the reference's (walker order within each round);
  2. hills vs PLUMED METAD WALKERS_MPI (`mpirun -np 2 plumed driver --multi 2`) replayed on the walkers' samples;
  3. walker 1's MD crashes after its checkpoint (exit 3): the launcher stops the other walker and the Sidecar; the same
     command then resumes both from the newest common checkpoint: bitwise == 1;
  4. the Sidecar crashes (injected) and the launcher relaunches it; the walkers resync (HELLO barrier): bitwise == 1;
  5. async: every walker's update sample deposits one hill (2 per PACE, each exactly once); every commit was
     produced at p <= activation - 1.
  Added after the opus review of this part (2026-10-16):
  6. walker 1 dies after the joint checkpoint 225 but before writing its own: the walkers are at 225 and 150; the
     rerun resumes both from 150 (walker 0 via resume_from, its abandoned 225 files removed at once): bitwise == 1;
  7. async, walker 1 crashes and the job is rerun: no conflict at resume (P1-1), every (step, walker) hill once.
"""


import json
import math
import os
import shutil
import sys

import numpy as np
import pytest

from conftest import OUT

pytestmark = [pytest.mark.gpu, pytest.mark.crash]
HERE = os.path.dirname(os.path.abspath(__file__))
NW, N, STRIDE, TOTAL, CK = 2, 25, 2, 600, 3
PACE = N * STRIDE
BASE = os.path.join(OUT, "metad_mw")


def _cfg_dict(ala2, sidecar=None):
    d = ala2.config.to_dict()
    d["cvs"] = [c for c in d["cvs"] if c["name"] in ("phi", "psi")]
    d["biases"] = [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.3], "height": 1.2,
                    "pace": PACE, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [60, 50]}]
    d["sidecar"] = dict({"method": "metad", "update_stride": STRIDE, "walkers": NW}, **(sidecar or {}))
    return d


def _launch(ala2, name, sidecar=None, mode="strict", crash=None, fresh=True, crash_ckpt=None):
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
        a = [sys.executable, os.path.join(HERE, "mw_walker.py"), "--config", p_cfg, "--outdir", os.path.join(out, f"w{k}"),
             "--walker-id", str(k), "--endpoint", ep, "--total", str(TOTAL), "--mode", mode]
        if resume is not None:
            a += ["--resume-from", str(resume)]
        if crash and crash[0] == k:
            a += ["--crash-at", str(crash[1])]
        if crash_ckpt and crash_ckpt[0] == k:
            a += ["--crash-before-checkpoint", str(crash_ckpt[1])]
        return a
    rc = run_walkers(cfg, NW, out, argv, run_id="mw", env=env, log=lambda m: print(f"  [launcher] {m}", flush=True))
    return out, rc


def _final(out):
    return [(np.load(os.path.join(out, f"w{k}", "final_pos.npy")), np.load(os.path.join(out, f"w{k}", "final_vel.npy")))
            for k in range(NW)]


def _hills(out):
    return [json.loads(l) for l in open(os.path.join(out, "sidecar", "hills.jsonl"))]


def _local(ala2):
    """Reference: the two walkers' Contexts in this process, the same API call sequence per Context as SidecarRunner
    (readout at every boundary, createCheckpoint every CK segments, table commit after step(1) at update boundaries)."""
    sys.path.insert(0, HERE)
    import mw_walker
    from om_sampling.sidecar.methods.metad import MetaDMethod
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict(_cfg_dict(ala2))
    ws = [mw_walker.setup(ala2, cfg, k) for k in range(NW)]
    m = MetaDMethod(cfg, {})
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
            pending = m.grid.table_values()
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
    return {"dir": out, "final": _final(out), "hills": _hills(out)}


def _same(ref, out, what):
    fin = _final(out)
    dp = max(np.abs(a[0] - b[0]).max() for a, b in zip(ref["final"], fin))
    dv = max(np.abs(a[1] - b[1]).max() for a, b in zip(ref["final"], fin))
    same_h = _hills(out) == ref["hills"]
    print(f"  {what}: max |dpos| {dp:.1e}, |dvel| {dv:.1e} over {NW} walkers; hills identical {same_h}")
    assert dp == 0 and dv == 0 and same_h


def test_strict_equals_local(ala2, ref):
    loc, m = _local(ala2)
    dp = max(np.abs(a[0] - b[0]).max() for a, b in zip(ref["final"], loc))
    dv = max(np.abs(a[1] - b[1]).max() for a, b in zip(ref["final"], loc))
    hs = [(h["step"], h["center"], h["height"], h["walker"]) for h in ref["hills"]]
    hl = [(s, c, h, w) for s, _, c, h, w in m.hills]
    print(f"\n  {NW} walkers via launcher vs local reference: max |dpos| {dp:.1e}, |dvel| {dv:.1e}; hills identical "
          f"{hs == hl} ({len(hs)} hills, {len(hs) // NW} rounds)")
    assert dp == 0 and dv == 0 and hs == hl
    assert [h["step"] for h in ref["hills"]] == [s for s in range(PACE, TOTAL + 1, PACE) for _ in range(NW)]
    assert np.abs(ref["final"][0][0] - ref["final"][1][0]).max() > 0.1  # the walkers really are different


@pytest.mark.plumed  # plumed4dev + mpirun (PLUMED host only)
def test_hills_vs_plumed_walkers_mpi(ref):
    from om_sampling.diagnostics.plumed_driver import metad_replay_multi
    from om_sampling.spec import load_config
    from test_metad_grid import TOL_CENTRE, rounding_bound
    cfg = load_config(os.path.join(ref["dir"], "config.yaml"))
    samples = [json.loads(l) for l in open(os.path.join(ref["dir"], "sidecar", "samples.jsonl"))]
    per = [[s for s in samples if s["walker"] == k] for k in range(NW)]
    steps = [s["step"] for s in per[0]]
    times = [s["sim_time_ps"] for s in per[0]]
    pl = metad_replay_multi(os.path.join(ref["dir"], "plumed_replay"), steps, times,
                            [np.array([s["cv"] for s in p]) for p in per], ["phi", "psi"], [2 * math.pi] * 2,
                            cfg.biases[0], N, times[1] / N)
    H = pl["hills"]
    ours = ref["hills"]
    assert len(H) == len(ours)
    dc = np.abs(H[:, 1:3] - np.array([h["center"] for h in ours])).max()
    h = np.array([x["height"] for x in ours])
    rel = (np.abs(H[:, -1] - h) / h).max()
    vmax = float(max(max(np.abs(b).max() for b in pl["bias"]), 1.0))
    _, tol_h = rounding_bound(len(ours), 1.2, vmax, 2, 6.0)
    print(f"\n  {len(ours)} hills vs plumed driver --multi {NW} WALKERS_MPI: centres max |d| {dc:.1e} (bound "
          f"{TOL_CENTRE:.1e}), heights max rel d {rel:.1e} (bound {tol_h:.1e})")
    assert dc <= TOL_CENTRE and rel <= tol_h


def test_walker_crash_resume(ala2, ref):
    out, rc = _launch(ala2, "S_wcrash", crash=(1, 175))
    states = [json.load(open(os.path.join(out, f"w{k}", "state.json")))["step"] for k in range(NW)]
    print(f"\n  walker 1 crashed at 175: launcher rc {rc}; walkers' newest checkpoints {states}")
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
    hills = _hills(out)
    keys = sorted((h["step"], h["walker"]) for h in hills)
    lags = []
    for k in range(NW):
        recs = [json.loads(l) for l in open(os.path.join(out, f"w{k}", "bias_versions.jsonl"))][1:]
        lags += [(r["step"], r["produced_at_step"]) for r in recs]
    print(f"\n  async {NW} walkers: {len(hills)} hills; each (step, walker) once: "
          f"{keys == [(s, k) for s in range(PACE, TOTAL + 1, PACE) for k in range(NW)]}; commits produced <= activation - 1: "
          f"{all(p <= s - 1 for s, p in lags)} ({len(lags)} commits)")
    assert keys == [(s, k) for s in range(PACE, TOTAL + 1, PACE) for k in range(NW)]
    assert all(p <= s - 1 for s, p in lags)


def test_walkers_at_different_checkpoints(ala2, ref):
    out, rc = _launch(ala2, "S_mixed", crash_ckpt=(1, 225))
    states = [json.load(open(os.path.join(out, f"w{k}", "state.json")))["step"] for k in range(NW)]
    print(f"\n  walker 1 died between the joint checkpoint 225 and its own: rc {rc}, walkers' newest checkpoints {states}")
    # background checkpoint writing (2026-11-06, docs/design_async_checkpoint.md): walker 1 joined its write of 150
    # before announcing 225, so 150 is on disk; walker 0's write of 225 may or may not have landed before the launcher
    # killed it. Either way 150 is the common resume point.
    assert rc == 3 and states[1] == 150 and states[0] in (225, 150)
    out, rc = _launch(ala2, "S_mixed", fresh=False)
    assert rc == 0
    log0 = open(os.path.join(out, "w0", "walker.log")).read()
    if states[0] == 225:
        assert "resuming from the older checkpoint 150 (newest 225)" in log0 and "abandoned timeline" in log0
    _same(ref, out, "walkers at different checkpoints, resumed from the common one")


def test_async_walker_crash_resume(ala2):
    out, rc = _launch(ala2, "A_wcrash", mode="async", crash=(1, 300))
    assert rc == 3
    out, rc = _launch(ala2, "A_wcrash", mode="async", fresh=False)
    assert rc == 0
    keys = sorted((h["step"], h["walker"]) for h in _hills(out))
    want = [(s, k) for s in range(PACE, TOTAL + 1, PACE) for k in range(NW)]
    print(f"\n  async, walker 1 crashed at 300, rerun: rc 0, every (step, walker) hill once: {keys == want}")
    assert keys == want
