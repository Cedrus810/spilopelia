"""SidecarRunner end to end on ala2 (CUDA mixed, DeterministicForces, CUDA Graphs on): Phase 2 contract
(docs/physics_contract.md §4, docs/protocol.md §5).

Reference L: Phase 1 SegmentRunner, schedule evaluated locally. Everything strict is compared to L exactly (no
tolerance: same platform, same Context API call sequence, deterministic forces, parameters round-trip exactly through
JSON). Checks:
  1. strict == L bitwise (positions, velocities, colvar.dat, version steps/parameters);
  2. strict with the Sidecar slow (injected delay), paused (SIGSTOP 2 s) and crashed (exits while processing a sample;
     relaunched, resynced from its checkpoint) == L bitwise, and its sample/result/commit logs == those of 1;
  3. MD crash after its checkpoint + resume with a fresh System/Context/runner == L bitwise, Sidecar logs == 1;
  4. async with a slow Sidecar: the MD never waits at boundaries (only READY / start / final checkpoint); lagged
     commits record produced_at_step < activation step; colvar versions follow the version file; no sample lost;
     async with the Sidecar killed and no relaunch: the MD finishes, keeps the unacknowledged messages in state.json;
  5. strict with update_stride 4 and a slow analysis lane: RESULT waits stay below D / 2 (D = injected delay); basis
     as in tests/protocol: a waited-out delay would show up as >= D;
  6. a start step that is not a multiple of n (Context stepped 30 steps first) and a short last segment: strict ==
     L bitwise (update boundaries are counted in segments, not by step % n);
  7. async, MD crash with unacknowledged messages in state.json, resume, and a Sidecar crash + relaunch after the
     resume: every sample reaches the Sidecar exactly once, in order.
"""
import json
import os
import shutil
import signal
import threading

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from ala2_case import context
from conftest import OUT

N, TOTAL, CRASH, D = 50, 400, 250, 1.5
BASE = os.path.join(OUT, "sidecar")


class Crash(Exception):
    pass


def _cfg(ala2, sidecar=None):
    from om_sampling.spec import config_from_dict
    d = ala2.config.to_dict()
    d["biases"] = [b for b in d["biases"] if b["name"] in ("us", "uw")]
    d["biases"][0]["update_schedule"] = [{"step": 0, "at": [-1.2, 2.9]}, {"step": TOTAL, "at": [1.0, 2.9]}]
    d["sidecar"] = dict({"method": "schedule", "update_stride": 1}, **(sidecar or {}))
    return config_from_dict(d)


def _setup(ala2, cfg, positions=True):
    from om_sampling.runtime.openmm_torchforce import PathABias
    system = ala2.make_system()
    bias = PathABias.from_config(cfg, system, ala2.topology)
    ctx = context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    if positions:
        ctx.setPositions(ala2.frames[0] * u.nanometer)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return bias, ctx


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def _outdir(name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))  # /dev/shm work dir
    return d


def _versions(d):
    return [(r["version"], r["step"], r["parameters"]) for r in map(json.loads, open(os.path.join(d, "bias_versions.jsonl")))]


def _read(d, f):
    return open(os.path.join(d, f)).read()


def _sync(d):
    return [json.loads(l) for l in open(os.path.join(d, "sidecar_sync.jsonl"))]


def _same_as(ref_dir, ref_pv, d, pv, what):
    dp, dv = np.abs(ref_pv[0] - pv[0]).max(), np.abs(ref_pv[1] - pv[1]).max()
    same_colvar = _read(ref_dir, "colvar.dat") == _read(d, "colvar.dat")
    same_versions = _versions(ref_dir) == _versions(d)
    print(f"  {what}: max |dpos| {dp:.1e} nm, max |dvel| {dv:.1e} nm/ps, colvar identical {same_colvar}, "
          f"versions identical {same_versions}")
    assert dp == 0 and dv == 0 and same_colvar and same_versions


def _same_sidecar_logs(a, b, what):
    for f in ("samples.jsonl", "results.jsonl", "commits.jsonl"):
        assert _read(os.path.join(a, "sidecar"), f) == _read(os.path.join(b, "sidecar"), f), (what, f)
    print(f"  {what}: sidecar samples/results/commits logs identical to the uninterrupted strict run")


@pytest.fixture(scope="module")
def ref(ala2):
    """L (local Phase 1) and S (strict Sidecar, undisturbed)."""
    from om_sampling.runtime.openmm_torchforce import SegmentRunner, SidecarRunner
    cfg = _cfg(ala2)
    dl, ds = _outdir("L"), _outdir("S")
    bias, ctx = _setup(ala2, cfg)
    SegmentRunner(ctx, bias, N, dl, run_id="L", checkpoint_every=3, config=cfg).run(TOTAL)
    pl = _final(ctx)
    bias, ctx = _setup(ala2, cfg)
    SidecarRunner(ctx, bias, N, ds, run_id="S", checkpoint_every=3, config=cfg).run(TOTAL)
    ps = _final(ctx)
    return {"cfg": cfg, "L": (dl, pl), "S": (ds, ps)}


def test_strict_equals_local(ref):
    (dl, pl), (ds, ps) = ref["L"], ref["S"]
    _same_as(dl, pl, ds, ps, "strict sidecar vs local schedule")
    waits = _sync(ds)
    print(f"  strict sync points: {len(waits)}, total wait {sum(w['wait_s'] for w in waits):.3f} s")


def test_strict_slow_paused_crashed(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(ala2, {"inject": {"delay": [{"lane": "method", "step": 100, "seconds": D}],
                                 "crash": [{"lane": "method", "step": 300, "incarnation": 1}]}})
    d = _outdir("S_disturbed")
    bias, ctx = _setup(ala2, cfg)

    class R(SidecarRunner):
        def _boundary(self, step):
            if step == 200:  # pause the Sidecar for 2 s right before the MD needs RESULT 200
                self.process.signal(signal.SIGSTOP)
                threading.Timer(2.0, self.process.signal, (signal.SIGCONT,)).start()
            super()._boundary(step)

    r = R(ctx, bias, N, d, run_id="S", checkpoint_every=3, config=cfg)
    r.run(TOTAL)
    _same_as(ref["L"][0], ref["L"][1], d, _final(ctx), "strict, sidecar slow + paused + crashed")
    _same_sidecar_logs(ref["S"][0], d, "slow + paused + crashed")
    w = {x["step"]: x["wait_s"] for x in _sync(d) if x["what"] == "RESULT"}
    print(f"  RESULT waits: step 100 (delay {D} s) {w[100]:.2f} s, step 200 (paused 2 s) {w[200]:.2f} s, "
          f"step 300 (crash, relaunch, resync) {w[300]:.2f} s; relaunches {r.client.relaunches}, "
          f"incarnation {r.client.incarnation}")
    assert w[100] >= D * 0.9 and w[200] >= 1.8 and r.client.relaunches == 1 and r.client.incarnation == 2


def test_md_crash_resume(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref["cfg"]
    d = _outdir("S_mdcrash")
    bias, ctx = _setup(ala2, cfg)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == CRASH:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, bias, N, d, run_id="S", checkpoint_every=3, config=cfg).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    print(f"  MD crashed at {CRASH}, last checkpoint {st['step']}, sidecar checkpoint {st['sidecar']['ckpt_step']}")
    del ctx, bias
    bias, ctx = _setup(ala2, cfg, positions=False)  # everything comes from the checkpoints
    SidecarRunner(ctx, bias, N, d, run_id="ignored", checkpoint_every=3, config=cfg).run(TOTAL)
    _same_as(ref["L"][0], ref["L"][1], d, _final(ctx), "MD crash + resume")
    _same_sidecar_logs(ref["S"][0], d, "MD crash + resume")


def test_async_lagged(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    delays = [{"lane": "method", "step": s, "seconds": 0.5} for s in (100, 200, 300)]
    cfg = _cfg(ala2, {"inject": {"delay": delays}})
    d = _outdir("A")
    bias, ctx = _setup(ala2, cfg)
    r = SidecarRunner(ctx, bias, N, d, run_id="A", mode="async", checkpoint_every=3, config=cfg)
    r.run(TOTAL)
    recs = [json.loads(l) for l in open(os.path.join(d, "bias_versions.jsonl"))]
    lags = [(x["step"], x["produced_at_step"]) for x in recs]
    assert all(p <= s for s, p in lags) and any(p < s for s, p in lags), lags  # p == s possible (contract §4)
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")
    vsteps = [x["step"] for x in recs]
    for step, ver in zip(rows[:, 0].astype(int), rows[:, 2].astype(int)):  # version that governed (step - n, step]
        expect = max(k for k, s in enumerate(vsteps) if s < step) if step > vsteps[0] else 0
        assert ver == expect, (step, ver, expect)
    us = next(b for b in cfg.biases if b.name == "us")
    for x in recs:  # each committed parameter set is the schedule at the step it was produced from
        for g, v in us.scheduled_values(x["produced_at_step"]).items():
            assert x["parameters"][g] == v
    waits = _sync(d)
    kinds = sorted({w["what"] for w in waits})
    n_samples = sum(1 for _ in open(os.path.join(d, "sidecar", "samples.jsonl")))
    print(f"  async: {len(recs)} versions, (activated, produced) {lags}; MD waits only at {kinds} "
          f"({len(waits)} waits); samples received {n_samples} = colvar rows {len(rows)}")
    assert kinds == ["CHECKPOINT_DONE", "READY", "RESULT"] and len(waits) == 3 and n_samples == len(rows)

    # sidecar killed for good (no relaunch): the MD keeps integrating and keeps the messages
    d2 = _outdir("A_dead")
    bias, ctx = _setup(ala2, cfg)

    class K(SidecarRunner):
        def _boundary(self, step):
            if step == 150:
                self.process.kill()
            super()._boundary(step)

    k = K(ctx, bias, N, d2, run_id="A", mode="async", checkpoint_every=3, config=cfg, max_relaunches=0)
    k.run(TOTAL)
    st = json.load(open(os.path.join(d2, "state.json")))
    pend = st["sidecar"]["pending"]
    rows2 = np.loadtxt(os.path.join(d2, "colvar.dat"), comments="#")
    print(f"  async, sidecar killed at 150, max_relaunches 0: MD reached step {st['step']} ({len(rows2)} colvar rows), "
          f"gone={k.client.gone}, last sidecar checkpoint {st['sidecar']['ckpt_step']}, {len(pend)} pending messages "
          f"kept (steps {pend[0]['step']}..{pend[-1]['step']})")
    assert st["step"] == TOTAL and k.client.gone and pend and pend[-1]["step"] == TOTAL
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    remove_workdir(default_workdir(os.path.join(d2, "sidecar")))  # killed: no BYE cleanup


def test_stride_slow_analysis(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    delays = [{"lane": "analysis", "step": s, "seconds": D} for s in (150, 200)]  # 150: other, 200: update boundary
    cfg = _cfg(ala2, {"update_stride": 4, "inject": {"delay": delays}})
    d = _outdir("S_stride")
    bias, ctx = _setup(ala2, cfg)
    SidecarRunner(ctx, bias, N, d, run_id="T", checkpoint_every=100, config=cfg).run(TOTAL)
    waits = _sync(d)
    res = {w["step"]: w["wait_s"] for w in waits if w["what"] == "RESULT"}
    ck = [w["wait_s"] for w in waits if w["what"] == "CHECKPOINT_DONE"]
    vsteps = [x[1] for x in _versions(d)]
    print(f"  stride 4: RESULT waits {{step: s}} {{{', '.join(f'{k}: {v:.3f}' for k, v in res.items())}}} "
          f"(analysis lane delayed {D} s at 150 and 200); final checkpoint wait {ck[-1]:.2f} s; versions at {vsteps}")
    assert sorted(res) == [0, 200, 400] and all(v < D / 2 for v in res.values())
    assert vsteps == [0, 200, 400]


def test_misaligned_start(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SegmentRunner, SidecarRunner
    cfg, pre, total = ref["cfg"], 30, 30 + 425
    out = {}
    for name, cls in (("L_mis", SegmentRunner), ("S_mis", SidecarRunner)):
        d = _outdir(name)
        bias, ctx = _setup(ala2, cfg)
        ctx.getIntegrator().step(pre)
        cls(ctx, bias, N, d, run_id=name, checkpoint_every=3, config=cfg).run(total)
        out[name] = (d, _final(ctx))
    (dl, pl), (ds, ps) = out["L_mis"], out["S_mis"]
    _same_as(dl, pl, ds, ps, f"start at step {pre}, total {total} (last segment {(total - pre) % N} steps)")
    print(f"  versions at steps {[v[1] for v in _versions(ds)]}")


def test_async_md_crash_pending(ala2, ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(ala2, {"inject": {"delay": [{"lane": "analysis", "step": 100, "seconds": 2.0}],
                                 "crash": [{"lane": "method", "step": 300, "incarnation": 2}]}})
    d = _outdir("A_mdcrash")
    bias, ctx = _setup(ala2, cfg)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == CRASH:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, bias, N, d, run_id="AC", mode="async", checkpoint_every=3, config=cfg).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    pend = st["sidecar"]["pending"]
    print(f"  async MD crash at {CRASH}: MD checkpoint {st['step']}, sidecar checkpoint {st['sidecar']['ckpt_step']}, "
          f"{len(pend)} pending messages in state.json (steps {[m['step'] for m in pend]})")
    assert pend, "the analysis-lane delay should have kept the sidecar checkpoint behind the MD checkpoint"
    del ctx, bias
    bias, ctx = _setup(ala2, cfg, positions=False)
    r = SidecarRunner(ctx, bias, N, d, run_id="ignored", mode="async", checkpoint_every=3, config=cfg)
    r.run(TOTAL)
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")
    got = [json.loads(l)["step"] for l in open(os.path.join(d, "sidecar", "samples.jsonl"))]
    stats = json.load(open(os.path.join(d, "sidecar", "stats.json")))
    print(f"  resumed (pending replayed), sidecar crashed at 300 and was relaunched ({r.client.relaunches}): sidecar "
          f"samples {got} vs colvar steps {rows[:, 0].astype(int).tolist()}; stats count {stats['count']}")
    assert got == rows[:, 0].astype(int).tolist() and stats["count"] == len(rows) and r.client.relaunches == 1
