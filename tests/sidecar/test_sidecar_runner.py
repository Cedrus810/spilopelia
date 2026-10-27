"""SidecarRunner end to end on ala2 (CUDA mixed, DeterministicForces, CUDA Graphs on): Phase 2 contract
(docs/physics_contract.md §4, docs/protocol.md §5).

Reference L: Phase 1 SegmentRunner, schedule evaluated locally. Everything strict is compared to L exactly (no
tolerance: same platform, same Context API call sequence, deterministic forces, parameters round-trip exactly through
JSON). Checks:
  1. strict == L bitwise (positions, velocities, colvar.dat, version steps/parameters);
  2. strict with the Sidecar slow (injected delay), paused (SIGSTOP 2 s) and crashed (exits while processing a sample;
     relaunched, resynced from its checkpoint) == L bitwise, and its sample/result/commit logs == those of 1;
  3. MD crash after its checkpoint + resume with a fresh System/Context/runner == L bitwise, Sidecar logs == 1;
  4. async with a slow Sidecar: the MD never waits at boundaries (only READY / start / final checkpoint, and a
     checkpoint when backpressure applies); lagged commits record produced_at_step < activation step; colvar versions
     follow the version file; no sample lost;
     async with the Sidecar killed and no relaunch (decision D4): the MD stops at the next checkpoint with the
     unacknowledged messages in state.json (SidecarError); the same command resumes, a new Sidecar receives every
     sample exactly once;
  5. strict with update_stride 4 and a slow analysis lane: RESULT waits stay below D / 2 (D = injected delay); basis
     as in tests/protocol: a waited-out delay would show up as >= D;
  6. a start step that is not a multiple of n (Context stepped 30 steps first) and a short last segment: strict ==
     L bitwise (update boundaries are counted in segments, not by step % n);
  7. async, MD crash with unacknowledged messages in state.json, resume, and a Sidecar crash + relaunch after the
     resume: every sample reaches the Sidecar exactly once, in order;
  8. backpressure (protocol §5, decision D4): async, checkpoint every segment, Sidecar paused (SIGSTOP) from step 100.
     With K = 1 the MD waits at a checkpoint (BACKPRESSURE) and its pending buffer never exceeds the derived bound
     (K + 1)(2c + 1) + 2 = 8 messages; every sample reaches the Sidecar exactly once. Negative control K = null (no
     bound, Sidecar resumed only at the last boundary): the buffer exceeds the bound, so the check has power.
     The bound is exact arithmetic on message counts (protocol §5), not a tolerance.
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

pytestmark = [pytest.mark.gpu, pytest.mark.crash]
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
    kinds = [w["what"] for w in waits]
    bp = [w["step"] for w in waits if w["what"] == "BACKPRESSURE"]
    n_samples = sum(1 for _ in open(os.path.join(d, "sidecar", "samples.jsonl")))
    print(f"  async: {len(recs)} versions, (activated, produced) {lags}; MD waits at {kinds} "
          f"(backpressure at checkpoints {bp}); samples received {n_samples} = colvar rows {len(rows)}")
    assert sorted(set(kinds) - {"BACKPRESSURE"}) == ["CHECKPOINT_DONE", "READY", "RESULT"] \
        and len(waits) == 3 + len(bp) and set(bp) <= {300} and n_samples == len(rows)  # 150: first ckpt; 400: final

    # sidecar killed for good (no relaunch): the MD stops at its next checkpoint (D4) with the messages kept
    from om_sampling.runtime.sidecar_client import SidecarError
    d2 = _outdir("A_dead")
    bias, ctx = _setup(ala2, cfg)

    class K(SidecarRunner):
        def _boundary(self, step):
            if step == 150:
                self.process.kill()
            super()._boundary(step)

    k = K(ctx, bias, N, d2, run_id="A", mode="async", checkpoint_every=3, config=cfg, max_relaunches=0)
    with pytest.raises(SidecarError, match="gone"):
        k.run(TOTAL)
    st = json.load(open(os.path.join(d2, "state.json")))
    pend = st["sidecar"]["pending"]
    rows2 = np.loadtxt(os.path.join(d2, "colvar.dat"), comments="#")
    print(f"  async, sidecar killed at 150, max_relaunches 0: MD stopped at checkpoint {st['step']} "
          f"({len(rows2)} colvar rows), gone={k.client.gone}, last sidecar checkpoint {st['sidecar']['ckpt_step']}, "
          f"{len(pend)} pending messages kept (steps {pend[0]['step']}..{pend[-1]['step']})")
    assert st["step"] == 150 and rows2[-1, 0] == 150 and k.client.gone and pend \
        and pend[-1]["message"] == "CHECKPOINT" and pend[-1]["step"] == 150
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    remove_workdir(default_workdir(os.path.join(d2, "sidecar")))  # killed: no BYE cleanup (the mirror seeds the logs)
    del ctx, bias
    bias, ctx = _setup(ala2, cfg, positions=False)
    r = SidecarRunner(ctx, bias, N, d2, run_id="A", mode="async", checkpoint_every=3, config=cfg)
    r.run(TOTAL)  # the same command: resumes at 150, a new Sidecar gets the pending messages
    st = json.load(open(os.path.join(d2, "state.json")))
    rows2 = np.loadtxt(os.path.join(d2, "colvar.dat"), comments="#")
    got = [json.loads(l)["step"] for l in open(os.path.join(d2, "sidecar", "samples.jsonl"))]
    print(f"  resumed: step {st['step']}, {len(st['sidecar']['pending'])} pending; sidecar samples {got} vs colvar "
          f"steps {rows2[:, 0].astype(int).tolist()}")
    assert st["step"] == TOTAL and not st["sidecar"]["pending"] and got == rows2[:, 0].astype(int).tolist()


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


def _paused_run(ala2, name, k):
    """async, checkpoint every segment (c = 1); the Sidecar is SIGSTOPped at boundary 100. With a bound (k not None)
    it is continued 1 s after the MD starts waiting at a checkpoint; without one, at the last boundary. Returns
    (outdir, runner, largest pending buffer seen: after each boundary and right after each CHECKPOINT is sent)."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(ala2, {"max_lag_checkpoints": k})
    d = _outdir(name)
    bias, ctx = _setup(ala2, cfg)

    class B(SidecarRunner):
        paused, peak = False, 0

        def _cont(self):
            if self.paused:
                self.paused = False
                self.process.signal(signal.SIGCONT)

        def _boundary(self, step):
            if step == 100:
                self.process.signal(signal.SIGSTOP)
                self.paused = True
            super()._boundary(step)
            self.peak = max(self.peak, len(self.client.pending))
            if step == TOTAL:
                self._cont()

        def _backpressure(self, step):
            self.peak = max(self.peak, len(self.client.pending))
            k, q = self.max_lag, self.ckpt_seqs
            if self.paused and k is not None and len(q) > k and self.client.sc_ckpt[1] < q[-1 - k][1]:
                threading.Timer(1.0, self._cont).start()  # the MD is about to wait: release the Sidecar later
            super()._backpressure(step)

    r = B(ctx, bias, N, d, run_id=name, mode="async", checkpoint_every=1, config=cfg)
    r.run(TOTAL)
    return d, r, r.peak


def test_async_backpressure(ala2, ref):
    k, c = 1, 1
    bound = (k + 1) * (2 * c + 1) + 2  # protocol §5: messages per checkpoint interval, K + 1 intervals, fresh start
    for name, kk in (("A_bp", k), ("A_bp_unbounded", None)):
        d, r, peak = _paused_run(ala2, name, kk)
        waits = _sync(d)
        bp = [w for w in waits if w["what"] == "BACKPRESSURE"]
        rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")
        got = [json.loads(l)["step"] for l in open(os.path.join(d, "sidecar", "samples.jsonl"))]
        recs = [json.loads(l) for l in open(os.path.join(d, "bias_versions.jsonl"))]
        print(f"  {name} (max_lag_checkpoints {kk}): largest pending buffer {peak} (bound {bound}); backpressure "
              f"waits {[(w['step'], w['behind'], w['pending'], round(w['wait_s'], 2)) for w in bp]} "
              f"(step, waited for, pending, s); samples {len(got)} = colvar rows {len(rows)}")
        assert got == rows[:, 0].astype(int).tolist()  # every sample exactly once, in order
        assert all(x["produced_at_step"] <= x["step"] for x in recs)
        if kk is not None:
            # the wait on the paused Sidecar lasts until the 1 s timer releases it; later waits may be short
            assert bp and max(w["wait_s"] for w in bp) > 0.5 and peak <= bound
        else:
            assert not bp and peak > bound  # negative control: the check would see a missing bound
