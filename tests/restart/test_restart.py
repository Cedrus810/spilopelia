"""SegmentRunner restart and versioned parameters (ala2, CUDA mixed, DeterministicForces, CUDA Graphs on).

Run A: straight 0 -> 400 steps. Run B: the same, but crashes at step 250 after its last checkpoint (150), leaving
colvar rows and bias versions beyond the checkpoint; then a fresh System/Context/runner resumes from the outdir.
Checks (exact, no tolerance: same platform, same API call sequence, deterministic forces):
  * final positions and velocities of B are bitwise equal to A;
  * colvar.dat and bias_versions.jsonl of B are identical to A (stale rows were truncated);
  * versioning: the schedule moves phi's restraint centre every segment, so version v is committed at boundary
    (v - 1) * n and the colvar row at step b reports version b/n - 1 (the version that governed (b - n, b]); every
    committed parameter set equals the linear interpolation of the schedule at its step.
"""


import json
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from ala2_case import context
from conftest import OUT

pytestmark = [pytest.mark.gpu, pytest.mark.crash]
N, TOTAL, CRASH = 50, 400, 250


class Crash(Exception):
    pass


def _setup(ala2):
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import config_from_dict
    d = ala2.config.to_dict()
    d["biases"] = [b for b in d["biases"] if b["name"] in ("us", "uw")]
    d["biases"][0]["update_schedule"] = [{"step": 0, "at": [-1.2, 2.9]}, {"step": TOTAL, "at": [1.0, 2.9]}]
    cfg = config_from_dict(d)
    system = ala2.make_system()
    bias = PathABias.from_config(cfg, system, ala2.topology)
    ctx = context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    return cfg, bias, ctx


def _fresh(ala2, outdir, crash_at=None):
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    cfg, bias, ctx = _setup(ala2)
    ctx.setPositions(ala2.frames[0] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)

    class R(SegmentRunner):
        def _commit_schedule(self, step):
            if crash_at is not None and step == crash_at:
                raise Crash(step)
            super()._commit_schedule(step)

    return R(ctx, bias, N, outdir, run_id="restart-test", checkpoint_every=3, config=cfg), ctx


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def test_restart_and_versions(ala2):
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    da, db = os.path.join(OUT, "restart", "A"), os.path.join(OUT, "restart", "B")
    for d in (da, db):
        shutil.rmtree(d, ignore_errors=True)
    ra, ca = _fresh(ala2, da)
    ra.run(TOTAL)
    pa, va = _final(ca)
    rb, cb = _fresh(ala2, db, crash_at=CRASH)
    with pytest.raises(Crash):
        rb.run(TOTAL)
    stale = sum(1 for l in open(os.path.join(db, "colvar.dat")) if not l.startswith("#") and int(l.split()[0]) > 150)
    print(f"  B crashed at step {CRASH}: last checkpoint step {json.load(open(os.path.join(db, 'state.json')))['step']}, "
          f"{stale} colvar rows beyond it")
    assert stale > 0
    del rb, cb
    cfg, bias, cr = _setup(ala2)  # fresh System / Context, no positions set: everything comes from the checkpoint
    SegmentRunner(cr, bias, N, db, run_id="ignored", checkpoint_every=3, config=cfg).run(TOTAL)
    pb, vb = _final(cr)
    dp, dv = np.abs(pa - pb).max(), np.abs(va - vb).max()
    print(f"  A vs resumed B after {TOTAL} steps: max |dpos| {dp:.1e} nm, max |dvel| {dv:.1e} nm/ps")
    for f in ("colvar.dat", "bias_versions.jsonl"):
        same = open(os.path.join(da, f)).read() == open(os.path.join(db, f)).read()
        print(f"  {f}: identical = {same}")
        assert same
    assert dp == 0 and dv == 0
    # versioning
    rows = np.loadtxt(os.path.join(da, "colvar.dat"), comments="#")
    steps, vers = rows[:, 0].astype(int), rows[:, 2].astype(int)
    expect = np.maximum(steps // N - 1, 0)
    assert (vers == expect).all(), list(zip(steps, vers))
    us = next(b for b in cfg.biases if b.name == "us")
    recs = [json.loads(l) for l in open(os.path.join(da, "bias_versions.jsonl"))]
    for r in recs:
        assert r["step"] == r["version"] * N
        for g, v in us.scheduled_values(r["step"]).items():
            assert r["parameters"][g] == pytest.approx(v, abs=1e-12)
    print(f"  {len(recs)} versions, committed at steps {[r['step'] for r in recs]}; colvar versions = steps//{N} - 1")
