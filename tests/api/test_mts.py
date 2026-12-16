"""run.mts_slow_every (2026-12-15, TODOLIST 1215 H1): MTSLangevinIntegrator with our forces in one slow group.

Wiring: the path A TorchForce moves to a free force group, the user's forces keep theirs, run.json records it; absent
key = LangevinMiddle as before. Sampling: analytic Harmonic2D (kx 40) + harmonic bias on x (kappa 60 at 0.1) gives
x ~ N(0.06, kT / 100); with k = 2 (inner 2 fs, outer 4 fs) mean and variance must match it. Tolerances are ~5 sigma
of the run's own statistical error (about 800 effective samples: s.e. of the mean 0.0056 nm, of the variance 5 %).
"""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]

KT = 0.0083144626 * 300.0


def _raw(mts, steps=40000):
    run = {"steps": steps, "segment_steps": 25, "checkpoint_every": 400, "platform": "Reference",
           "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261215}
    if mts is not None:
        run["mts_slow_every"] = mts
    return {"system": {"loader": "analytic", "model": "harmonic", "kx": 40.0, "positions": [[0.0, 0.0, 0.0]]},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
            "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": 60.0, "at": 0.1}],
            "run": run}


def _x(d):
    lines = open(d / "colvar.dat").read().splitlines()
    fields = lines[0].split()[2:]
    rows = np.array([[float(v) for v in l.split()] for l in lines[1:] if not l.startswith("#")])
    return rows[:, fields.index("x")]


def test_mts_wiring(tmp_path):
    import openmm as mm
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    job = Job.from_config(config_from_dict(_raw(2, steps=50)), outdir=str(tmp_path / "w"))
    n_user = job.system.getNumForces()
    user_groups = [f.getForceGroup() for f in job.system.getForces()]
    ctx, pa, _, _ = job._wired()
    integ = ctx.getIntegrator()
    assert isinstance(integ, mm.CustomIntegrator)                  # MTSLangevinIntegrator is a CustomIntegrator
    assert abs(integ.getStepSize().value_in_unit(mm.unit.picosecond) - 0.004) < 1e-15
    slow = job.run_opts["mts_slow_group"]
    assert slow == 31 and pa.force.getForceGroup() == slow
    assert [f.getForceGroup() for f in job.system.getForces()[:n_user]] == user_groups
    with pytest.raises(ValueError, match="mts_slow_every"):
        Job.from_config(config_from_dict(dict(_raw(None), run=dict(_raw(None)["run"], mts_slow_every=0))),
                        outdir=str(tmp_path / "bad"))


def test_mts_run_json_and_absent_key(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    for mts in (None, 2):
        d = tmp_path / f"m{mts}"
        Job.from_config(config_from_dict(_raw(mts, steps=100)), outdir=str(d)).run()
        rec = json.load(open(d / "run.json"))["records"][0]["run"]
        assert rec["mts_slow_every"] == mts
        assert rec["mts_slow_group"] == (None if mts is None else 31)
        assert np.all(np.isfinite(_x(d)))


@pytest.mark.parametrize("mts", [None, 2])
def test_mts_samples_biased_harmonic(tmp_path, mts):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    d = tmp_path / f"s{mts}"
    Job.from_config(config_from_dict(_raw(mts)), outdir=str(d)).run()
    x = _x(d)[200:]                                                # drop the first 20 ps
    mean, var = x.mean(), x.var()
    print(f"mts {mts}: <x> {mean:.4f} (exact 0.0600), var {var:.5f} (exact {KT / 100:.5f}), n {len(x)}")
    assert abs(mean - 0.06) < 0.03
    assert abs(var / (KT / 100) - 1) < 0.25
