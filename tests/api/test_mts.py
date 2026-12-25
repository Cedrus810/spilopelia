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


# ---- run.mts_integrator: middle (2026-12-22, T137)
def _constrained(groups):
    from openmmtools import testsystems
    t = testsystems.AlanineDipeptideVacuum()                       # HBonds constraints
    for k, f in enumerate(t.system.getForces()):
        f.setForceGroup(groups[k % len(groups)])
    return t


def test_middle_respa_without_friction_is_langevin_middle():
    """k = 1, friction 0 (no noise): the same trajectory as LangevinMiddleIntegrator, with constraints and with the forces
    spread over three groups"""
    import openmm as mm
    from om_sampling.runtime.integrators import MiddleRESPA
    x = []
    for groups, integ in (((0,), mm.LangevinMiddleIntegrator(300, 0, 0.002)), ((5, 0, 3), MiddleRESPA(300, 0.0, 0.002, 5, [0, 3], 1))):
        t = _constrained(groups)
        assert t.system.getNumConstraints() > 0
        integ.setConstraintTolerance(1e-10)
        c = mm.Context(t.system, integ, mm.Platform.getPlatformByName("Reference"))
        c.setPositions(t.positions)
        if not x:                                                  # its result depends on the integrator: one set for both
            c.setVelocitiesToTemperature(300, 7)
            v = c.getState(getVelocities=True).getVelocities(asNumpy=True)
        c.setVelocities(v)
        integ.step(100)
        x.append(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
    d = np.abs(x[0] - x[1]).max()
    print(f"  after 100 steps: max |dx| {d:.1e} nm")
    assert d < 1e-7                                                # the constraint tolerance, amplified over 100 steps


def test_middle_samples_biased_harmonic(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.integrators import MiddleRESPA
    from om_sampling.spec import config_from_dict
    raw = _raw(2)
    raw["run"]["mts_integrator"] = "middle"
    job = Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "m"))
    assert isinstance(job._wired()[0].getIntegrator(), MiddleRESPA)
    Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "s")).run()
    assert json.load(open(tmp_path / "s" / "run.json"))["records"][0]["run"]["mts_integrator"] == "middle"
    x = _x(tmp_path / "s")[200:]
    print(f"middle, k 2: <x> {x.mean():.4f} (exact 0.0600), var {x.var():.5f} (exact {KT / 100:.5f})")
    assert abs(x.mean() - 0.06) < 0.03 and abs(x.var() / (KT / 100) - 1) < 0.25       # as test_mts_samples_biased_harmonic
    for run, msg in (({"mts_integrator": "other", "mts_slow_every": 2}, "openmm or middle"), ({"mts_integrator": "middle"}, "needs run.mts_slow_every")):
        bad = _raw(None)
        bad["run"].update(run)
        with pytest.raises(ValueError, match=msg):
            Job.from_config(config_from_dict(bad), outdir=str(tmp_path / "bad"))


@pytest.mark.parametrize("which", ["openmm", "middle"])
def test_temperature_moves_with_mts(tmp_path, which):
    """remd and st change the temperature of the MTS integrators (MTSLangevinIntegrator has no setTemperature: this
    raised AttributeError before 2026-12-22)"""
    import yaml
    from om_sampling.runtime.remd import REMD
    from om_sampling.runtime.st import ST
    raw = _raw(2, steps=600)
    raw["run"].update(mts_integrator=which, segment_steps=10, checkpoint_every=2)
    T = [300.0, 400.0]
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(dict(raw, remd={"temperatures": T, "exchange_every": 50, "seed": 3})))
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(dict(raw, st={"temperatures": T, "move_every": 50, "seed": 5})))
    r = REMD(str(tmp_path / "r.yaml"), str(tmp_path / "r"))
    assert r.run()["rounds"] == 12
    kt = [c.getIntegrator().getGlobalVariableByName("kT") / 0.00831446261815324 for c in r.ctx]
    assert sorted(kt) == pytest.approx(T)
    ST(str(tmp_path / "s.yaml"), str(tmp_path / "s")).run()
