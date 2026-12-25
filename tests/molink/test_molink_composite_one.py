"""Composite on one MOLINKForce (2026-12-24, docs/design_composite_one_force.md): static biases and every table as modules of one Force against
1 + K Forces, ala2 in water, CUDA mixed: a 2D non-periodic OPES table (kernels fitted on the GPU: two globals of its own), a 1D OPES table, a
periodic metad table, two walls.

1. forces bit for bit, energy to rounding, at 6 frames, with empty tables, after one component's update, after all; async on and off
2. api.Job: a fresh run uses one Force and records it; its resume equals a run that was not interrupted, rows and hills; a run started with the
   old layout (no key in identity.json, as before 2026-12-24) resumes on 1 + K Forces."""
import json
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
CVS = [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "a", "kind": "distance", "atoms": [1, 14]},
       {"name": "b", "kind": "distance", "atoms": [4, 16]}, {"name": "c", "kind": "distance", "atoms": [1, 8]}]
PI = float(np.pi)
OPES = {"kind": "opes_metad", "barrier": 20.0, "temperature": 300.0, "pace": 50}
RAW = {"cvs": CVS, "sidecar": {"method": "composite"}, "biases": [
    {"name": "w1", "kind": "upper_wall", "cvs": ["a"], "kappa": 200.0, "at": 0.5}, {"name": "w2", "kind": "lower_wall", "cvs": ["b"], "kappa": 200.0, "at": 0.45},
    dict(OPES, name="o2", cvs=["a", "b"], sigma=[0.02, 0.02], grid_min=[0.1, 0.1], grid_max=[1.2, 1.2], grid_bin=[60, 60]),
    dict(OPES, name="o1", cvs=["c"], sigma=[0.02], grid_min=[0.1], grid_max=[1.0], grid_bin=[90]),
    {"name": "m", "kind": "metad", "cvs": ["phi"], "sigma": [0.3], "height": 1.0, "pace": 50, "grid_min": [-PI], "grid_max": [PI], "grid_bin": [90]}]}


def _build(one, asynchronous):
    import ala2_case
    from om_sampling.runtime.api import _set_molink_async
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathBMulti
    from om_sampling.spec import config_from_dict
    case, cfg = ala2_case.load(), config_from_dict(RAW)
    system = case.make_system()
    n0 = system.getNumForces()
    pa = PathAMolink.from_config(cfg, system, case.topology)
    comps = [PathBMolink(pa, b, system, host=pa if one else None) for b in cfg.biases[2:]]
    multi = PathBMulti(comps)
    if asynchronous:
        _set_molink_async(pa, multi)
    for k in range(n0, system.getNumForces()):
        system.getForce(k).setForceGroup(5)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*(case.box * u.nanometer))
    return case, system.getNumForces() - n0, multi, ctx


@pytest.mark.parametrize("asynchronous", [False, True])
def test_one_force_equals_many(asynchronous):
    legs = {one: _build(one, asynchronous) for one in (False, True)}
    case = legs[True][0]
    assert legs[False][1] == 4 and legs[True][1] == 1
    if not all(c.opes_gpu for c in legs[True][2].components if c.name == "o2"):
        pytest.skip("OPES table on the host here")
    rng = np.random.default_rng(5)

    def tables(seed):
        r = np.random.default_rng(seed)
        K = np.column_stack([np.ones(40), r.uniform(0.2, 0.9, (40, 2)), np.full((40, 2), 0.03)])
        return {"o2": {"kernels": K, "zed": 0.7, "kdenorm": 40.0}, "o1": 10 * np.sin(np.linspace(0, 7, 91) + seed), "m": 10 * np.cos(np.linspace(-PI, PI, 91)[:-1] + seed)}
    de = 0.0
    for stage, update in (("empty", ()), ("one table", ("o1",)), ("all", ("o2", "o1", "m")), ("one again", ("o2",))):
        t = tables(len(stage))
        for _, _, multi, ctx in legs.values():
            for name in update:
                v = t[name]
                c = multi.component(name)
                c.set_values(ctx, v if isinstance(v, dict) or len(v) == len(c.values) else np.resize(v, len(c.values)))
        for x in [f + rng.normal(0, 0.01, f.shape) for f in case.frames[:6]]:
            r = []
            for _, _, _, ctx in legs.values():
                ctx.setPositions(x * u.nanometer)
                st = ctx.getState(getEnergy=True, getForces=True, groups={5})
                r.append((st.getPotentialEnergy()._value, np.array(st.getForces(asNumpy=True)._value)))
            assert np.array_equal(r[0][1], r[1][1]), stage
            de = max(de, abs(r[0][0] - r[1][0]) / max(1.0, abs(r[0][0])))
        assert np.abs(r[0][1]).max() > 1.0
    print(f"\n  async {asynchronous}: 4 Forces against 1, forces identical in every stage, energy {de:.1e} relative")
    assert de <= 1e3 * EPS64


def _job(d, steps, **run):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = json.loads(json.dumps(RAW))
    raw["system"] = {"loader": "ala2"}
    raw["run"] = dict({"platform": "CUDA", "precision": "mixed", "segment_steps": 50, "checkpoint_every": 4, "force_backend": "molink", "temperature_K": 300.0,
                       "friction_per_ps": 1.0, "timestep_ps": 0.001, "seed": 5}, **run)
    job = Job.from_config(config_from_dict(raw), outdir=d)
    job.run(steps)
    return job.system.getNumForces()


def _dir(name):
    d = os.path.join(OUT, "composite_one", name)
    shutil.rmtree(d, ignore_errors=True)
    return d


def test_job_layouts():
    n = {}
    d = _dir("fresh")
    n["fresh"] = _job(d, 400)
    key = json.load(open(os.path.join(d, "identity.json")))["platform"]
    n["resumed"] = _job(d, 800)
    old = _dir("old")
    n["old"] = _job(old, 400, cv_sharing=False)
    ident = json.load(open(os.path.join(old, "identity.json")))["platform"]
    n["old resumed"] = _job(old, 800)                                   # cv_sharing not given: follows the identity
    print(f"\n  forces in the System {n}")
    assert key["molink_composite_one_force"] is True and "molink_composite_one_force" not in ident
    assert n["fresh"] == n["resumed"] == n["old"] - 3 == n["old resumed"] - 3
    for q in (d, old):
        rows = [l for l in open(os.path.join(q, "colvar.dat")) if not l.startswith("#")]
        assert [int(l.split()[0]) for l in rows] == list(range(0, 801, 50))
        for b in ("o2", "o1", "m"):
            assert sum(1 for _ in open(os.path.join(q, "sidecar", f"hills_{b}.jsonl"))) == 16
