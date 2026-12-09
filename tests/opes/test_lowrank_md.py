"""lowrank_opes MD side (docs/design_lowrank_opes.md M3, 2026-12-07): PathBLowRank (CustomCVForce, tabulated 1D
factors) gives the Sidecar model's V at the same configuration (spline-level difference), and api.Job runs it end to
end with the Sidecar on Reference (fit, commits, resume)."""
import json
import os

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]

CVS = [{"name": "d1", "kind": "distance", "atoms": [0, 1], "pbc": False},
       {"name": "d2", "kind": "distance", "atoms": [1, 2], "pbc": False},
       {"name": "d3", "kind": "distance", "atoms": [0, 2], "pbc": False}]
LR = {"name": "lr", "kind": "lowrank_opes", "cvs": ["d1", "d2", "d3"], "barrier": 20.0, "temperature": 300.0,
      "pace": 10, "scale": 0.2, "freeze_after": 2000, "frame_every": 5, "reservoir": 128, "rank": 4, "clusters": 2,
      "seed": 3}


def _system():
    import openmm as mm
    system = mm.System()
    for m in (0.0, 12.0, 12.0):
        system.addParticle(m)
    f = mm.CustomBondForce("10*(r-0.45)^2*(r-0.75)^2*100")      # double well in each distance
    f.addBond(0, 1, [])
    f.addBond(1, 2, [])
    system.addForce(f)
    return system


POS = [[0, 0, 0], [0.45, 0, 0], [0.45, 0.6, 0]]


def test_md_energy_equals_sidecar_model():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBLowRank
    from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict({"cvs": CVS, "biases": [LR]})
    m = LowRankOPESMethod(cfg, {})
    rng = np.random.default_rng(0)
    for k in range(80):
        s = [0.45 + 0.3 * (k % 2) + 0.03 * rng.normal(), 0.6 + 0.05 * rng.normal(), 0.75 + 0.05 * rng.normal()]
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.01 * k, "cv": s, "update": True, "initial": False})
    target = m.prepare(800)["lr"]
    assert target["fitted"]
    system = _system()
    pa = PathABias.from_config(cfg, system, None, cuda_graphs=False)
    lr = PathBLowRank(pa, cfg.biases[0], system, cuda_graphs=False)
    lr.cvforce.setForceGroup(5)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    lr.set_values(ctx, target)
    worst = 0.0
    for k in range(10):
        pos = np.array(POS) + 0.05 * rng.normal(size=(3, 3))
        pos[0] = 0
        ctx.setPositions(pos * u.nanometer)
        e = ctx.getState(getEnergy=True, groups={5}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        cv = lr.cv_values(ctx)
        v, _ = m.bias_and_derivatives(cv)
        worst = max(worst, abs(e - v))
    print(f"\n  MD (tabulated factors) vs Sidecar direct V: max |dE| {worst:.2e} kJ/mol over 10 configurations")
    assert worst < 1e-3


def test_api_end_to_end_and_resume(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"cvs": CVS, "biases": [LR], "sidecar": {"method": "lowrank_opes"},
           "run": {"steps": 600, "segment_steps": 10, "checkpoint_every": 10, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261207}}
    d = str(tmp_path / "lr")
    Job.from_config(config_from_dict(raw), system=_system(), positions=POS, outdir=d).run()
    vers = [json.loads(l) for l in open(os.path.join(d, "bias_versions.jsonl"))]
    assert len(vers) > 5
    assert json.load(open(os.path.join(d, "state.json")))["step"] == 600
    Job.from_config(config_from_dict(raw), system=_system(), positions=POS, outdir=d).run(800)   # resume / extend
    assert json.load(open(os.path.join(d, "state.json")))["step"] == 800
    print(f"\n  api: 600 steps, {len(vers)} versions committed; resumed to 800")


def test_md_energy_periodic_cvs():
    """A torsion (periodic basis, not rotated) and two distances: MD energy == Sidecar V (spline level), on
    configurations inside the sampled region (V well above its eps floor)."""
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBLowRank
    from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
    from om_sampling.spec import config_from_dict
    cvs = [{"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3], "pbc": False},
           {"name": "a", "kind": "distance", "atoms": [0, 2], "pbc": False},
           {"name": "b", "kind": "distance", "atoms": [1, 3], "pbc": False}]
    cfg = config_from_dict({"cvs": cvs, "biases": [dict(LR, cvs=["t", "a", "b"])]})
    m = LowRankOPESMethod(cfg, {})
    system = mm.System()
    for _ in range(4):
        system.addParticle(12.0)
    pa = PathABias.from_config(cfg, system, None, cuda_graphs=False)
    f = PathBLowRank(pa, cfg.biases[0], system, cuda_graphs=False)
    f.cvforce.setForceGroup(5)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    base = np.array([[0, 0.3, 0], [0, 0, 0], [0.4, 0, 0], [0.4, -0.3, 0.0]])   # trans: torsion ~ pi (wraps)
    rng = np.random.default_rng(1)
    for k in range(120):
        ctx.setPositions((base + 0.04 * rng.normal(size=(4, 3))) * u.nanometer)
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.01 * k, "cv": [float(x) for x in f.cv_values(ctx)],
                     "update": True, "initial": False})
    f.set_values(ctx, m.prepare(1200)["lr"])
    floor = m.kbt * m.pref * np.log(m.eps)
    worst, vs = 0.0, []
    for k in range(12):
        ctx.setPositions((base + 0.03 * rng.normal(size=(4, 3))) * u.nanometer)
        e = ctx.getState(getEnergy=True, groups={5}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        v = m.bias_and_derivatives(f.cv_values(ctx))[0]
        worst, vs = max(worst, abs(e - v)), vs + [v]
    print(f"\n  periodic: MD vs Sidecar V max |dE| {worst:.2e} kJ/mol; V in [{min(vs):.2f}, {max(vs):.2f}], "
          f"eps floor {floor:.2f}")
    assert min(vs) > floor + 5.0 and worst < 1e-3
