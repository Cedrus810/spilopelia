"""MOLINK leg M1 (docs/design_molink_leg.md): PathAMolink + module ost_geom_bias vs the TorchForce leg.

  1. parity: periodic triclinic and non-periodic Systems of free particles, CVs distance / angle / torsion / position
     (x, y, z), biases harmonic / upper_wall / lower_wall with non-default exp / eps / offset, one CV in two biases;
     energy and forces of the bias group on CUDA mixed and double vs PathABias (TorchForce) double and the numpy
     reference. Tolerance: both legs see float32 coordinates (MOLINK always, TorchForce in mixed), so the MOLINK error
     vs TorchForce double must stay within 3x TorchForce's own mixed-vs-double difference on the same frames (plus a
     double-rounding floor); a wrong sign, wrap, image or slot is O(1);
  2. setParameter acts on the next force evaluation; unsupported CV kinds / atom groups are refused by name;
  3. runner: SegmentRunner with an update_schedule (setParameter during the run), uninterrupted vs checkpoint + resume
     in a new Context: final positions / velocities and colvar.dat bitwise equal.
Needs OM_ES_MOLINK_BUILD (molink's CUDA build directory) and build/molink/libost_geom_bias.so.
"""
import math
import os

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
BOX = np.array([[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.3, -0.4, 3.0]])   # OpenMM reduced triclinic form
N_PART = 8


def _cfg(pbc=True):
    from om_sampling.spec import config_from_dict
    cvs = [{"name": "d01", "kind": "distance", "atoms": [0, 1], "pbc": pbc},
           {"name": "a234", "kind": "angle", "atoms": [2, 3, 4], "pbc": pbc},
           {"name": "t1234", "kind": "torsion", "atoms": [1, 2, 3, 4], "pbc": pbc},
           {"name": "t5674", "kind": "torsion", "atoms": [5, 6, 7, 4], "pbc": pbc},
           {"name": "px", "kind": "position", "atoms": [5], "pbc": pbc, "component": "x"},
           {"name": "py", "kind": "position", "atoms": [6], "pbc": pbc, "component": "y"},
           {"name": "pz", "kind": "position", "atoms": [7], "pbc": pbc, "component": "z"}]
    biases = [{"name": "h", "kind": "harmonic", "cvs": ["d01", "t1234", "px", "pz"], "kappa": [300.0, 40.0, 25.0, 60.0],
               "at": [0.9, 2.8, 0.2, -0.3]},
              {"name": "uw", "kind": "upper_wall", "cvs": ["a234", "t5674"], "kappa": [50.0, 7.0], "at": [1.8, -0.5],
               "exp": [4.0, 2.0], "eps": [0.5, 1.0], "offset": [0.1, 0.0]},
              {"name": "lw", "kind": "lower_wall", "cvs": ["py", "d01"], "kappa": [80.0, 120.0], "at": [0.4, 1.4],
               "exp": [2.0, 3.0], "eps": [1.5, 0.7], "offset": [-0.05, 0.2]}]
    return config_from_dict({"cvs": cvs, "biases": biases})


def _system(periodic):
    s = mm.System()
    for _ in range(N_PART):
        s.addParticle(12.0)
    if periodic:
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        f = mm.CustomBondForce("0")       # no bonds: only makes the System periodic for OpenMM
        f.setUsesPeriodicBoundaryConditions(True)
        s.addForce(f)
    return s


def _context(system, precision, periodic):
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    if periodic:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    return ctx


def _legs(periodic):
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    cfg = _cfg(periodic)
    out = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = _system(periodic)
            assert system.usesPeriodicBoundaryConditions() == periodic
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu", **kw)
            out[(leg, prec)] = (pa, _context(system, prec, periodic))
    return cfg, out


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


@pytest.mark.parametrize("periodic", [True, False])
def test_parity_with_torchforce(periodic):
    from om_sampling.bias import reference as bref
    from om_sampling.cv import reference as cref
    cfg, legs = _legs(periodic)
    pa_ref = legs[("torch", "double")][0]
    rng = np.random.default_rng(11 if periodic else 12)
    periods = {c.name: c.period for c in pa_ref.cvs}
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    e_np = []
    for _ in range(200):
        pos = rng.uniform(-1.0, 4.0, (N_PART, 3)) if periodic else rng.uniform(-0.6, 0.6, (N_PART, 3))
        for k, (pa, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
        cvv = cref.evaluate(pa_ref.cvs, pos, BOX if periodic else None, pa_ref.masses)
        e_np.append(bref.energy(pa_ref.biases, cvv, periods))
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    e_np = np.array(e_np)
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    torch_vs_np = np.abs(ref_e - e_np).max()
    print(f"\n  {'periodic' if periodic else 'non-periodic'}: |E| <= {np.abs(ref_e).max():.1f}, |F| <= "
          f"{np.abs(ref_f).max():.1f}; TorchForce double vs numpy {torch_vs_np:.1e}; TorchForce mixed vs double: "
          f"E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs TorchForce double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert torch_vs_np <= floor_e
    # the walls and both harmonic branches are exercised
    assert np.ptp(ref_e) > 1.0


def test_set_parameter_next_evaluation():
    cfg, legs = _legs(True)
    pa_t, ctx_t = legs[("torch", "double")]
    pa_m, ctx_m = legs[("molink", "mixed")]
    pos = np.random.default_rng(3).uniform(0, 3, (N_PART, 3))
    e0 = _eval(ctx_m, pos)[0]
    for ctx in (ctx_t, ctx_m):
        ctx.setParameter("h_at_d01", 1.6)
        ctx.setParameter("uw_kappa_a234", 500.0)
    et, em = _eval(ctx_t, pos)[0], _eval(ctx_m, pos)[0]
    print(f"\n  setParameter: MOLINK {e0:.6f} -> {em:.6f}, TorchForce double {et:.6f}")
    assert abs(em - e0) > 1e-3 and abs(em - et) < 1e-3 * max(1.0, abs(et))


def test_refusals():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.spec import config_from_dict
    s = _system(False)
    cfg = config_from_dict({"cvs": [{"name": "g", "kind": "gyrate", "atoms": [0, 1, 2]}],
                            "biases": [{"name": "h", "kind": "harmonic", "cvs": ["g"], "kappa": [1.0], "at": [0.5]}]})
    with pytest.raises(ValueError, match="kind 'gyrate' has no MOLINK module"):
        PathAMolink(cfg.cvs, cfg.biases, s, None, readout_device="cpu")
    cfg = config_from_dict({"cvs": [{"name": "d", "kind": "distance", "atoms": [[0, 1], 2]}],
                            "biases": [{"name": "h", "kind": "harmonic", "cvs": ["d"], "kappa": [1.0], "at": [0.5]}]})
    with pytest.raises(ValueError, match="single atoms"):
        PathAMolink(cfg.cvs, cfg.biases, _system(False), None, readout_device="cpu")


def test_runner_resume_bitwise():
    """SegmentRunner (umbrella with a schedule: setParameter at every boundary) on the MOLINK leg: one run of 600 steps
    vs 300 steps + resume from the checkpoint in a new Context to 600: bitwise equal."""
    import shutil
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    cvs = [{"name": "d01", "kind": "distance", "atoms": [0, 1]}, {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3]}]
    b = {"name": "us", "kind": "harmonic", "cvs": ["d01", "t"], "kappa": [400.0, 30.0], "at": [0.5, 1.0],
         "update_schedule": [{"step": 0, "at": [0.5, 1.0]}, {"step": 600, "at": [0.9, -2.0]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})
    start = np.array([[1.0, 1.0, 1.0], [1.5, 1.0, 1.0], [1.5, 1.5, 1.0], [2.0, 1.5, 1.4]] + [[2.5, 2.5, 2.5]] * 4)

    def run(d, steps, fresh):
        system = _system(True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261105)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="m1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_m1")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; d01 {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}, t {rows[:, 4].min():.2f}..{rows[:, 4].max():.2f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb


def test_api_force_backend(tmp_path):
    """api.Job with run.force_backend molink (K1): runs a static umbrella on the MOLINK leg, records the backend in
    run.json and identity.json; resuming the same output with force_backend torch is refused by name (like a platform
    change)."""
    import json
    from om_sampling.runtime.api import Job

    def cfg(backend, extra_bias=None):
        biases = [{"name": "us", "kind": "harmonic", "cvs": ["d01"], "kappa": [400.0], "at": [0.6]}]
        if extra_bias:
            biases.append(extra_bias)
        return {"cvs": [{"name": "d01", "kind": "distance", "atoms": [0, 1]}], "biases": biases,
                "run": {"platform": "CUDA", "precision": "mixed", "segment_steps": 25, "checkpoint_every": 2,
                        "temperature_K": 300.0, "friction_per_ps": 5.0, "timestep_ps": 0.002, "force_backend": backend}}

    pos = np.array([[1.0, 1.0, 1.0], [1.5, 1.0, 1.0]] + [[2.0, 2.0, 2.0]] * (N_PART - 2))
    d = tmp_path / "job"
    Job.from_config(cfg("molink"), system=_system(True), positions=pos, box=BOX, outdir=str(d)).run(100)
    ident = json.load(open(d / "identity.json"))
    rec = json.load(open(d / "run.json"))["records"][-1]
    print(f"\n  api: identity platform {ident['platform']}; run.json force_backend {rec['run']['force_backend']}")
    assert ident["platform"].get("force_backend") == "molink" and rec["run"]["force_backend"] == "molink"
    with pytest.raises(ValueError, match="force_backend"):
        Job.from_config(cfg("torch"), system=_system(True), positions=pos, box=BOX, outdir=str(d)).run(200)
    # metad / opes_metad (M2a) and eabf (M2b) also run on the MOLINK leg: tests/molink/test_molink_tables.py, test_molink_eabf.py
