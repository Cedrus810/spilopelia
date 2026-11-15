"""MOLINK leg M3, second CV (2026-11-07, user "继续往下做"): ALPHARMSD / ANTIBETARMSD with type drmsd (contract §1.3)
in ost_geom_bias 0.3.0 (cv_kind 8) vs the TorchForce leg (backends/torch/secondary.py); A4 (module 0.8.1, 2026-11-13,
user "A4 写代码"): types optimal / simple (ss_type, ssRmsdKernel; TorchForce leg: rmsd.segment_msd).

DHFR (openmmtools JAC, periodic, one protein molecule): alpharmsd over residues 0..59, antibetarmsd (intra) over 0..39
with and without a strands cutoff, plus a coordination CV sharing atoms (sum CVs of both kinds in one module).
Frames: the crd structure plus N(0, 0.02 nm) noise (moves the switches off their plateaus).
  1. parity: energy / forces of the bias group, MOLINK mixed / double vs TorchForce double, bound 3x TorchForce's own
     mixed-vs-double difference + 1e3 eps (as M1); CV readout vs the numpy reference;
  2. determinism: same positions -> bitwise-equal energy and forces after other positions in between;
  Both run for type drmsd, optimal, simple, and "mixed" (alpha optimal, beta simple, betac drmsd in one module: both
  segment kernels launched).
  3. runner: SegmentRunner on DHFR with an alpharmsd optimal umbrella and a schedule: two fresh Contexts bitwise up to
     the resume point (resume itself is not bitwise on DHFR for any backend, see the test's docstring).
(Until 0.8.1 optimal / simple were refused by name.)
"""
import shutil
import os

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _dhfr():
    import openmmtools
    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    return prm, pos, box


def _specs(ss_type="drmsd"):
    from om_sampling.spec import BiasSpec, CVSpec
    ta, tb, tc = ("optimal", "simple", "drmsd") if ss_type == "mixed" else (ss_type,) * 3
    cvs = [CVSpec("alpha", "alpharmsd", (), True, {"type": ta, "residues": list(range(60))}),
           CVSpec("beta", "antibetarmsd", (), True, {"type": tb, "residues": list(range(40)), "style": "intra"}),
           CVSpec("betac", "antibetarmsd", (), True, {"type": tc, "residues": list(range(40)), "style": "intra",
                                                       "strands_cutoff": 0.9}),
           CVSpec("coord", "coordination", ((0, 4, 8, 12, 16), (20, 24, 28, 32)), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("alpha", "beta", "betac", "coord"),
                       {"kappa": [10.0, 40.0, 40.0, 5.0], "at": [30.0, 0.5, 0.2, 2.0]})]
    return cvs, biases


def _legs(ss_type):
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    prm, pos, box = _dhfr()
    cvs, biases = _specs(ss_type)
    legs = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu", **kw)
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": prec})
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
            legs[(leg, prec)] = (pa, ctx)
    return legs, pos, box


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


@pytest.mark.parametrize("ss_type", ["drmsd", "optimal", "simple", "mixed"])
def test_parity_and_determinism(ss_type):
    from om_sampling.cv import reference as cref
    legs, pos0, box = _legs(ss_type)
    pa_ref = legs[("torch", "double")][0]
    rng = np.random.default_rng(17)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(20)]
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    s_np, s_ro = [], []
    for pos in frames:
        for k, (pa, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
        cvv = cref.evaluate(pa_ref.cvs, pos, box, pa_ref.masses)
        s_np.append([cvv[c] for c in ("alpha", "beta", "betac", "coord")])
        ro = legs[("molink", "mixed")][0].cv_values(legs[("molink", "mixed")][1])
        s_ro.append([ro[pa_ref.cv_names.index(c)] for c in ("alpha", "beta", "betac", "coord")])
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    s_np, s_ro = np.array(s_np), np.array(s_ro)
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    n_seg = {c.name: len(c.parameters.get("segments", ())) for c in pa_ref.cvs}
    print(f"\n  [{ss_type}] segments {n_seg}; s ranges alpha {s_np[:, 0].min():.2f}..{s_np[:, 0].max():.2f}, beta "
          f"{s_np[:, 1].min():.3f}..{s_np[:, 1].max():.3f}, betac {s_np[:, 2].min():.3f}..{s_np[:, 2].max():.3f}; "
          f"|E| <= {np.abs(ref_e).max():.1f}, |F| <= {np.abs(ref_f).max():.1f}; readout vs numpy "
          f"{np.abs(s_ro - s_np).max():.1e}; TorchForce mixed vs double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs TorchForce double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.abs(s_ro - s_np).max() <= 1e-9
    assert np.ptp(s_np[:, 0]) > 0 and np.ptp(s_np[:, 1]) > 0 and np.ptp(s_np[:, 2]) > 0   # switches not on plateaus
    if ss_type == "drmsd":
        assert np.ptp(s_np[:, 0]) > 0.1 and np.ptp(s_np[:, 1]) > 1e-3
    # determinism
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


def test_runner_two_contexts_bitwise():
    """SegmentRunner on DHFR (PME, mixed, DeterministicForces), harmonic umbrella on alpharmsd type optimal (residues
    0..59) with a schedule, MOLINK leg: two fresh Contexts with the same API sequence give bitwise-equal colvar rows up
    to step 100 (the module is deterministic inside a run). Resuming from the checkpoint at step 100 is NOT bitwise on
    DHFR for any backend - the TorchForce leg with a plain distance CV diverges at the same row
    (experiments/2026-11-13_molink_ss_rmsd/diag_resume.log; cause not investigated) - so the rows after the resume are
    only printed. The bitwise resume checks of the other MOLINK test files use free particles."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    prm, pos, box = _dhfr()
    cvs = [{"name": "a", "kind": "alpharmsd", "residues": list(range(60)), "type": "optimal"}]
    b = {"name": "us", "kind": "harmonic", "cvs": ["a"], "kappa": [5.0], "at": [10.0],
         "update_schedule": [{"step": 0, "at": [10.0]}, {"step": 200, "at": [14.0]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, prm.topology, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261113)
        # DeterministicForces: OpenMM CUDA's own (PME) forces are not bitwise reproducible between two Contexts
        # without it (experiments/2026-11-11_molink_neighbor_hydration/diag_dynamics2.log); the other runner tests
        # use free particles, which have no nonbonded force
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"),
                         {"Precision": "mixed", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        if fresh:
            ctx.setPositions(pos * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 7)
        SegmentRunner(ctx, pa, 25, d, run_id="ss1", checkpoint_every=2, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_a4_ss")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 200, True)
    run(b_, 100, True)
    pb, vb = run(b_, 200, False)
    ra = [l for l in open(os.path.join(a, "colvar.dat")) if not l.startswith("#")]
    rb = [l for l in open(os.path.join(b_, "colvar.dat")) if not l.startswith("#")]
    pre = [i for i, l in enumerate(ra) if int(l.split()[0]) <= 100]
    same_pre = all(ra[i] == rb[i] for i in pre)
    first = next((ra[i].split()[0] for i in range(len(ra)) if ra[i] != rb[i]), None)
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: rows to step 100 identical {same_pre} ({len(pre)} rows); first differing row after the resume: "
          f"step {first}; final max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}; "
          f"alpha {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert same_pre and len(pre) == 5


def _ss_config(ss_type):
    from om_sampling.cv.protein import ALPHA_REFERENCE_NM
    return {"cv_kind": [8], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [0], "term_cv": [0], "term_kind": [0],
            "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
            "term_at": [1], "ss_cv": [0], "ss_alpha": [1], "ss_r0": [0.08], "ss_d0": [0.0], "ss_nn": [8],
            "ss_mm": [12], "ss_bond": [0.17], "ss_cut": [0.0],
            "ss_ref": [float(v) for v in np.asarray(ALPHA_REFERENCE_NM).reshape(-1)], "ss_seg_cv": [0],
            "ss_seg_atoms": list(range(30)), "ss_type": ss_type}


@pytest.mark.parametrize("ss_type,reason", [([3], "ss_type must be 0 \\(drmsd\\), 1 \\(optimal\\) or 2 \\(simple\\)"),
                                            ([1, 1], "ss_type must hold one entry per SS CV")])
def test_create_errors(ss_type, reason):
    import json
    from om_sampling.runtime.molink_force import module_library, molinkforce

    def make(cfg):
        s = mm.System()
        for _ in range(30):
            s.addParticle(12.0)
        f = molinkforce().MOLINKForce("abi.module")
        f.setModuleLibrary(module_library("ost_geom_bias"))
        f.setModuleConfig(json.dumps(cfg))
        f.addGlobalParameter("k", 1.0)
        f.addGlobalParameter("a", 0.0)
        s.addForce(f)
        # Reference platform: a Context whose creation fails on CUDA leaks its CUDA context in OpenMM 8.5.2 (~158 MiB each,
        # plain OpenMM too; experiments/2026-11-13_steinhardt/diag_leak*.log); dozens of create-error tests then exhausted
        # the GPU for every later test. The module's create (and its reason strings) is the same on Reference.
        return mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))

    for good in ([0], [1], [2]):
        make(_ss_config(good))        # every valid type creates
    with pytest.raises(Exception, match=reason):
        make(_ss_config(ss_type))
