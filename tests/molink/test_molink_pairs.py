"""MOLINK leg M3, first CV (docs/design_molink_leg.md; user 2026-11-07 "可以试试"): pair sums (coordination, contacts;
contract §1.1) in ost_geom_bias 0.3.0 vs the TorchForce leg.

  1. parity: periodic triclinic and non-periodic Systems of free particles; two coordination CVs (overlapping groups;
     nn 8 with a cutoff taper), one contacts CV with weights (incl. a negative one), one distance sharing atoms with
     them (forces of the pair kernels add to the geometric ones); harmonic and wall biases. Energy / forces of the
     bias group on CUDA mixed and double vs PathABias (TorchForce) double, bound 3x TorchForce's own mixed-vs-double
     difference + a double-rounding floor (as M1); CV values vs the numpy reference through the readout;
  2. determinism: the same positions give bitwise-equal energy and forces, also after other positions in between
     (no atomics in the pair kernels);
  3. path B: a 2D metad table on (coordination, distance), PathBMolink vs PathBMetaD (as test_molink_tables);
  4. create errors are reported by reason (self pair, duplicate pair, odd nn, bad cutoff, missing pcv entry);
  5. runner: SegmentRunner with a harmonic bias on a coordination CV, uninterrupted vs checkpoint + resume: bitwise.
Needs OM_ES_MOLINK_BUILD and the 0.3.0 module (build.sh, or OM_ES_MOLINK_MODULES pointing at a build of it).
"""
import json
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
N_PART = 40
CVS = [
    {"name": "cA", "kind": "coordination", "atoms": [list(range(0, 12)), list(range(8, 24))], "r0": 0.5, "nn": 6},
    {"name": "cB", "kind": "coordination", "atoms": [list(range(24, 34)), list(range(0, 6))], "r0": 0.4, "nn": 8,
     "cutoff_start": 0.6, "cutoff": 1.0},
    {"name": "ct", "kind": "contacts", "atoms": [[0, 30], [5, 39], [12, 13], [39, 2]], "r0": 0.7, "nn": 4,
     "weights": [1.0, 0.5, -0.3, 2.0]},
    {"name": "d01", "kind": "distance", "atoms": [0, 1]},
]


def _cfg(pbc=True):
    from om_sampling.spec import config_from_dict
    cvs = [dict(c, pbc=pbc) for c in CVS]
    biases = [{"name": "h", "kind": "harmonic", "cvs": ["cA", "ct", "d01"], "kappa": [2.0, 5.0, 300.0],
               "at": [3.0, 0.5, 0.9]},
              {"name": "uw", "kind": "upper_wall", "cvs": ["cB"], "kappa": [40.0], "at": [0.5], "exp": [2.0],
               "eps": [1.0], "offset": [0.0]}]
    return config_from_dict({"cvs": cvs, "biases": biases})


def _system(periodic):
    s = mm.System()
    for _ in range(N_PART):
        s.addParticle(12.0)
    if periodic:
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        f = mm.CustomBondForce("0")
        f.setUsesPeriodicBoundaryConditions(True)
        s.addForce(f)
    return s


def _context(system, precision, periodic, integrator=None):
    ctx = mm.Context(system, integrator or mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                     {"Precision": precision})
    if periodic:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    return ctx


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


def _positions(rng, periodic):
    return rng.uniform(-1.0, 4.0, (N_PART, 3)) if periodic else rng.uniform(-0.8, 0.8, (N_PART, 3))


@pytest.mark.parametrize("periodic", [True, False])
def test_parity_with_torchforce(periodic):
    from om_sampling.bias import reference as bref
    from om_sampling.cv import reference as cref
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    cfg = _cfg(periodic)
    legs = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = _system(periodic)
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu", **kw)
            legs[(leg, prec)] = (pa, _context(system, prec, periodic))
    pa_ref = legs[("torch", "double")][0]
    periods = {c.name: c.period for c in pa_ref.cvs}
    rng = np.random.default_rng(21 if periodic else 22)
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    e_np, s_np, s_ro = [], [], []
    for _ in range(100):
        pos = _positions(rng, periodic)
        for k, (pa, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
        cvv = cref.evaluate(pa_ref.cvs, pos, BOX if periodic else None, pa_ref.masses)
        e_np.append(bref.energy(pa_ref.biases, cvv, periods))
        s_np.append([cvv[c] for c in ("cA", "cB", "ct")])
        ro = legs[("molink", "mixed")][0].cv_values(legs[("molink", "mixed")][1])
        s_ro.append([ro[pa_ref.cv_names.index(c)] for c in ("cA", "cB", "ct")])
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    e_np, s_np, s_ro = np.array(e_np), np.array(s_np), np.array(s_ro)
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    print(f"\n  {'periodic' if periodic else 'non-periodic'}: s ranges cA {s_np[:, 0].min():.2f}..{s_np[:, 0].max():.2f}, "
          f"cB {s_np[:, 1].min():.3f}..{s_np[:, 1].max():.3f}, ct {s_np[:, 2].min():.2f}..{s_np[:, 2].max():.2f}; "
          f"|E| <= {np.abs(ref_e).max():.1f}, |F| <= {np.abs(ref_f).max():.1f}; TorchForce double vs numpy "
          f"{np.abs(ref_e - e_np).max():.1e}; readout vs numpy {np.abs(s_ro - s_np).max():.1e}; "
          f"TorchForce mixed vs double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs TorchForce double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.abs(ref_e - e_np).max() <= floor_e
    assert np.abs(s_ro - s_np).max() <= 1e-9
    assert np.ptp(ref_e) > 1.0 and np.ptp(s_np[:, 1]) > 0.01   # the cutoff CV is not identically 0


def test_deterministic():
    from om_sampling.runtime.molink_force import PathAMolink
    cfg = _cfg(True)
    system = _system(True)
    PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
    ctx = _context(system, "mixed", True)
    rng = np.random.default_rng(5)
    p0 = _positions(rng, True)
    e0, f0 = _eval(ctx, p0)
    same = []
    for _ in range(20):
        _eval(ctx, _positions(rng, True))
        e, f = _eval(ctx, p0)
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"\n  deterministic: {sum(same)}/20 repeats bitwise equal")
    assert all(same)


def test_pathb_table_parity():
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict
    b = {"name": "mtd", "kind": "metad", "cvs": ["cA", "d01"], "sigma": [0.3, 0.1], "height": 1.0, "pace": 50,
         "biasfactor": 6.0, "temperature": 300.0, "grid_min": [0.0, 0.2], "grid_max": [12.0, 2.5], "grid_bin": [30, 25]}
    cfg = config_from_dict({"cvs": CVS, "biases": [b]})
    legs = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = _system(True)
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            pb = (PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1) if leg == "torch"
                  else PathBMolink(pa, cfg.biases[0], system, force_group=1))
            legs[(leg, prec)] = (pb, _context(system, prec, True))
    shape = legs[("torch", "double")][0].grid_shape
    g = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    vals = list((5 + 3 * np.cos(2 * math.pi * g[0] + 0.4) * np.sin(3 * g[1]) + 2 * g[0] * g[1]).flatten(order="F"))
    for pb, ctx in legs.values():
        pb.set_values(ctx, vals)
    rng = np.random.default_rng(31)
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    for _ in range(100):
        pos = _positions(rng, True)
        for k, (pb, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    print(f"\n  path B (cA, d01): |E| <= {np.abs(ref_e).max():.2f}, |F| <= {np.abs(ref_f).max():.1f}; "
          f"PathBMetaD mixed vs double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs PathBMetaD double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.ptp(ref_e) > 0.5


def _module_context(config):
    from om_sampling.runtime.molink_force import module_library, molinkforce
    s = _system(False)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(module_library("ost_geom_bias"))
    f.setModuleConfig(json.dumps(config))
    f.addGlobalParameter("k", 1.0)
    f.addGlobalParameter("a", 0.0)
    s.addForce(f)
    # Reference platform: a Context whose creation fails on CUDA leaks its CUDA context in OpenMM 8.5.2 (~158 MiB each,
    # plain OpenMM too; experiments/2026-11-13_steinhardt/diag_leak*.log); dozens of create-error tests then exhausted
    # the GPU for every later test. The module's create (and its reason strings) is the same on Reference.
    return mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))


@pytest.mark.parametrize("change,reason", [
    ({"pair_j": [0, 2]}, "self pair"),
    ({"pair_i": [0, 1], "pair_j": [1, 0]}, "appears twice"),
    ({"pcv_nn": [5]}, "nn must be an even integer"),
    ({"pcv_cut_start": [0.9], "pcv_cut_end": [0.5]}, "pcv_cut_start < pcv_cut_end"),
    ({"pcv_cut_start": [0.3]}, "must be 0 when pcv_cut_end is 0"),
    ({"pcv_cv": [], "pcv_r0": [], "pcv_nn": [], "pcv_cut_start": [], "pcv_cut_end": []}, "has no pcv_\\* entry"),
    ({"pair_j": [1, 99]}, "atom indices must be integers in"),
])
def test_create_errors(change, reason):
    good = {"cv_kind": [7], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [0], "term_cv": [0], "term_kind": [0],
            "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
            "term_at": [1], "pair_i": [0, 1], "pair_j": [1, 2], "pair_cv": [0, 0], "pair_w": [1.0, 1.0],
            "pcv_cv": [0], "pcv_r0": [0.5], "pcv_nn": [6], "pcv_cut_start": [0.0], "pcv_cut_end": [0.0]}
    _module_context(good)       # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(good, **change))


def test_runner_resume_bitwise():
    """SegmentRunner, harmonic bias on cA and d01 with a schedule, MOLINK leg: one run of 600 steps vs 300 + resume
    from the checkpoint in a new Context to 600: bitwise equal."""
    import shutil
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    b = {"name": "us", "kind": "harmonic", "cvs": ["cA", "d01"], "kappa": [5.0, 400.0], "at": [4.0, 0.6],
         "update_schedule": [{"step": 0, "at": [4.0, 0.6]}, {"step": 600, "at": [8.0, 0.9]}]}
    cfg = config_from_dict({"cvs": CVS, "biases": [b]})
    start = _positions(np.random.default_rng(41), True)

    def run(d, steps, fresh):
        system = _system(True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261107)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        from om_sampling.runtime.openmm_torchforce import SegmentRunner as SR
        SR(ctx, pa, 25, d, run_id="m3", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_m3_pairs")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; cA {rows[:, 3].min():.2f}..{rows[:, 3].max():.2f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
