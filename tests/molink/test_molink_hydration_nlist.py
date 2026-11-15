"""Hydration on molink's neighbor list (ost_geom_bias 0.7.0; molink/docs/NEIGHBOR_LIST_DESIGN.md step 4; user 2026-11-10
"搞起来"). List mode must give the all-pairs numbers bit for bit (a pair missing from the list is beyond the nonbonded
cutoff >= r_off, so its q = 1 exactly in the all-pairs evaluation too; same products, same order), so the criterion is
equality, not a tolerance:

  1. DHFR (periodic, PME 0.9 nm): two hydration CVs (L = 25, one tile; L = 70, three tiles) plus a coordination CV,
     PathAMolink all pairs vs list mode, mixed and double: energy and forces equal on 12 frames, incl. frames moved by
     0.1 nm (several waters enter / leave the window);
  2. trajectory: the list-mode Context runs 1000 Langevin steps (list rebuilds, atom reordering); every 100 steps its
     positions go to the all-pairs Context: the bias group equal; and with DeterministicForces on both Contexts the
     whole trajectories (all pairs vs list, same seed) are bitwise equal;
  3. path B: a 1D metad table over the hydration CV, PathBMolink all pairs vs list mode, equal;
  4. create errors (no list declared, wrong groups, d_max < r_off) by reason;
  5. runner: SegmentRunner in list mode, uninterrupted vs checkpoint + resume: bitwise.
Needs OM_ES_MOLINK_BUILD = molink's neighbor-list build (MOLINKForce.addNeighborList) and the 0.7.0 module.
"""
import json
import os
import shutil

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import OUT
from test_molink_rmsd import BOX, _context, _dhfr, _eval


def _has_lists():
    try:
        from om_sampling.runtime.molink_force import molinkforce
        return hasattr(molinkforce().MOLINKForce, "addNeighborList")
    except Exception:
        return False


pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set"),
              pytest.mark.skipif(not _has_lists(), reason="molink build without addNeighborList")]


def _pair_legs(cvs, biases, make_system, topology, box, warm, precs=("mixed", "double"), integrator=None):
    from om_sampling.runtime.molink_force import PathAMolink
    legs = {}
    for mode in ("all", "list"):
        for prec in precs:
            system = make_system()
            pa = PathAMolink(cvs, biases, system, topology, force_group=1, readout_device="cpu",
                             hydration_neighbor_list=(mode == "list"))
            ctx = _context(system, prec, True, integrator() if integrator else None, box=box)
            ctx.setPositions(warm * u.nanometer)
            ctx.getState(getPositions=True)
            legs[(mode, prec)] = (pa, ctx)
    return legs


def _dhfr_case():
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    water_o = tuple(a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O")
    heavy = lambda lo, hi: [a.index for a in atoms if lo <= a.residue.index < hi and a.element.symbol != "H"]
    s25, s70 = tuple(heavy(20, 30)[:25]), tuple(heavy(40, 60)[:70])
    cvs = [CVSpec("n25", "hydration", (water_o, s25), True, {"r_on": 0.325, "r_off": 0.375}),
           CVSpec("n70", "hydration", (water_o, s70), True, {"r_on": 0.30, "r_off": 0.45}),
           CVSpec("coord", "coordination", (s25[:4], s70[:4]), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("n25", "n70", "coord"), {"kappa": [2.0, 1.0, 5.0], "at": [5.0, 20.0, 1.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prm, pos0, box, cvs, biases, make


# ---------------------------------------------------------------- 1. DHFR: list mode == all pairs

def test_list_equals_all_pairs():
    prm, pos0, box, cvs, biases, make = _dhfr_case()
    legs = _pair_legs(cvs, biases, make, prm.topology, box, pos0)
    cfg = legs[("list", "mixed")][0].module_config
    assert cfg["hyd_list"] == [1, 1] and legs[("all", "mixed")][0].module_config["hyd_list"] == [0, 0]
    rng = np.random.default_rng(61)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(8)] + \
             [pos0 + rng.normal(0, 0.1, pos0.shape) for _ in range(4)]
    worst, n_eq = 0.0, 0
    for prec in ("mixed", "double"):
        for x in frames:
            ea, fa = _eval(legs[("all", prec)][1], x)
            el, fl = _eval(legs[("list", prec)][1], x)
            worst = max(worst, abs(ea - el), float(np.abs(fa - fl).max()))
            n_eq += int(ea == el and np.array_equal(fa, fl))
    e = [_eval(legs[("all", "mixed")][1], x)[0] for x in frames]
    print(f"\n  DHFR list vs all pairs: {n_eq}/{2 * len(frames)} evaluations bitwise equal (max |diff| {worst:.1e}); "
          f"E {min(e):.2f}..{max(e):.2f} kJ/mol")
    assert n_eq == 2 * len(frames)


# ---------------------------------------------------------------- 2. along a trajectory of the list-mode Context

def test_trajectory_list_equals_all_pairs():
    """The list-mode Context runs 1000 Langevin steps (OpenMM rebuilds its list and reorders atoms on the way); every 100
    steps its positions go to the all-pairs Context and the bias group (1) must be equal there. (Whole trajectories are
    compared in test_dynamics_bitwise_deterministic: without DeterministicForces two OpenMM CUDA Contexts differ at the
    rounding level in their own group-0 forces even with no neighbor list in either, diag_dynamics2.log.)"""
    prm, pos0, box, cvs, biases, make = _dhfr_case()

    def integ():
        i = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        i.setRandomNumberSeed(20261111)
        return i

    legs = _pair_legs(cvs, biases, make, prm.topology, box, pos0, precs=("mixed",), integrator=integ)
    lst, al = legs[("list", "mixed")][1], legs[("all", "mixed")][1]
    lst.setPositions(pos0 * u.nanometer)
    lst.setVelocitiesToTemperature(300 * u.kelvin, 7)
    same, vals = [], []
    for k in range(10):
        lst.getIntegrator().step(100)
        sl = lst.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
        x = sl.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        el = sl.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        fl = sl.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        ea, fa = _eval(al, x)
        same.append(el == ea and np.array_equal(fl, fa))
        vals.append(legs[("list", "mixed")][0].evaluate_cvs(x, box)[:2])
    vals = np.array(vals)
    print(f"\n  trajectory (DHFR mixed, list-mode Context, 1000 steps): bias group bitwise equal to all pairs at "
          f"{sum(same)}/10 points; n25 {vals[:, 0].min():.2f}..{vals[:, 0].max():.2f}, n70 {vals[:, 1].min():.2f}.."
          f"{vals[:, 1].max():.2f}")
    assert all(same)


def test_dynamics_bitwise_deterministic():
    """With DeterministicForces on both Contexts (OpenMM CUDA is otherwise not bitwise reproducible between Contexts:
    all-pairs vs all-pairs differ by 1.75e-4 kJ/mol/nm in group 0, diag_dynamics2.log), all pairs vs list mode, same
    seed, 1000 Langevin steps: positions and velocities bitwise equal at every 100 steps."""
    from om_sampling.runtime.molink_force import PathAMolink
    prm, pos0, box, cvs, biases, make = _dhfr_case()
    ctx = {}
    for mode in ("all", "list"):
        system = make()
        PathAMolink(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu",
                    hydration_neighbor_list=(mode == "list"))
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261111)
        c = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"),
                       {"Precision": "mixed", "DeterministicForces": "true"})
        c.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        c.setPositions(pos0 * u.nanometer)
        c.setVelocitiesToTemperature(300 * u.kelvin, 7)
        ctx[mode] = c
    same = []
    for k in range(10):
        st = {}
        for mode, c in ctx.items():
            c.getIntegrator().step(100)
            s = c.getState(getPositions=True, getVelocities=True)
            st[mode] = (s.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                        s.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))
        same.append(np.array_equal(st["all"][0], st["list"][0]) and np.array_equal(st["all"][1], st["list"][1]))
    print(f"\n  dynamics with DeterministicForces (DHFR mixed, 1000 steps): all pairs vs list bitwise equal at "
          f"{sum(same)}/10 checkpoints")
    assert all(same)


# ---------------------------------------------------------------- small periodic system with a cutoff NonbondedForce

def _nb_system(n, cutoff=1.0):
    s = mm.System()
    for _ in range(n):
        s.addParticle(16.0)
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(cutoff)
    for _ in range(n):
        nb.addParticle(0.0, 0.1, 0.0)                  # zero charge and LJ: only for OpenMM's neighbor list
    s.addForce(nb)
    return s


# ---------------------------------------------------------------- 3. path B

def test_pathb_list_equals_all_pairs():
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import config_from_dict
    from test_molink_tables import _table
    nl, nw = 6, 120
    rng = np.random.default_rng(67)
    cvs = [{"name": "n", "kind": "hydration", "atoms": [list(range(nl, nl + nw)), list(range(nl))],
            "r_on": 0.3, "r_off": 0.4}]
    b = {"name": "mtd", "kind": "metad", "cvs": ["n"], "sigma": [0.2], "height": 1.0, "pace": 50, "biasfactor": 6.0,
         "temperature": 300.0, "grid_min": [0.0], "grid_max": [12.0], "grid_bin": [48]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})
    start = np.vstack([rng.normal(1.5, 0.15, (nl, 3)), rng.uniform(0, 3.0, (nw, 3))])
    legs = {}
    for mode in ("all", "list"):
        system = _nb_system(nl + nw)
        pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
        pb = PathBMolink(pa, cfg.biases[0], system, force_group=1, hydration_neighbor_list=(mode == "list"))
        ctx = _context(system, "mixed", True)
        ctx.setPositions(start * u.nanometer)
        ctx.getState(getPositions=True)
        pb.set_values(ctx, _table(pb, 3))
        legs[mode] = (pa, ctx)
    frames = [start + rng.normal(0, 0.1, start.shape) for _ in range(10)]
    n_eq = 0
    vals = []
    for x in frames:
        ea, fa = _eval(legs["all"][1], x)
        el, fl = _eval(legs["list"][1], x)
        n_eq += int(ea == el and np.array_equal(fa, fl))
        vals.append(legs["all"][0].evaluate_cvs(x, BOX)[0])
    print(f"\n  path B table over hydration: list vs all pairs bitwise equal {n_eq}/{len(frames)}; "
          f"N {min(vals):.2f}..{max(vals):.2f}")
    assert n_eq == len(frames) and max(vals) > 1.0


# ---------------------------------------------------------------- 4. create errors

GOOD = {"cv_kind": [10], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [1], "term_cv": [0], "term_kind": [0],
        "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
        "term_at": [1], "hyd_cv": [0], "hyd_r_on": [0.3], "hyd_r_off": [0.4], "hyd_nw": [2], "hyd_nl": [1],
        "hyd_solvent": [0, 1], "hyd_solute": [2], "hyd_list": [1]}


def _list_context(config, lists):
    from om_sampling.runtime.molink_force import module_library, molinkforce
    s = _nb_system(4)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(module_library("ost_geom_bias"))
    f.setModuleConfig(json.dumps(config))
    f.addGlobalParameter("k", 1.0)
    f.addGlobalParameter("a", 0.0)
    for name, a, b, d in lists:
        f.addNeighborList(name, a, b, d)
    s.addForce(f)
    return _context(s, "mixed", True)


@pytest.mark.parametrize("lists,reason", [
    ([], "needs a neighbor list named \"hyd0\""),
    ([("hyd0", [0, 1, 3], [2], 0.4)], "groupA = the solvent atoms"),
    ([("hyd0", [0, 1], [2], 0.35)], "needs d_max >= r_off"),
])
def test_create_errors(lists, reason):
    _list_context(GOOD, [("hyd0", [0, 1], [2], 0.4)])          # the good configuration creates
    with pytest.raises(Exception, match=reason):
        _list_context(GOOD, lists)


# ---------------------------------------------------------------- 5. runner resume in list mode

def test_runner_resume_bitwise():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    nl, nw = 4, 60
    rng = np.random.default_rng(71)
    start = np.vstack([rng.normal(1.5, 0.1, (nl, 3)), rng.uniform(0.5, 2.5, (nw, 3))])
    cvs = [{"name": "n", "kind": "hydration", "atoms": [list(range(nl, nl + nw)), list(range(nl))],
            "r_on": 0.3, "r_off": 0.4}]
    b = {"name": "us", "kind": "harmonic", "cvs": ["n"], "kappa": [20.0], "at": [3.0],
         "update_schedule": [{"step": 0, "at": [3.0]}, {"step": 600, "at": [5.0]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _nb_system(nl + nw)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu",
                         hydration_neighbor_list=True)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261111)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="r1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_hydration_nlist")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner (list mode): max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, "
          f"colvar identical {ca == cb}; n {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
    assert rows[:, 3].max() > 0.5
