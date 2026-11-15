"""Steinhardt q4 / q6 on molink's neighbor list (ost_geom_bias 0.8.3; docs/design_steinhardt.md §4 step 4; user
2026-11-13 "可以"). List mode must give the all-pairs numbers bit for bit (a pair missing from the list is beyond the
nonbonded cutoff >= the CV's cutoff, where sigma and its gradient are exactly 0 and the all-pairs loops skip it too;
same loops, lanes and sums), so the criterion is equality, not a tolerance:

  1. DHFR (periodic, PME 0.9 nm): q6 over 2000 water oxygens (one group: list over the group, groupB empty), q4 with
     disjoint groups (water oxygens x protein heavy atoms: groupA / groupB), q6 with overlapping groups (union list),
     plus a coordination CV; PathAMolink all pairs vs list mode, mixed and double, 12 frames incl. ones moved by 0.1 nm;
  2. trajectory: the list-mode Context runs 1000 Langevin steps (list rebuilds, atom reordering); every 100 steps its
     positions go to the all-pairs Context: the bias group equal;
  3. path B: a 1D metad table over q6, PathBMolink all pairs vs list mode, equal;
  4. create errors (no list declared, wrong groups, d_max < cutoff) by reason;
  5. runner: SegmentRunner in list mode, uninterrupted vs checkpoint + resume: bitwise.
Needs OM_ES_MOLINK_BUILD = molink's neighbor-list build and the 0.8.3 module.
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
from test_molink_hydration_nlist import _has_lists, _nb_system
from test_molink_rmsd import BOX, _context, _dhfr, _eval

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set"),
              pytest.mark.skipif(not _has_lists(), reason="molink build without addNeighborList")]
SW = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}


def _legs(cvs, biases, make_system, topology, box, warm, precs=("mixed", "double"), integrator=None):
    from om_sampling.runtime.molink_force import PathAMolink
    legs = {}
    for mode in ("all", "list"):
        for prec in precs:
            system = make_system()
            pa = PathAMolink(cvs, biases, system, topology, force_group=1, readout_device="cpu",
                             steinhardt_neighbor_list=(mode == "list"))
            ctx = _context(system, prec, True, integrator() if integrator else None, box=box)
            ctx.setPositions(warm * u.nanometer)
            ctx.getState(getPositions=True)
            legs[(mode, prec)] = (pa, ctx)
    return legs


def _dhfr_case():
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    water_o = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
    heavy = [a.index for a in atoms if a.residue.index < 40 and a.element.symbol != "H"][:300]
    ca = [a.index for a in atoms if a.name == "CA"][:12]
    cvs = [CVSpec("q6w", "q6", (tuple(water_o[:2000]),), True, dict(SW)),
           CVSpec("q4p", "q4", (tuple(water_o[2000:2600]), tuple(heavy)), True, dict(SW, cutoff=0.45)),
           CVSpec("q6o", "q6", (tuple(water_o[3000:3300]), tuple(water_o[3200:3600])), True, dict(SW)),
           CVSpec("coord", "coordination", (tuple(ca[:6]), tuple(ca[6:])), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("q6w", "q4p", "q6o", "coord"),
                       {"kappa": [500.0, 300.0, 400.0, 5.0], "at": [0.3, 0.2, 0.3, 2.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prm, pos0, box, cvs, biases, make


# ---------------------------------------------------------------- 1. DHFR: list mode == all pairs

def test_list_equals_all_pairs():
    prm, pos0, box, cvs, biases, make = _dhfr_case()
    legs = _legs(cvs, biases, make, prm.topology, box, pos0)
    cfg = legs[("list", "mixed")][0].module_config
    assert cfg["st_list"] == [1, 1, 1] and legs[("all", "mixed")][0].module_config["st_list"] == [0, 0, 0]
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
    vals = np.array([legs[("all", "mixed")][0].evaluate_cvs(x, box)[:3] for x in frames[:3]])
    print(f"\n  DHFR list vs all pairs: {n_eq}/{2 * len(frames)} evaluations bitwise equal (max |diff| {worst:.1e}); "
          f"q6w {vals[:, 0].min():.4f}..{vals[:, 0].max():.4f}, q4p {vals[:, 1].min():.4f}..{vals[:, 1].max():.4f}, "
          f"q6o {vals[:, 2].min():.4f}..{vals[:, 2].max():.4f}")
    assert n_eq == 2 * len(frames) and np.all(vals > 0)


# ---------------------------------------------------------------- 2. along a trajectory of the list-mode Context

def test_trajectory_list_equals_all_pairs():
    prm, pos0, box, cvs, biases, make = _dhfr_case()

    def integ():
        i = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        i.setRandomNumberSeed(20261113)
        return i

    legs = _legs(cvs, biases, make, prm.topology, box, pos0, precs=("mixed",), integrator=integ)
    lst, al = legs[("list", "mixed")][1], legs[("all", "mixed")][1]
    lst.setPositions(pos0 * u.nanometer)
    lst.setVelocitiesToTemperature(300 * u.kelvin, 7)
    same = []
    for k in range(10):
        lst.getIntegrator().step(100)
        sl = lst.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
        x = sl.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        el = sl.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        fl = sl.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        ea, fa = _eval(al, x)
        same.append(el == ea and np.array_equal(fl, fa))
    print(f"\n  trajectory (DHFR mixed, list-mode Context, 1000 steps): bias group bitwise equal to all pairs at "
          f"{sum(same)}/10 points")
    assert all(same)


# ---------------------------------------------------------------- 3. path B

def test_pathb_list_equals_all_pairs():
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import config_from_dict
    from test_molink_tables import _table
    n = 120
    rng = np.random.default_rng(67)
    cvs = [dict({"name": "q", "kind": "q6", "atoms": [list(range(n))]}, **SW)]
    b = {"name": "mtd", "kind": "metad", "cvs": ["q"], "sigma": [0.05], "height": 1.0, "pace": 50, "biasfactor": 6.0,
         "temperature": 300.0, "grid_min": [0.0], "grid_max": [1.0], "grid_bin": [40]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})
    start = rng.uniform(0.5, 2.0, (n, 3))
    legs = {}
    for mode in ("all", "list"):
        system = _nb_system(n)
        pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
        pb = PathBMolink(pa, cfg.biases[0], system, force_group=1, steinhardt_neighbor_list=(mode == "list"))
        ctx = _context(system, "mixed", True)
        ctx.setPositions(start * u.nanometer)
        ctx.getState(getPositions=True)
        pb.set_values(ctx, _table(pb, 3))
        legs[mode] = (pa, ctx)
    frames = [start + rng.normal(0, 0.1, start.shape) for _ in range(10)]
    n_eq, vals = 0, []
    for x in frames:
        ea, fa = _eval(legs["all"][1], x)
        el, fl = _eval(legs["list"][1], x)
        n_eq += int(ea == el and np.array_equal(fa, fl))
        vals.append(legs["all"][0].evaluate_cvs(x, BOX)[0])
    print(f"\n  path B table over q6: list vs all pairs bitwise equal {n_eq}/{len(frames)}; "
          f"q6 {min(vals):.3f}..{max(vals):.3f}")
    assert n_eq == len(frames) and min(vals) > 0


# ---------------------------------------------------------------- 4. create errors

GOOD = {"cv_kind": [13], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [1], "term_cv": [0], "term_kind": [0],
        "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
        "term_at": [1], "st_cv": [0], "st_l": [6], "st_r0": [0.3], "st_nn": [6], "st_start": [0.35], "st_end": [0.42],
        "st_na": [2], "st_nb": [2], "st_centres": [0, 1], "st_neigh": [2, 3], "st_list": [1]}
LGOOD = dict(GOOD, st_local=[1], st_lr0=[0.35], st_lnn=[8], st_lstart=[0.42], st_lend=[0.55])


def _list_context(config, lists):
    """Reference platform: a failed CUDA Context leaks its CUDA context (OpenMM 8.5.2; test_molink_rmsd._module_context)."""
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
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    return ctx


@pytest.mark.parametrize("cfg,lists,reason", [
    (GOOD, [], "needs a neighbor list named \"st0\""),
    (GOOD, [("st0", [0, 1, 2], [3], 0.5)], "groupA = the centres and groupB = the neighbours"),
    (GOOD, [("st0", [0, 1], [2, 3], 0.4)], "needs d_max >= cutoff"),
    (dict(GOOD, st_neigh=[1, 2]), [("st0", [0, 1], [1, 2], 0.5)], "groupA = centres \\+ neighbours \\(union\\)"),
    (dict(GOOD, st_list=[2]), [("st0", [0, 1], [2, 3], 0.5)], "st_list must be 0"),
    # module 0.8.5: a LOCAL_Q CV in list mode also needs "stl<CV>" over its centres with d_max >= st_lend
    (LGOOD, [("st0", [0, 1], [2, 3], 0.5)], "also needs a neighbor list named \"stl0\""),
    (LGOOD, [("st0", [0, 1], [2, 3], 0.5), ("stl0", [0, 1], [2], 0.6)], "groupA = the centres and groupB empty"),
    (LGOOD, [("st0", [0, 1], [2, 3], 0.5), ("stl0", [0, 1], [], 0.5)], "needs d_max >= st_lend"),
])
def test_create_errors(cfg, lists, reason):
    _list_context(GOOD, [("st0", [0, 1], [2, 3], 0.5)])                       # disjoint groups create
    _list_context(dict(GOOD, st_neigh=[1, 2]), [("st0", [0, 1, 2], [], 0.5)])  # overlapping: union, groupB empty
    _list_context(LGOOD, [("st0", [0, 1], [2, 3], 0.5), ("stl0", [0, 1], [], 0.6)])   # LOCAL_Q with both lists
    with pytest.raises(Exception, match=reason):
        _list_context(cfg, lists)


# ---------------------------------------------------------------- 5. runner resume in list mode

def test_runner_resume_bitwise():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    n = 60
    rng = np.random.default_rng(71)
    start = rng.uniform(0.6, 1.8, (n, 3))
    cvs = [dict({"name": "q", "kind": "q6", "atoms": [list(range(n))]}, **SW)]
    b = {"name": "us", "kind": "harmonic", "cvs": ["q"], "kappa": [300.0], "at": [0.3],
         "update_schedule": [{"step": 0, "at": [0.3]}, {"step": 600, "at": [0.5]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _nb_system(n)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu",
                         steinhardt_neighbor_list=True)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261113)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="sn1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_steinhardt_nlist")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner (list mode): max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, "
          f"colvar identical {ca == cb}; q6 {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
    assert rows[:, 3].max() > 0.05
