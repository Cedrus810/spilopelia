"""MOLINK leg A6 (docs/design_steinhardt.md, docs/design_molink_leg.md §3.2; user 2026-11-13 "可以   施工前改文档。。。
然后 开始准备开干", S1 = "b"): Steinhardt q4 / q6 (contract §1.5) in ost_geom_bias 0.8.2 (cv_kind 13) vs the TorchForce
leg (backends/torch/steinhardt.py) and the numpy reference (cv/reference.py: scipy sph_harm_y).

  1. parity (DHFR, periodic): q6 over 400 water oxygens (one group), q4 with 200 water oxygens as centres and 300
     protein heavy atoms as neighbours (many isolated centres), plus a coordination CV; bound 3x TorchForce's own
     mixed-vs-double difference + 1e3 eps (as M1-A4); readout vs numpy; determinism;
  2. split cluster: free particles in a triclinic box, the cluster wrapped onto other cell faces;
  3. edge cases (non-periodic, CUDA double, both legs on the float32 positions the module sees): some isolated
     centres; every centre isolated (value and forces exactly 0); energy to 1e3 eps64, forces to the float32 rounding of
     the ABI forces buffer (2 eps32 max |F|, as test_molink_pathmsd);
  4. create errors by reason;
  5. runner: SegmentRunner with a q6 umbrella and a schedule (free particles, periodic): resume bitwise.
Needs OM_ES_MOLINK_BUILD and the 0.8.2 module.
"""
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import openmm.app as app
import pytest

from conftest import EPS64, OUT
from test_molink_groups import _legs
from test_molink_rmsd import BOX, _compare, _context, _dhfr, _eval, _free_system, _module_context

EPS32 = float(np.finfo(np.float32).eps)
pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
SW = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}


# ---------------------------------------------------------------- 1. DHFR parity + determinism

def test_parity_and_determinism():
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    water_o = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
    heavy = [a.index for a in atoms if a.residue.index < 40 and a.element.symbol != "H"][:300]
    ca = [a.index for a in atoms if a.name == "CA"][:12]
    cvs = [CVSpec("q6w", "q6", (tuple(water_o[:400]),), True, dict(SW)),
           CVSpec("q4p", "q4", (tuple(water_o[400:600]), tuple(heavy)), True, dict(SW, cutoff=0.45)),
           CVSpec("coord", "coordination", (tuple(ca[:6]), tuple(ca[6:])), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("q6w", "q4p", "coord"), {"kappa": [500.0, 300.0, 5.0], "at": [0.3, 0.2, 2.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    rng = np.random.default_rng(19)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(10)]
    s_np = _compare(legs, frames, ["q6w", "q4p", "coord"], legs[("torch", "double")][0], box,
                    tag="DHFR (q6 over 400 water O; q4 water O x protein heavy atoms)")
    from om_sampling.cv.reference import steinhardt_atoms
    pa = legs[("torch", "double")][0]
    _, ns = steinhardt_atoms(pa.cvs[pa.cv_names.index("q4p")], frames[0], box, True)
    print(f"  q4p: {(ns == 0).sum()} of {len(ns)} centres isolated in frame 0")
    assert (ns == 0).any() and (ns > 0).any() and np.all(s_np[:, :2] > 0)
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


# ---------------------------------------------------------------- 2. split cluster across the cell faces

def test_split_cluster():
    from om_sampling.spec import BiasSpec, CVSpec
    n = 30
    rng = np.random.default_rng(37)
    cluster = rng.normal(0, 0.25, (n, 3))
    cvs = [CVSpec("q6", "q6", (tuple(range(n)),), True, dict(SW)),
           CVSpec("q4", "q4", (tuple(range(15)), tuple(range(5, n))), True, dict(SW))]
    biases = [BiasSpec("h", "harmonic", ("q6", "q4"), {"kappa": [400.0, 300.0], "at": [0.3, 0.2]})]
    inv = np.linalg.inv(BOX)
    frames, split = [], 0
    for k in range(8):
        x = cluster + rng.normal(0, 0.02, (n, 3)) + rng.uniform(-0.3, 0.3, 3)
        xw = x - np.floor(x @ inv) @ BOX
        split += int(np.abs(xw - x).max() > 1.0)
        frames.append(xw)
    print(f"\n  split: {split}/8 frames have particles wrapped to other cell faces")
    assert split >= 6
    legs = _legs(cvs, biases, lambda: _free_system(n, True), None, True, BOX, frames[0])
    _compare(legs, frames, ["q6", "q4"], legs[("torch", "double")][0], BOX, tag="split cluster")


# ---------------------------------------------------------------- 3. edge cases on identical float32 inputs

def test_edge_cases():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec
    n = 16
    rng = np.random.default_rng(41)
    some = np.vstack([rng.normal(0, 0.22, (12, 3)), rng.normal(0, 0.1, (4, 3)) + [3.0, 0.0, 0.0]])   # 4 far away
    some[15] += [0.0, 3.0, 0.0]                                                                   # one alone
    alone = np.arange(n)[:, None] * np.array([[1.0, 0.0, 0.0]])                                  # 1 nm apart
    rows = []
    for name, x in (("some_isolated", some), ("all_isolated", alone)):
        cvs = [CVSpec("q6", "q6", (tuple(range(n)),), False, dict(SW)),
               CVSpec("q4", "q4", (tuple(range(8)), tuple(range(4, n))), False, dict(SW))]
        biases = [BiasSpec("h", "harmonic", ("q6", "q4"), {"kappa": [50.0, 30.0], "at": [-0.2, -0.1]})]
        x32 = np.asarray(x, dtype=np.float32).astype(np.float64)
        res = {}
        for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
            system = _free_system(n, False)
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, None, force_group=1, readout_device="cpu", **kw)
            ctx = _context(system, "double", False)
            res[leg] = _eval(ctx, x32)
            if leg == "torch":
                vals = pa.cv_values(ctx)
            del ctx
        de = abs(res["molink"][0] - res["torch"][0])
        fmax = np.abs(res["torch"][1]).max()
        df = np.abs(res["molink"][1] - res["torch"][1]).max()
        be = 1e3 * EPS64 * max(1.0, abs(res["torch"][0]))
        bf = 2 * EPS32 * fmax + 1e3 * EPS64 * max(1.0, fmax)
        rows.append((name, vals, de, be, df, bf, fmax, np.abs(res["molink"][1]).max()))
    print()
    for name, vals, de, be, df, bf, fmax, fmol in rows:
        print(f"  {name:14s} q6 {vals[0]:.6f} q4 {vals[1]:.6f}  dE {de:.1e} (bound {be:.1e})  dF {df:.1e} (bound {bf:.1e})"
              f"  max|F| torch {fmax:.3e} molink {fmol:.3e}")
    for name, vals, de, be, df, bf, fmax, fmol in rows:
        assert de <= be and df <= bf, name
    iso = rows[1]
    assert iso[1][0] == 0.0 and iso[1][1] == 0.0 and iso[7] == 0.0       # all isolated: value and forces exactly 0


# ---------------------------------------------------------------- 4. create errors

GOOD = {"cv_kind": [13], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [0], "term_cv": [0], "term_kind": [0],
        "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
        "term_at": [1], "st_cv": [0], "st_l": [6], "st_r0": [0.3], "st_nn": [6], "st_start": [0.35], "st_end": [0.42],
        "st_na": [3], "st_nb": [3], "st_centres": [0, 1, 2], "st_neigh": [0, 1, 2]}


@pytest.mark.parametrize("change,reason", [
    ({"st_l": [5]}, "st_l must be 4 or 6"),
    ({"st_nn": [5]}, "st_nn must be an even integer"),
    ({"st_r0": [0.0]}, "st_r0 must be finite and > 0"),
    ({"st_start": [0.5]}, "need finite 0 <= st_start < st_end"),
    ({"st_na": [4]}, "st_centres / st_neigh must hold"),
    ({"st_neigh": [0, 1, 99]}, "atom indices must be integers in"),
    ({"st_centres": [0, 0, 1]}, "duplicate atoms in a group"),
    ({"st_na": [1], "st_nb": [1], "st_centres": [2], "st_neigh": [2]}, "no non-self pairs"),
    ({"st_cv": [1]}, "st_cv must index a CV of kind 13"),
    ({"st_l": []}, "one entry per Steinhardt CV"),
    ({"st_cv": [], "st_l": [], "st_r0": [], "st_nn": [], "st_start": [], "st_end": [], "st_na": [], "st_nb": [],
      "st_centres": [], "st_neigh": []}, "has no st_\\* entry"),
    ({"cv_kind": [14]}, "cv_kind must be 0..13"),
])
def test_create_errors(change, reason):
    _module_context(GOOD)       # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(GOOD, **change))


# ---------------------------------------------------------------- 5. runner resume

def test_runner_resume_bitwise():
    """SegmentRunner, harmonic q6 umbrella with a schedule on free particles in a periodic box, MOLINK leg: one run of
    600 steps vs 300 + resume from the checkpoint in a new Context to 600: bitwise equal."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    n = 24
    rng = np.random.default_rng(43)
    start = rng.normal(0, 0.25, (n, 3)) + 1.0
    cvs = [dict({"name": "q", "kind": "q6", "atoms": [list(range(n))]}, **SW)]
    b = {"name": "us", "kind": "harmonic", "cvs": ["q"], "kappa": [300.0], "at": [0.3],
         "update_schedule": [{"step": 0, "at": [0.3]}, {"step": 600, "at": [0.5]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _free_system(n, True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261113)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="st1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_a6_steinhardt")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; q6 {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
