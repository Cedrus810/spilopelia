"""MOLINK leg A6 step 2 (docs/design_steinhardt.md §6; user 2026-11-14 S2 = (c), "开工"): local_q4 / local_q6 in
ost_geom_bias 0.8.4 (cv_kind 13, st_local = 1) vs the TorchForce leg (backends/torch/steinhardt.py) and the numpy
reference (cv/reference.py local_q_value). Q_loc = sum_{i!=j} s'_ij Re<q~(i), q~(j)> / sum_{i!=j} s'_ij |q~(i)| |q~(j)|.

  1. parity (DHFR, periodic): local_q6 over 400 water oxygens (one group), local_q4 with the 200 water oxygens nearest
     to 300 protein heavy atoms as centres and those atoms as q~ neighbours (some centres with |q~| = 0 but LOCAL
     neighbours: the subgradient branch), a plain q6 and a coordination CV in the same module; bound 3x TorchForce's own mixed-vs-double
     difference + 1e3 eps (as M1-A6); readout vs numpy; determinism;
  2. split cluster: free particles in a triclinic box, the cluster wrapped onto other cell faces;
  3. edge cases (non-periodic, CUDA double, both legs on the same float32 positions): LOCAL neighbours with tiny / zero
     |q~|; every centre isolated (value and forces exactly 0); energy to 1e3 eps64, forces to 2 eps32 max |F|;
  4. create errors of the st_local* keys by reason; a q4 / q6 config without them still creates (absent = no LOCAL);
  5. neighbor-list mode (q~ pairs from molink's list, LOCAL pairs all pairs) == all pairs bitwise (np- build only);
  6. runner: SegmentRunner with a local_q6 umbrella and a schedule (free particles, periodic): resume bitwise.
Needs OM_ES_MOLINK_BUILD and the 0.8.4 module.
"""
import os
import shutil

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import EPS64, OUT
from test_molink_groups import _legs
from test_molink_rmsd import BOX, _compare, _context, _dhfr, _eval, _free_system, _module_context
from test_molink_steinhardt import GOOD

EPS32 = float(np.finfo(np.float32).eps)
pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
SW = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}
LSW = {"local_r0": 0.35, "local_nn": 8, "local_cutoff_start": 0.42, "local_cutoff": 0.55}


def _dhfr_cvs(atoms, pos0, box):
    from om_sampling.cv.reference import mic
    from om_sampling.spec import BiasSpec, CVSpec
    water_o = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
    heavy = [a.index for a in atoms if a.residue.index < 40 and a.element.symbol != "H"][:300]
    ca = [a.index for a in atoms if a.name == "CA"][:12]
    # local_q4 centres: the 200 water oxygens nearest to those heavy atoms (some with q~ neighbours, some without)
    dmin = np.array([np.sqrt((mic(pos0[heavy] - pos0[w], box) ** 2).sum(1)).min() for w in water_o[400:]])
    near = [water_o[400 + i] for i in np.argsort(dmin)[:200]]
    cvs = [CVSpec("lq6", "local_q6", (tuple(water_o[:400]),), True, {**SW, **LSW}),
           CVSpec("lq4", "local_q4", (tuple(near), tuple(heavy)), True, {**SW, **LSW, "cutoff": 0.45}),
           CVSpec("q6", "q6", (tuple(water_o[600:900]),), True, dict(SW)),
           CVSpec("coord", "coordination", (tuple(ca[:6]), tuple(ca[6:])), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("lq6", "lq4", "q6", "coord"),
                       {"kappa": [500.0, 300.0, 400.0, 5.0], "at": [0.3, 0.2, 0.3, 2.0]})]
    return cvs, biases


# ---------------------------------------------------------------- 1. DHFR parity + determinism

def test_parity_and_determinism():
    prm, pos0, box = _dhfr()
    cvs, biases = _dhfr_cvs(list(prm.topology.atoms()), pos0, box)
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    cfg = legs[("molink", "mixed")][0].module_config
    assert cfg["st_local"] == [1, 1, 0]
    rng = np.random.default_rng(23)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(10)]
    s_np = _compare(legs, frames, ["lq6", "lq4", "q6", "coord"], legs[("torch", "double")][0], box,
                    tag="DHFR (local_q6 over 400 water O; local_q4 water O x protein heavy atoms; q6)")
    from om_sampling.cv.reference import steinhardt_atoms
    pa = legs[("torch", "double")][0]
    norms, _ = steinhardt_atoms(pa.cvs[pa.cv_names.index("lq4")], frames[0], box, True)
    print(f"  lq4: {(norms == 0).sum()} of {len(norms)} centres with |q~| = 0 in frame 0")
    assert (norms == 0).any() and (norms > 0).any() and np.all(s_np[:, :3] != 0)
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
    rng = np.random.default_rng(47)
    cluster = rng.normal(0, 0.25, (n, 3))
    cvs = [CVSpec("lq6", "local_q6", (tuple(range(n)),), True, {**SW, **LSW}),
           CVSpec("lq4", "local_q4", (tuple(range(15)), tuple(range(5, n))), True, {**SW, **LSW})]
    biases = [BiasSpec("h", "harmonic", ("lq6", "lq4"), {"kappa": [400.0, 300.0], "at": [0.3, 0.2]})]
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
    _compare(legs, frames, ["lq6", "lq4"], legs[("torch", "double")][0], BOX, tag="split cluster (local)")


# ---------------------------------------------------------------- 3. edge cases on identical float32 inputs

def test_edge_cases():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec
    n = 16
    rng = np.random.default_rng(53)
    # groups 0.4 nm apart along x, alternately a close pair (0.12 nm: q~ neighbours of each other) and a single atom
    # (|q~| = 0: nothing within the q~ cutoff 0.32) that still has LOCAL neighbours (LOCAL cutoff 0.55)
    pts = []
    for g, kd in enumerate([2, 1, 2, 1, 2, 1, 2, 1, 2, 2]):
        c = np.array([0.4 * g, 0.0, 0.0]) + rng.normal(0, 0.01, 3)
        if kd == 1:
            pts.append(c)
        else:
            v = rng.normal(size=3)
            pts += [c + 0.06 * v / np.linalg.norm(v), c - 0.06 * v / np.linalg.norm(v)]
    sparse = np.array(pts)
    alone = np.arange(n)[:, None] * np.array([[1.0, 0.0, 0.0]])                                  # 1 nm apart
    sw = dict(SW, cutoff_start=0.28, cutoff=0.32)
    rows = []
    for name, x in (("small_q", sparse), ("all_isolated", alone)):
        cvs = [CVSpec("lq6", "local_q6", (tuple(range(n)),), False, {**sw, **LSW}),
               CVSpec("lq4", "local_q4", (tuple(range(8)), tuple(range(4, n))), False, {**sw, **LSW})]
        biases = [BiasSpec("h", "harmonic", ("lq6", "lq4"), {"kappa": [50.0, 30.0], "at": [-0.2, -0.1]})]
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
                from om_sampling.cv.reference import steinhardt_atoms
                zero = int((steinhardt_atoms(pa.cvs[0], x32, None, False)[0] == 0).sum())
            del ctx
        de = abs(res["molink"][0] - res["torch"][0])
        fmax = np.abs(res["torch"][1]).max()
        df = np.abs(res["molink"][1] - res["torch"][1]).max()
        be = 1e3 * EPS64 * max(1.0, abs(res["torch"][0]))
        bf = 2 * EPS32 * fmax + 1e3 * EPS64 * max(1.0, fmax)
        rows.append((name, vals, de, be, df, bf, fmax, np.abs(res["molink"][1]).max(), zero))
    print()
    for name, vals, de, be, df, bf, fmax, fmol, zero in rows:
        print(f"  {name:13s} lq6 {vals[0]:.6f} lq4 {vals[1]:.6f} (lq6 centres with |q~| = 0: {zero})  dE {de:.1e} "
              f"(bound {be:.1e})  dF {df:.1e} (bound {bf:.1e})  max|F| torch {fmax:.3e} molink {fmol:.3e}")
    for name, vals, de, be, df, bf, fmax, fmol, zero in rows:
        assert de <= be and df <= bf, name
    assert rows[0][8] > 0 and rows[0][1][0] != 0.0                       # LOCAL neighbours with |q~| = 0 exist
    iso = rows[1]
    assert iso[1][0] == 0.0 and iso[1][1] == 0.0 and iso[7] == 0.0       # all isolated: value and forces exactly 0


# ---------------------------------------------------------------- 4. create errors

LGOOD = dict(GOOD, st_local=[1], st_lr0=[0.35], st_lnn=[8], st_lstart=[0.42], st_lend=[0.55])


@pytest.mark.parametrize("change,reason", [
    ({"st_local": [2]}, "st_local must be 0"),
    ({"st_lnn": [5]}, "st_lnn must be an even integer"),
    ({"st_lr0": [0.0]}, "st_lr0 must be finite and > 0"),
    ({"st_lstart": [0.6]}, "need finite 0 <= st_lstart < st_lend"),
    ({"st_lr0": []}, "one entry per Steinhardt CV"),
    ({"st_na": [1], "st_centres": [0]}, "at least two centres"),
])
def test_create_errors(change, reason):
    _module_context(GOOD)       # no st_local* keys: plain q6, creates
    _module_context(LGOOD)      # the unchanged LOCAL config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(LGOOD, **change))


# ---------------------------------------------------------------- 5. neighbor-list mode == all pairs

def test_list_equals_all_pairs():
    from test_molink_hydration_nlist import _has_lists
    if not _has_lists():
        pytest.skip("molink build without addNeighborList")
    from test_molink_steinhardt_nlist import _legs as _nl_legs
    prm, pos0, box = _dhfr()
    cvs, biases = _dhfr_cvs(list(prm.topology.atoms()), pos0, box)
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs = _nl_legs(cvs, biases, make, prm.topology, box, pos0)
    assert legs[("list", "mixed")][0].module_config["st_list"] == [1, 1, 1]
    rng = np.random.default_rng(67)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(4)] + \
             [pos0 + rng.normal(0, 0.1, pos0.shape) for _ in range(2)]
    n_eq = 0
    for prec in ("mixed", "double"):
        for x in frames:
            a, b = _eval(legs[("all", prec)][1], x), _eval(legs[("list", prec)][1], x)
            n_eq += int(a[0] == b[0] and np.array_equal(a[1], b[1]))
    print(f"\n  local + q6, list vs all pairs: bitwise equal {n_eq}/{2 * len(frames)}")
    assert n_eq == 2 * len(frames)


# ---------------------------------------------------------------- 6. runner resume

def test_runner_resume_bitwise():
    """SegmentRunner, harmonic local_q6 umbrella with a schedule on free particles in a periodic box, MOLINK leg: one run
    of 600 steps vs 300 + resume from the checkpoint in a new Context to 600: bitwise equal."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    n = 24
    rng = np.random.default_rng(59)
    start = rng.normal(0, 0.25, (n, 3)) + 1.0
    cvs = [dict({"name": "q", "kind": "local_q6", "atoms": [list(range(n))]}, **SW, **LSW)]
    b = {"name": "us", "kind": "harmonic", "cvs": ["q"], "kappa": [300.0], "at": [0.3],
         "update_schedule": [{"step": 0, "at": [0.3]}, {"step": 600, "at": [0.5]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _free_system(n, True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261114)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="lq1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_a6_local_q")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; local_q6 {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
