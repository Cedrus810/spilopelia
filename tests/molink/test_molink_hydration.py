"""MOLINK leg A1 (docs/design_molink_leg.md §3.2, Atlas §3.1; user 2026-11-10 "我们往大做一做" / "同意"): hydration
(contract §1.4) in ost_geom_bias 0.5.0 (cv_kind 10; exact product, warp prefix / suffix products) vs the TorchForce leg
(backends/torch/hydration.py, exp(sum log max(q, 1e-30))) and the numpy reference (cv/reference.py, np.prod).

  1. parity (DHFR, periodic): every water oxygen as solvent; a 25-atom solute (one 32-lane tile) and a 70-atom solute
     (three tiles, the last one partial) with different windows, plus a coordination CV sharing a solute atom; bound as
     the other MOLINK tests (3x TorchForce's own mixed-vs-double difference + 1e3 eps); readout vs numpy; determinism;
  2. edge cases (non-periodic, and periodic with the cluster wrapped onto other cell faces): 33 solute atoms (second
     tile = one lane), solvent atoms saturated by two solute atoms, saturated by one with the others in the window, in
     the window of the 33rd solute atom only; parity as in 1, and the saturated solvent atoms' forces exactly 0 on the
     MOLINK leg (exact product: no 0/0, no floor);
  3. create errors by reason;
  4. runner: SegmentRunner with a hydration umbrella and a schedule, uninterrupted vs checkpoint + resume: bitwise.
Needs OM_ES_MOLINK_BUILD and the 0.5.0 module.
"""
import os

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import OUT
from test_molink_rmsd import BOX, _compare, _context, _dhfr, _eval, _free_system, _module_context

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _legs(cvs, biases, make_system, topology, periodic, box, warm):
    """Both legs, mixed and double. Every Context gets the positions `warm` once first: the first setPositions on a
    fresh mixed CUDA Context keeps only ~float32 positions (read back 5.3e-7 nm off, later ones 1.4e-14;
    experiments/2026-11-10_molink_hydration/diag_roundtrip.log), and the readout-vs-numpy check below compares the
    readout of the Context's positions with numpy on the positions set; hydration near its window is sensitive enough
    (|dN/dr| ~ 37 / nm per pair) to show it."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    legs = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = make_system()
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, topology, force_group=1, readout_device="cpu", **kw)
            ctx = _context(system, prec, periodic, box=box)
            ctx.setPositions(warm * u.nanometer)
            ctx.getState(getPositions=True)
            legs[(leg, prec)] = (pa, ctx)
    return legs


# ---------------------------------------------------------------- 1. DHFR parity + determinism

def test_parity_and_determinism():
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    water_o = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
    heavy = lambda lo, hi: [a.index for a in atoms if lo <= a.residue.index < hi and a.element.symbol != "H"]
    s25 = heavy(20, 30)[:25]
    s70 = heavy(40, 60)[:70]
    assert len(water_o) > 1000 and len(water_o) % 32 and len(s25) == 25 and len(s70) == 70
    cvs = [CVSpec("n25", "hydration", (tuple(water_o), tuple(s25)), True, {"r_on": 0.325, "r_off": 0.375}),
           CVSpec("n70", "hydration", (tuple(water_o), tuple(s70)), True, {"r_on": 0.30, "r_off": 0.45}),
           CVSpec("coord", "coordination", (tuple(s25[:4]), tuple(s70[:4])), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("n25", "n70", "coord"), {"kappa": [2.0, 1.0, 5.0], "at": [5.0, 20.0, 1.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    rng = np.random.default_rng(11)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(12)]
    print(f"\n  DHFR: W = {len(water_o)} water oxygens, L = 25 / 70")
    s_np = _compare(legs, frames, ["n25", "n70", "coord"], legs[("torch", "double")][0], box, tag="DHFR hydration")
    assert np.all(s_np[:, :2] > 1.0)
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


# ---------------------------------------------------------------- 2. edge cases

R_ON, R_OFF = 0.30, 0.40


def _edge_frame(rng, solute):
    """Solvent positions: 0 saturated by solute 0 and 1 (both < r_on), 1 saturated by one solute atom only (the most
    isolated of 2..31) with others in the window (searched; the caller counts the frames where it worked), 2 in the
    window of solute 32 (outward), 3.. random in a shell around the cluster."""
    def dist(x):
        return np.linalg.norm(solute - x, axis=1)
    sv = []
    sv.append(0.5 * (solute[0] + solute[1]) + rng.normal(0, 0.005, 3))
    c = solute.mean(0)
    nn = [np.delete(dist(solute[a]), a).min() for a in range(2, 32)]
    a = 2 + int(np.argmax(nn))
    for _ in range(20000):                      # within r_on of solute a only; some others in (r_on, r_off)
        v = rng.normal(0, 1, 3)
        x = solute[a] + rng.uniform(0.08, R_ON - 0.03) * v / np.linalg.norm(v)
        d = dist(x)
        if np.all(np.delete(d, a) > R_ON + 0.02) and np.any((d > R_ON + 0.02) & (d < R_OFF - 0.02)):
            break
    sv.append(x)
    out = solute[32] - c
    sv.append(solute[32] + 0.35 * out / np.linalg.norm(out))
    while len(sv) < 45:
        x = c + rng.normal(0, 1, 3) * 0.45
        if dist(x).min() > 0.18:
            sv.append(x)
    return np.array(sv)


@pytest.mark.parametrize("periodic", [False, True])
def test_edge_cases(periodic):
    from om_sampling.spec import BiasSpec, CVSpec
    nl, nw = 33, 45
    rng = np.random.default_rng(37 + periodic)
    cvs = [CVSpec("n", "hydration", (tuple(range(nl, nl + nw)), tuple(range(nl))), True, {"r_on": R_ON, "r_off": R_OFF})]
    biases = [BiasSpec("h", "harmonic", ("n",), {"kappa": [3.0], "at": [2.0]})]
    legs = _legs(cvs, biases, lambda: _free_system(nl + nw, periodic), None, periodic, BOX,
                 rng.normal(0, 0.5, (nl + nw, 3)))
    inv = np.linalg.inv(BOX)
    frames, sat, split = [], 0, 0
    for _ in range(8):
        solute = rng.normal(0, 0.25, (nl, 3))
        solute[1] = solute[0] + [0.12, 0.0, 0.0]
        x = np.vstack([solute, _edge_frame(rng, solute)])
        d1 = np.linalg.norm(x[:nl] - x[nl + 1], axis=1)
        sat += int((d1 < R_ON).sum() == 1)
        if periodic:
            x = x + rng.uniform(-0.3, 0.3, 3)                 # around the cell corner at the origin
            xw = x - np.floor(x @ inv) @ BOX
            split += int(np.abs(xw - x).max() > 1.0)
            x = xw
        frames.append(x)
    print(f"\n  edge cases ({'periodic' if periodic else 'non-periodic'}): solvent 1 saturated by exactly one solute atom "
          f"in {sat}/8 frames" + (f"; {split}/8 frames wrapped onto other cell faces" if periodic else ""))
    assert sat >= 6 and (not periodic or split >= 6)
    s_np = _compare(legs, frames, ["n"], legs[("torch", "double")][0], BOX, use_pbc=periodic,
                    tag=f"edge cases {'periodic' if periodic else 'non-periodic'}")
    assert np.all(s_np[:, 0] >= 2.0)                          # solvent 0 and 1 count fully
    zero = []
    for x in frames:
        for prec in ("mixed", "double"):
            _, f = _eval(legs[("molink", prec)][1], x)
            zero.append(np.all(f[nl] == 0.0) and np.all(f[nl + 1] == 0.0))
    _, ft = _eval(legs[("torch", "double")][1], frames[0])
    print(f"  saturated solvent 0 / 1: MOLINK force exactly 0 in {sum(zero)}/{len(zero)} evaluations; TorchForce double "
          f"|F| {np.abs(ft[nl:nl + 2]).max():.1e} (floor 1e-30 in its log)")
    assert all(zero)


# ---------------------------------------------------------------- 3. create errors

GOOD = {"cv_kind": [10], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [0], "term_cv": [0], "term_kind": [0],
        "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
        "term_at": [1], "hyd_cv": [0], "hyd_r_on": [0.3], "hyd_r_off": [0.4], "hyd_nw": [2], "hyd_nl": [1],
        "hyd_solvent": [0, 1], "hyd_solute": [2]}


@pytest.mark.parametrize("change,reason", [
    ({"hyd_nl": [257]}, "at most 256 solute atoms per hydration CV"),
    ({"hyd_solute": [1]}, "atom 1 is both solvent and solute"),
    ({"hyd_r_on": [0.4]}, "need finite 0 <= hyd_r_on < hyd_r_off"),
    ({"hyd_solvent": [0, 9]}, "atom indices must be integers in"),
    ({"hyd_nw": [3]}, "must hold sum\\(hyd_nw\\) = 3"),
    ({"hyd_r_off": []}, "one entry per hydration CV"),
    ({"hyd_cv": [], "hyd_r_on": [], "hyd_r_off": [], "hyd_nw": [], "hyd_nl": [], "hyd_solvent": [], "hyd_solute": []},
     "has no hyd_\\* entry"),
    ({"hyd_cv": [1]}, "hyd_cv must index a CV of kind 10"),
])
def test_create_errors(change, reason):
    _module_context(GOOD)       # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(GOOD, **change))


# ---------------------------------------------------------------- 4. runner resume

def test_runner_resume_bitwise():
    """SegmentRunner, harmonic hydration umbrella with a schedule on free particles in a periodic box, MOLINK leg: one
    run of 600 steps vs 300 + resume from the checkpoint in a new Context to 600: bitwise equal."""
    import shutil
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    nl, nw = 4, 20
    rng = np.random.default_rng(43)
    start = np.vstack([rng.normal(0, 0.1, (nl, 3)), rng.normal(0, 0.4, (nw, 3))])
    cvs = [{"name": "n", "kind": "hydration", "atoms": [list(range(nl, nl + nw)), list(range(nl))],
            "r_on": 0.3, "r_off": 0.4}]
    b = {"name": "us", "kind": "harmonic", "cvs": ["n"], "kappa": [20.0], "at": [3.0],
         "update_schedule": [{"step": 0, "at": [3.0]}, {"step": 600, "at": [5.0]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _free_system(nl + nw, True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261110)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="r1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_a1_hydration")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; n {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
    assert rows[:, 3].max() > 0.5                              # the CV is not trivially zero
