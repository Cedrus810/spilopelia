"""MOLINK leg A2 (docs/design_molink_leg.md §3.2, = M1b; user 2026-11-10 "A2  工作量大 开始"): group points (COM /
CENTER) of distance / angle / torsion / position and COMBINE in ost_geom_bias 0.6.0 vs the TorchForce leg
(backends/torch/cvset.py) and the numpy reference (cv/reference.py), contract §1.

  1. parity (DHFR, periodic): COM distance, a COM of 600+ protein atoms (> kMaxUnique, many threads per group) vs a
     geometric centre, an angle mixing groups and an atom (center geometric), a torsion of four COMs, position x / z of
     a COM, and a COMBINE over (COM distance, torsion with an offset across the wrap, angle cubed, a coordination CV that
     no bias uses directly); bound 3x TorchForce's own mixed-vs-double difference + 1e3 eps; readout vs numpy;
     determinism;
  2. split groups: free particles of different masses in a triclinic box, four clusters wrapped onto other cell faces
     (groups made whole by chaining since module 0.8.6, contract §1);
  3. path B: a 2D metad table over (COM distance, COMBINE) on PathBMolink vs PathBMetaD;
  4. create errors by reason;
  5. runner: SegmentRunner with a COMBINE umbrella over COM distances and a schedule, uninterrupted vs resume: bitwise.
Needs OM_ES_MOLINK_BUILD and the 0.6.0 module.
"""
import os
import shutil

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
    """Both legs, mixed and double; every Context gets `warm` once first (the first setPositions on a fresh mixed CUDA
    Context keeps ~float32 positions for wrapped molecules: experiments/2026-11-10_molink_hydration/diag_roundtrip.log)."""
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
    res = lambda lo, hi, heavy=False: tuple(a.index for a in atoms if lo <= a.residue.index < hi
                                            and (not heavy or a.element.symbol != "H"))
    big = res(0, 40)
    assert len(big) > 256
    ca25 = next(a.index for a in atoms if a.residue.index == 25 and a.name == "CA")
    bb = lambda r: tuple(a.index for a in atoms if a.residue.index == r and a.name in ("N", "CA", "C"))
    cvs = [CVSpec("dcom", "distance", (res(10, 11), res(60, 61)), True, {}),
           CVSpec("dbig", "distance", (big, res(100, 110, True)), True, {}),
           CVSpec("ang", "angle", (res(20, 21), ca25, res(30, 31)), True, {"center": "geometric"}),
           CVSpec("tor", "torsion", (bb(40), bb(41), bb(42), bb(43)), True, {}),
           CVSpec("px", "position", (res(50, 51),), True, {"component": "x"}),
           CVSpec("pz", "position", (res(50, 51),), True, {"component": "z"}),
           CVSpec("coord", "coordination", (res(70, 71, True), res(72, 73, True)), True, {"r0": 0.5, "nn": 6}),
           CVSpec("comb", "combine", (), True, {"args": ["dcom", "tor", "ang", "coord"],
                                                "coefficients": [1.5, 0.7, 0.3, 2.0], "offsets": [0.5, 3.0, 1.0, 0.0],
                                                "powers": [2.0, 1.0, 3.0, 1.0]})]
    biases = [BiasSpec("h", "harmonic", ("dcom", "dbig", "ang", "tor", "px", "pz", "comb"),
                       {"kappa": [300.0, 200.0, 50.0, 40.0, 100.0, 100.0, 20.0],
                        "at": [1.0, 1.5, 1.2, -2.0, 2.0, 3.0, 1.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    cfg = legs[("molink", "mixed")][0].module_config
    print(f"\n  DHFR groups: {len(cfg['grp_n'])} group points ({max(cfg['grp_n'])} atoms in the largest), "
          f"{len(cfg['comb_cv'])} COMBINE rows, module CVs {len(cfg['cv_kind'])} (coord added for the COMBINE)")
    assert len(cfg["cv_kind"]) == 8
    rng = np.random.default_rng(13)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(12)]
    names = ["dcom", "dbig", "ang", "tor", "px", "pz", "coord", "comb"]
    s_np = _compare(legs, frames, names, legs[("torch", "double")][0], box, tag="DHFR group points + combine")
    d = s_np[:, 3] - 3.0                                       # tor - offset crosses the wrap?
    print(f"  tor - 3.0 in {d.min():.2f}..{d.max():.2f} (wrapped into [-pi, pi) by the COMBINE)")
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


# ---------------------------------------------------------------- 2. split groups across the cell faces

def _clusters(rng, n_per, centres, spread=0.25):
    return np.vstack([c + rng.normal(0, spread, (n_per, 3)) for c in centres])


def test_split_groups():
    from om_sampling.spec import BiasSpec, CVSpec
    n_per, n_cl = 6, 4
    n = n_per * n_cl
    rng = np.random.default_rng(47)
    masses = rng.choice([1.008, 12.01, 14.01, 16.0, 32.06], n)

    def make():
        s = _free_system(n, True)
        for i in range(n):
            s.setParticleMass(i, masses[i])
        return s

    g = [tuple(range(k * n_per, (k + 1) * n_per)) for k in range(n_cl)]
    cvs = [CVSpec("d", "distance", (g[0], g[1]), True, {}),
           CVSpec("dg", "distance", (g[2], g[3]), True, {"center": "geometric"}),
           CVSpec("a", "angle", (g[0], g[1], g[2]), True, {}),
           CVSpec("t", "torsion", (g[0], g[1], g[2], g[3]), True, {}),
           CVSpec("py", "position", (g[3],), True, {"component": "y"}),
           CVSpec("c", "combine", (), True, {"args": ["d", "t"], "coefficients": [1.0, 0.5], "offsets": [0.0, 2.5],
                                             "powers": [2.0, 1.0]})]
    biases = [BiasSpec("h", "harmonic", ("d", "dg", "a", "t", "py", "c"),
                       {"kappa": [200.0, 150.0, 30.0, 20.0, 80.0, 10.0], "at": [1.0, 1.1, 1.5, 0.5, 0.2, 1.0]})]
    centres = np.array([[0.0, 0.0, 0.0], [0.9, 0.2, -0.1], [0.8, 1.0, 0.3], [-0.1, 0.9, 0.9]])
    legs = _legs(cvs, biases, make, None, True, BOX, _clusters(rng, n_per, centres))
    inv = np.linalg.inv(BOX)
    frames, split = [], 0
    for _ in range(8):
        x = _clusters(rng, n_per, centres) + rng.uniform(-0.3, 0.3, 3) - 0.4    # straddles the corner at the origin
        xw = x - np.floor(x @ inv) @ BOX
        split += int(any(np.abs(xw[k] - x[k]).max() > 1.0 and np.abs(xw[k] - x[k]).max(1).min() < 1e-9
                         for k in [list(gr) for gr in g]))                     # a group with atoms on both sides
        frames.append(xw)
    print(f"\n  split groups: {split}/8 frames have a group wrapped across a cell face")
    assert split >= 6
    _compare(legs, frames, ["d", "dg", "a", "t", "py", "c"], legs[("torch", "double")][0], BOX,
             tag="split groups + combine")


# ---------------------------------------------------------------- 3. path B table over a COM distance and a COMBINE

def test_pathb_table_parity():
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict
    from test_molink_tables import _table
    n = 12
    rng = np.random.default_rng(53)
    cvs = [{"name": "d", "kind": "distance", "atoms": [[0, 1, 2], [3, 4, 5, 6]]},
           {"name": "d2", "kind": "distance", "atoms": [[7, 8], [9, 10, 11]], "center": "geometric"},
           {"name": "c", "kind": "combine", "args": ["d", "d2"], "coefficients": [1.0, -0.5], "powers": [1.0, 2.0]}]
    b = {"name": "mtd", "kind": "metad", "cvs": ["d", "c"], "sigma": [0.1, 0.1], "height": 1.0, "pace": 50,
         "biasfactor": 6.0, "temperature": 300.0, "grid_min": [0.0, -1.5], "grid_max": [2.5, 2.5], "grid_bin": [20, 24]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})
    start = rng.normal(0, 0.5, (n, 3))
    out = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = _free_system(n, True)
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            pb = (PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1) if leg == "torch"
                  else PathBMolink(pa, cfg.biases[0], system, force_group=1))
            ctx = _context(system, prec, True)
            ctx.setPositions(start * u.nanometer)
            ctx.getState(getPositions=True)
            pb.set_values(ctx, _table(pb, 7))
            out[(leg, prec)] = (pb, ctx)
    frames = [start + rng.normal(0, 0.15, (n, 3)) for _ in range(10)]
    E = {k: np.array([_eval(c, x)[0] for x in frames]) for k, (_, c) in out.items()}
    F = {k: np.array([_eval(c, x)[1] for x in frames]) for k, (_, c) in out.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    eps = np.finfo(np.float64).eps
    print(f"\n  path B (d, combine) table: |E| <= {np.abs(ref_e).max():.2f}; PathBMetaD mixed vs double E {noise_e:.1e}, "
          f"F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de, df = np.abs(E[("molink", prec)] - ref_e).max(), np.abs(F[("molink", prec)] - ref_f).max()
        be = 3 * noise_e + 1e3 * eps * np.abs(ref_e).max()
        bf = 3 * noise_f + 1e3 * eps * np.abs(ref_f).max()
        print(f"  PathBMolink {prec} vs PathBMetaD double: E {de:.1e} (bound {be:.1e}), F {df:.1e} (bound {bf:.1e})")
        assert de <= be and df <= bf


# ---------------------------------------------------------------- 4. create errors

GOOD = {"cv_kind": [0, 11], "cv_atoms": [-1, 3, -1, -1, -1, -1, -1, -1], "cv_grp": [0, -1, -1, -1, -1, -1, -1, -1],
        "cv_pbc": [0, 0], "grp_n": [2], "grp_whole": [0], "grp_atoms": [0, 1], "grp_w": [1.0, 2.0],
        "comb_cv": [1], "comb_arg": [0], "comb_coef": [2.0], "comb_off": [0.1], "comb_pow": [2.0], "comb_period": [0.0],
        "term_cv": [1], "term_kind": [0], "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0],
        "term_period": [0.0], "term_kappa": [0], "term_at": [1]}


@pytest.mark.parametrize("change,reason", [
    ({"cv_grp": [5, -1, -1, -1, -1, -1, -1, -1]}, "cv_grp must index a group"),
    ({"cv_atoms": [0, 3, -1, -1, -1, -1, -1, -1]}, "either an atom or a group"),
    ({"grp_whole": [1]}, "has grp_whole 1 but the CV has cv_pbc 0"),
    ({"grp_w": [0.0, 0.0]}, "positive sum"),
    ({"grp_atoms": [0, 99]}, "atom indices must be integers in"),
    ({"grp_n": [3]}, "sum of grp_n = 3"),
    ({"cv_grp": [0, -1, -1]}, "cv_grp must hold 4 entries per CV"),
    # the combine row reading CV 1 = itself: 0.8.7 refused any nesting by name, 0.8.8+ allows nesting and refuses the self
    # reference (2026-11-22, build/molink swapped to 0.8.9)
    ({"comb_arg": [1]}, "no nesting|cannot use itself as an argument"),
    ({"comb_cv": [], "comb_arg": [], "comb_coef": [], "comb_off": [], "comb_pow": [], "comb_period": []},
     "has no comb_\\* row"),
    ({"cv_kind": [6, 11]}, "group points only for"),
    ({"cv_kind": [0, 14]}, "cv_kind must be 0..13"),
])
def test_create_errors(change, reason):
    _module_context(GOOD)       # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(GOOD, **change))


# ---------------------------------------------------------------- 5. runner resume

def test_runner_resume_bitwise():
    """SegmentRunner, harmonic umbrella on a COMBINE of two COM distances with a schedule, free particles in a periodic
    box, MOLINK leg: one run of 600 steps vs 300 + resume from the checkpoint in a new Context to 600: bitwise."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    n = 16
    rng = np.random.default_rng(59)
    start = rng.uniform(-0.6, 0.6, (n, 3))
    cvs = [{"name": "d1", "kind": "distance", "atoms": [list(range(0, 4)), list(range(4, 8))]},
           {"name": "d2", "kind": "distance", "atoms": [list(range(8, 12)), list(range(12, 16))], "center": "geometric"},
           {"name": "c", "kind": "combine", "args": ["d1", "d2"], "coefficients": [1.0, 1.0]}]
    b = {"name": "us", "kind": "harmonic", "cvs": ["c"], "kappa": [300.0], "at": [1.0],
         "update_schedule": [{"step": 0, "at": [1.0]}, {"step": 600, "at": [1.6]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _free_system(n, True)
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

    base = os.path.join(OUT, "molink_a2_groups")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
