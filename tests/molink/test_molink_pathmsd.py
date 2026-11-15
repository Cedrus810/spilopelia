"""MOLINK leg A3 (docs/design_molink_leg.md §3.2 = R2 of §3.1; user 2026-11-11 "好了看 handoff 然后继续干"): PLUMED
PATHMSD (contract §1.2, docs/rmsd_path.md) in ost_geom_bias 0.8.0 (cv_kind 12; the frames are OPTIMAL squared MSD
entries of msdKernel, s / z by pathKernel, dE/dd by pathGradKernel) vs the TorchForce leg (backends/torch/cvset.py path
rows) and the numpy reference (cv/reference.py path_sz: SVD Kabsch, independent of the quaternion route).

  1. parity (DHFR, periodic): path s and z over 120 CA (5 frames, shared block), a second path over 300+ heavy atoms
     (> 256: several scan chunks) with align != displace weights (rotation term), an rmsd sharing atoms (its MSD entry
     sits before the path frames), a coordination and a hydration (its block partials sit before the frames'); bound 3x TorchForce's own mixed-vs-double difference + 1e3 eps
     (as M1-A2); CV readout vs numpy; determinism (same positions -> bitwise-equal energy and forces);
  2. path B: a 2D metad table over (s, z) on PathBMolink vs PathBMetaD;
  3. chaining: free particles in a triclinic box, the cluster split across the cell faces;
  4. edge cases (non-periodic, CUDA double, both legs on the same float32-rounded positions the module sees; energy to
     1e3 eps64, forces to the float32 rounding of the ABI forces buffer): one frame
     (s = 1, ds = 0; z = MSD), positions on a frame (d = 0), identical frames (uniform p, net force from s exactly
     cancels), large lambda (far frames underflow to p = 0), align != displace per frame;
  5. create errors are reported by reason;
  6. runner: SegmentRunner with a path-s umbrella and a schedule, uninterrupted vs checkpoint + resume: bitwise.
Needs OM_ES_MOLINK_BUILD and the 0.8.0 module.
"""
import os
import shutil

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

EPS32 = float(np.finfo(np.float32).eps)
from test_molink_groups import _legs
from test_molink_rmsd import BOX, _compare, _context, _dhfr, _eval, _free_system, _module_context, _rot

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _frames_along(x0, delta, nf, rng, noise):
    """nf frames x0 + k delta (k = 0..nf-1), each rotated / translated rigidly and with a little noise (OPTIMAL)."""
    out = []
    for k in range(nf):
        R = _rot(rng.normal(0, 1, 3), rng.uniform(0.2, 2.5))
        f = (x0 + k * delta) @ R.T + rng.uniform(-1, 1, 3) + rng.normal(0, noise, x0.shape)
        out.append(f)
    return out


def _lam(frames):
    """PLUMED's usual choice: lambda = 2.3 / mean MSD between neighbouring frames (OPTIMAL, numpy reference)."""
    from om_sampling.cv import reference as cref
    n = len(frames[0])
    w = np.ones(n)
    d = [cref.msd(np.asarray(frames[k + 1]), np.asarray(frames[k]), w, w, "optimal") for k in range(len(frames) - 1)]
    return 2.3 / float(np.mean(d))


# ---------------------------------------------------------------- 1. DHFR parity + determinism

def test_parity_and_determinism():
    from om_sampling.cv.path import path_cv
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    ca = [a.index for a in atoms if a.residue.index < 120 and a.name == "CA"]
    heavy = [a.index for a in atoms if a.residue.index < 45 and a.element.symbol != "H"]
    assert len(heavy) > 256
    rng = np.random.default_rng(11)
    delta = rng.normal(0, 0.04, pos0.shape)
    f1 = _frames_along(pos0[ca], delta[ca], 5, rng, 0.005)
    f2 = _frames_along(pos0[heavy], delta[heavy], 4, rng, 0.005)
    lam1, lam2 = _lam(f1), _lam(f2)
    align2 = [1.0 if atoms[i].name == "CA" else 0.1 for i in heavy]            # w' != w on every frame
    water_o = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
    cvs = (list(path_cv("p", ca, lam=lam1, frames=[f.tolist() for f in f1]))
           + list(path_cv("q", heavy, lam=lam2, frames=[f.tolist() for f in f2], align=align2))
           + [CVSpec("r", "rmsd", tuple(ca), True, {"type": "optimal", "reference": f1[2].tolist()}),
              CVSpec("coord", "coordination", (tuple(ca[:6]), tuple(ca[6:12])), True, {"r0": 0.5, "nn": 6}),
              CVSpec("hyd", "hydration", (tuple(water_o), tuple(heavy[:25])), True, {"r_on": 0.325, "r_off": 0.375})])
    biases = [BiasSpec("h", "harmonic", ("ps", "pz", "qs", "r", "coord", "hyd"),
                       {"kappa": [40.0, 2e4, 30.0, 300.0, 5.0, 0.5], "at": [2.5, 0.0, 2.0, 0.05, 2.0, 5.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    cfg = legs[("molink", "mixed")][0].module_config
    print(f"\n  lambda {lam1:.0f} / {lam2:.0f} nm^-2; module: {len(cfg['pblk_n'])} path blocks "
          f"({cfg['pblk_nf']} frames) for {len(cfg['path_cv'])} path CVs")
    assert cfg["pblk_nf"] == [5, 4] and cfg["path_blk"] == [0, 0, 1]   # ps / pz share their block (qz unused)
    frames = [pos0 + t * delta + rng.normal(0, 0.01, pos0.shape) for t in np.linspace(-0.5, 4.5, 12)]
    assert len(water_o) > 1000
    s_np = _compare(legs, frames, ["ps", "pz", "qs", "r", "coord", "hyd"], legs[("torch", "double")][0], box,
                    tag=f"DHFR (paths over {len(ca)} CA / {len(heavy)} heavy atoms)")
    assert s_np[:, 0].min() < 1.5 and s_np[:, 0].max() > 4.5                # s sweeps the path
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


# ---------------------------------------------------------------- 2. path B table over (s, z)

def test_pathb_table_parity():
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict
    from test_molink_tables import _table
    n = 14
    rng = np.random.default_rng(61)
    x0 = rng.normal(0, 0.4, (n, 3))
    delta = rng.normal(0, 0.06, (n, 3))
    fr = _frames_along(x0, delta, 4, rng, 0.01)
    lam = _lam(fr)
    cvs = [{"name": "ps", "kind": "pathmsd", "atoms": list(range(n)), "frames": [f.tolist() for f in fr], "lambda": lam,
            "component": "s"},
           {"name": "pz", "kind": "pathmsd", "atoms": list(range(n)), "frames": [f.tolist() for f in fr], "lambda": lam,
            "component": "z"}]
    b = {"name": "mtd", "kind": "metad", "cvs": ["ps", "pz"], "sigma": [0.2, 0.002], "height": 1.0, "pace": 50,
         "biasfactor": 6.0, "temperature": 300.0, "grid_min": [0.5, -0.01], "grid_max": [4.5, 0.06],
         "grid_bin": [24, 20]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})
    out = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = _free_system(n, True)
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            pb = (PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1) if leg == "torch"
                  else PathBMolink(pa, cfg.biases[0], system, force_group=1))
            ctx = _context(system, prec, True)
            ctx.setPositions(x0 * u.nanometer)
            ctx.getState(getPositions=True)
            pb.set_values(ctx, _table(pb, 7))
            out[(leg, prec)] = (pb, ctx)
    frames = [x0 + t * delta + rng.normal(0, 0.01, (n, 3)) for t in np.linspace(-0.3, 3.3, 10)]
    E = {k: np.array([_eval(c, x)[0] for x in frames]) for k, (_, c) in out.items()}
    F = {k: np.array([_eval(c, x)[1] for x in frames]) for k, (_, c) in out.items()}
    sz = np.array([out[("torch", "double")][0].cv_values(out[("torch", "double")][1]) for _ in [0]])
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    print(f"\n  path B (s, z) table: lambda {lam:.0f}; last (s, z) {sz[0]}; |E| <= {np.abs(ref_e).max():.2f}; "
          f"PathBMetaD mixed vs double E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de, df = np.abs(E[("molink", prec)] - ref_e).max(), np.abs(F[("molink", prec)] - ref_f).max()
        be = 3 * noise_e + 1e3 * EPS64 * np.abs(ref_e).max()
        bf = 3 * noise_f + 1e3 * EPS64 * np.abs(ref_f).max()
        print(f"  PathBMolink {prec} vs PathBMetaD double: E {de:.1e} (bound {be:.1e}), F {df:.1e} (bound {bf:.1e})")
        assert de <= be and df <= bf


# ---------------------------------------------------------------- 3. chaining across the cell faces

def test_chaining_split_cluster():
    from om_sampling.cv.path import path_cv
    from om_sampling.spec import BiasSpec
    n = 24
    rng = np.random.default_rng(29)
    steps = rng.normal(0, 1, (n, 3))
    steps = 0.2 * steps / np.linalg.norm(steps, axis=1, keepdims=True)
    cluster = np.cumsum(steps, 0)
    cluster -= cluster.mean(0)
    delta = rng.normal(0, 0.05, (n, 3))
    fr = _frames_along(cluster, delta, 4, rng, 0.01)
    cvs = list(path_cv("p", list(range(n)), lam=_lam(fr), frames=[f.tolist() for f in fr]))
    biases = [BiasSpec("h", "harmonic", ("ps", "pz"), {"kappa": [50.0, 3e3], "at": [2.0, 0.0]})]
    inv = np.linalg.inv(BOX)
    frames, split = [], 0
    for t in np.linspace(-0.3, 3.3, 8):
        x = cluster + t * delta + rng.normal(0, 0.01, (n, 3)) + rng.uniform(-0.3, 0.3, 3)   # straddles the corner
        xw = x - np.floor(x @ inv) @ BOX                                                   # wrapped into the cell
        split += int(np.abs(xw - x).max() > 1.0)
        frames.append(xw)
    print(f"\n  chaining: {split}/8 frames have particles wrapped to other cell faces")
    assert split >= 6
    legs = _legs(cvs, biases, lambda: _free_system(n, True), None, True, BOX, frames[0])
    _compare(legs, frames, ["ps", "pz"], legs[("torch", "double")][0], BOX, tag="split cluster")


# ---------------------------------------------------------------- 4. edge cases, same float32 inputs on both legs

def test_edge_cases():
    from om_sampling.cv.path import path_cv
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec
    n = 10
    rng = np.random.default_rng(37)
    base = rng.normal(0, 0.4, (n, 3))
    delta = rng.normal(0, 0.08, (n, 3))
    fr = _frames_along(base, delta, 4, rng, 0.0)
    lam = _lam(fr)
    mid = base + 1.5 * delta + rng.normal(0, 0.005, (n, 3))
    cases = {   # name: (frames, positions, lambda, align weights)
        "one_frame": (fr[:1], mid, lam, None),
        "on_frame": (fr, fr[2], lam, None),
        "midway": (fr, mid, lam, None),
        "identical_frames": ([fr[1]] * 4, mid, lam, None),
        "large_lambda": (fr, mid, 1e3 * lam, None),
        "align_neq": (fr, mid, lam, [1, 1, 1, 1, 1, 0.1, 0.1, 0.1, 2, 2]),
    }
    rows = []
    for name, (frs, x, lm, al) in cases.items():
        cvs = list(path_cv("p", list(range(n)), lam=lm, frames=[np.asarray(f).tolist() for f in frs], pbc=False,
                           align=al))
        biases = [BiasSpec("h", "harmonic", ("ps", "pz"), {"kappa": [3.0, 500.0], "at": [0.3, -0.2]})]
        x32 = np.asarray(x, dtype=np.float32).astype(np.float64)   # what the module sees (MOLINK ABI float32)
        res = {}
        for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
            system = _free_system(n, False)
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, None, force_group=1, readout_device="cpu", **kw)
            ctx = _context(system, "double", False)
            res[leg] = _eval(ctx, x32)
            if leg == "torch":
                sz = pa.cv_values(ctx)
            del ctx
        de = abs(res["molink"][0] - res["torch"][0])
        df = np.abs(res["molink"][1] - res["torch"][1]).max()
        be = 1e3 * EPS64 * max(1.0, abs(res["torch"][0]))
        # the module's forces are float32 (MOLINK ABI forces buffer): each component is rounded at most three times
        # (geomBiasKernel's write, pairForceKernel's and groupForceKernel's adds), <= 1.5 eps32 of the largest
        # component; 2 eps32 of it plus the double floor. The energy is double (1e3 eps64).
        bf = 2 * EPS32 * np.abs(res["torch"][1]).max() + 1e3 * EPS64 * max(1.0, np.abs(res["torch"][1]).max())
        rows.append((name, sz, res["torch"][0], np.abs(res["torch"][1]).max(), de, be, df, bf))
    print()
    for name, sz, e, fm, de, be, df, bf in rows:
        print(f"  {name:16s} s {sz[0]:.6f} z {sz[1]: .3e}  E {e:.4e} |F| {fm:.3e}  dE {de:.1e} (bound {be:.1e})  "
              f"dF {df:.1e} (bound {bf:.1e})")
    for name, sz, e, fm, de, be, df, bf in rows:
        assert de <= be and df <= bf, name
    one = rows[0]
    assert one[1][0] == 1.0                                          # one frame: s = 1 exactly


# ---------------------------------------------------------------- 5. create errors

GOOD = {"cv_kind": [12, 12], "cv_atoms": [-1] * 8, "cv_pbc": [0, 0], "term_cv": [0, 1], "term_kind": [0, 0],
        "term_exp": [2.0, 2.0], "term_eps": [1.0, 1.0], "term_offset": [0.0, 0.0], "term_period": [0.0, 0.0],
        "term_kappa": [0, 0], "term_at": [1, 1], "path_cv": [0, 1], "path_blk": [0, 0], "path_lambda": [50.0, 50.0],
        "path_z": [0, 1], "pblk_n": [3], "pblk_nf": [2], "pblk_whole": [0], "pblk_atoms": [0, 1, 2],
        "pblk_ref": [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2, 0.1],
        "pblk_align": [1.0] * 6, "pblk_displace": [1.0] * 6}


@pytest.mark.parametrize("change,reason", [
    ({"pblk_whole": [1]}, "pblk_whole 1, which needs cv_pbc 1"),
    ({"pblk_whole": [2]}, "pblk_whole must be 0 or 1"),
    ({"pblk_nf": [3]}, "pblk_nf x pblk_n weights"),
    ({"pblk_n": [0]}, "pblk_n must be an integer >= 1"),
    ({"pblk_atoms": [0, 1, 99]}, "atom indices must be integers in"),
    ({"pblk_ref": [0.0] * 17}, "pblk_nf x pblk_n x 3 numbers"),
    ({"pblk_align": [1.0] * 5 + [float("inf")]}, "weights must be finite|not a finite number"),
    ({"path_blk": [0, 1]}, "path_blk must index a path block"),
    ({"path_lambda": [50.0, 0.0]}, "path_lambda must be finite and > 0"),
    ({"path_z": [0, 2]}, "path_z must be 0"),
    ({"path_cv": [0, 0]}, "listed twice in path_cv"),
    ({"path_z": [0]}, "one entry per path CV"),
    ({"cv_kind": [12, 0], "cv_atoms": [-1, -1, -1, -1, 0, 1, -1, -1]}, "path_cv must index a CV of kind 12"),
    ({"path_cv": [0], "path_blk": [0], "path_lambda": [50.0], "path_z": [0]}, "CV 1 \\(kind 12\\) has no path_\\* entry"),
    ({"pblk_n": [3, 3], "pblk_nf": [2, 1], "pblk_whole": [0, 0], "pblk_atoms": [0, 1, 2, 0, 1, 2],
      "pblk_ref": GOOD["pblk_ref"] + [0.0] * 9, "pblk_align": [1.0] * 9, "pblk_displace": [1.0] * 9},
     "path block 1 is not used"),
    ({"cv_kind": [14, 12]}, "cv_kind must be 0..13"),
])
def test_create_errors(change, reason):
    _module_context(GOOD)       # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(GOOD, **change))


# ---------------------------------------------------------------- 6. runner resume

def test_runner_resume_bitwise():
    """SegmentRunner, harmonic umbrella on path s with a schedule plus a wall on z, free particles in a periodic box
    (chaining), MOLINK leg: one run of 600 steps vs 300 + resume from the checkpoint in a new Context to 600: bitwise."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    n = 16
    rng = np.random.default_rng(43)
    start = rng.uniform(-0.6, 0.6, (n, 3))
    delta = rng.normal(0, 0.06, (n, 3))
    fr = _frames_along(start, delta, 5, rng, 0.01)
    lam = _lam(fr)
    p = {"atoms": list(range(n)), "frames": [f.tolist() for f in fr], "lambda": lam}
    cvs = [dict(p, name="ps", kind="pathmsd", component="s"), dict(p, name="pz", kind="pathmsd", component="z")]
    b = {"name": "us", "kind": "harmonic", "cvs": ["ps"], "kappa": [60.0], "at": [1.5],
         "update_schedule": [{"step": 0, "at": [1.5]}, {"step": 600, "at": [3.5]}]}
    w = {"name": "wz", "kind": "upper_wall", "cvs": ["pz"], "kappa": [1e4], "at": [0.05]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b, w]})

    def run(d, steps, fresh):
        system = _free_system(n, True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261111)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="p1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_a3_pathmsd")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; s {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
