"""MOLINK leg M3 R1 (docs/design_molink_leg.md §3.1; user 2026-11-08 "可以" / "对的"): PLUMED RMSD (contract §1.2) in
ost_geom_bias 0.4.0 (cv_kind 9; 4x4 cyclic Jacobi in the module) vs the TorchForce leg (backends/torch/rmsd.py) and the
numpy reference (cv/reference.py: SVD Kabsch, independent of the quaternion route).

  1. parity (DHFR, periodic): rmsd optimal over 400+ heavy atoms (> 256: several scan chunks), optimal with align !=
     displace weights (rotation term) and squared, simple, plus a coordination CV sharing atoms; energy / forces of the
     bias group, MOLINK mixed / double vs TorchForce double, bound 3x TorchForce's own mixed-vs-double difference + 1e3
     eps (as M1-M3); CV readout vs numpy; determinism (same positions -> bitwise-equal energy and forces);
  2. chaining: free particles in a triclinic box, the cluster split across the cell faces (each particle its own
     molecule): MOLINK vs TorchForce and vs numpy on the cluster made whole;
  3. eigen cases (non-periodic, CUDA double): module value from E = s^2 (harmonic kappa 2, at 0) vs numpy on the
     float32-rounded positions the module sees (MOLINK ABI): generic, 180-degree rotation (q = (0,1,0,0)), identical
     structures (d = 0), collinear and planar structures (degenerate eigenvalues; squared, w' = w);
  4. create errors are reported by reason;
  5. runner: SegmentRunner with an rmsd umbrella, uninterrupted vs checkpoint + resume: bitwise;
  6. pathmsd is still refused by name (R2).
Needs OM_ES_MOLINK_BUILD and the 0.4.0 module (OM_ES_MOLINK_MODULES pointing at a build of it).
"""
import json
import os

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
BOX = np.array([[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.3, -0.4, 3.0]])   # OpenMM reduced triclinic form


def _rot(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _context(system, precision, periodic, integrator=None, box=BOX):
    ctx = mm.Context(system, integrator or mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                     {"Precision": precision})
    if periodic:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    return ctx


def _eval(ctx, pos, forces=True):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=forces, groups={1})
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    return (e, st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)) if forces else e


def _free_system(n, periodic):
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    if periodic:
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        f = mm.CustomBondForce("0")
        f.setUsesPeriodicBoundaryConditions(True)
        s.addForce(f)
    return s


def _compare(legs, frames, names, pa_ref, box, use_pbc=True, tag=""):
    """Energies / forces of the bias group on every leg; MOLINK vs TorchForce double within 3x TorchForce's own
    mixed-vs-double difference + 1e3 eps; readout (MOLINK mixed) vs numpy. Returns the numpy CV values."""
    from om_sampling.cv import reference as cref
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    s_np, s_ro = [], []
    for pos in frames:
        for k, (pa, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
        cvv = cref.evaluate(pa_ref.cvs, pos, box, pa_ref.masses, use_pbc=use_pbc)
        s_np.append([cvv[c] for c in names])
        ro = legs[("molink", "mixed")][0].cv_values(legs[("molink", "mixed")][1])
        s_ro.append([ro[pa_ref.cv_names.index(c)] for c in names])
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    s_np, s_ro = np.array(s_np), np.array(s_ro)
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    rng_txt = ", ".join(f"{c} {s_np[:, i].min():.3g}..{s_np[:, i].max():.3g}" for i, c in enumerate(names))
    print(f"\n  {tag}: s ranges {rng_txt}; |E| <= {np.abs(ref_e).max():.1f}, |F| <= {np.abs(ref_f).max():.1f}; readout vs "
          f"numpy {np.abs(s_ro - s_np).max():.1e}; TorchForce mixed vs double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs TorchForce double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.abs(s_ro - s_np).max() <= 1e-9
    return s_np


# ---------------------------------------------------------------- 1. DHFR parity + determinism

def _dhfr():
    import openmmtools
    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    return prm, pos, box


def _dhfr_specs(prm, pos):
    from om_sampling.spec import BiasSpec, CVSpec
    atoms = list(prm.topology.atoms())
    heavy = [a.index for a in atoms if a.residue.index < 60 and a.element.symbol != "H"]
    ca = [a.index for a in atoms if a.residue.index < 80 and a.name == "CA"]
    bb = [a.index for a in atoms if a.residue.index < 30 and a.name in ("N", "CA", "C")]
    rng = np.random.default_rng(5)
    R = _rot([1.0, 2.0, -0.5], 0.7)
    ref_heavy = (pos[heavy] @ R.T) + 1.3 + rng.normal(0, 0.05, (len(heavy), 3))
    ref_bb = pos[bb] + rng.normal(0, 0.06, (len(bb), 3))
    ref_ca = pos[ca] + 0.4 + rng.normal(0, 0.04, (len(ca), 3))
    align_bb = [1.0 if atoms[i].name == "CA" else 0.0 for i in bb]          # align on CA only: w' != w
    cvs = [CVSpec("ropt", "rmsd", tuple(heavy), True, {"type": "optimal", "reference": ref_heavy.tolist()}),
           CVSpec("rneq", "rmsd", tuple(bb), True, {"type": "optimal", "reference": ref_bb.tolist(),
                                                    "align": align_bb, "squared": True}),
           CVSpec("rsim", "rmsd", tuple(ca), True, {"type": "simple", "reference": ref_ca.tolist()}),
           CVSpec("coord", "coordination", (tuple(ca[:6]), tuple(ca[6:12])), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("ropt", "rneq", "rsim", "coord"),
                       {"kappa": [300.0, 2000.0, 400.0, 5.0], "at": [0.05, 0.002, 0.3, 2.0]})]
    return cvs, biases, len(heavy)


def test_parity_and_determinism():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    prm, pos0, box = _dhfr()
    cvs, biases, n_heavy = _dhfr_specs(prm, pos0)
    assert n_heavy > 256
    legs = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu", **kw)
            legs[(leg, prec)] = (pa, _context(system, prec, True, box=box))
    rng = np.random.default_rng(17)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(12)]
    s_np = _compare(legs, frames, ["ropt", "rneq", "rsim", "coord"], legs[("torch", "double")][0], box,
                    tag=f"DHFR ({n_heavy} heavy atoms in ropt)")
    assert np.all(s_np[:, :3] > 0)
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


# ---------------------------------------------------------------- 2. chaining across the cell faces

def test_chaining_split_cluster():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec
    n = 24
    rng = np.random.default_rng(23)
    # a compact chain-like cluster around a cell corner: consecutive atoms 0.15-0.25 nm apart
    steps = rng.normal(0, 1, (n, 3))
    steps = 0.2 * steps / np.linalg.norm(steps, axis=1, keepdims=True)
    cluster = np.cumsum(steps, 0)
    cluster -= cluster.mean(0)
    ref = cluster @ _rot([0.3, -1.0, 0.8], 1.1).T + rng.normal(0, 0.03, (n, 3))
    cvs = [CVSpec("r", "rmsd", tuple(range(n)), True, {"type": "optimal", "reference": ref.tolist()}),
           CVSpec("rs", "rmsd", tuple(range(n)), True, {"type": "simple", "reference": ref.tolist(),
                                                       "align": [1.0] * 12 + [0.2] * 12, "squared": True})]
    biases = [BiasSpec("h", "harmonic", ("r", "rs"), {"kappa": [500.0, 300.0], "at": [0.05, 0.1]})]
    legs = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = _free_system(n, True)
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, None, force_group=1, readout_device="cpu", **kw)
            legs[(leg, prec)] = (pa, _context(system, prec, True))
    inv = np.linalg.inv(BOX)
    frames, split = [], 0
    for k in range(8):
        x = cluster + rng.normal(0, 0.02, (n, 3)) + rng.uniform(-0.3, 0.3, 3)   # straddles the corner at the origin
        frac = x @ inv
        xw = x - np.floor(frac) @ BOX                                      # every particle wrapped into the cell
        split += int(np.abs(xw - x).max() > 1.0)
        frames.append(xw)
    print(f"\n  chaining: {split}/8 frames have particles wrapped to other cell faces")
    assert split >= 6
    _compare(legs, frames, ["r", "rs"], legs[("torch", "double")][0], BOX, tag="split cluster")


# ---------------------------------------------------------------- 3. eigen cases vs numpy on float32 inputs

def test_eigen_cases_vs_numpy():
    from om_sampling.cv import reference as cref
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.spec import BiasSpec, CVSpec
    n = 8
    rng = np.random.default_rng(31)
    base = rng.normal(0, 0.4, (n, 3))
    line = np.outer(np.linspace(-0.7, 0.7, n), [0.3, 0.5, -0.8])
    plane = np.c_[rng.normal(0, 0.5, (n, 2)), np.zeros(n)] @ _rot([1, 1, 0], 0.4).T
    cases = {   # name: (positions, reference, align weights, squared)
        "generic": (base + rng.normal(0, 0.1, (n, 3)), base @ _rot([0, 1, 1], 0.9).T, None, False),
        "generic_neq": (base + rng.normal(0, 0.1, (n, 3)), base @ _rot([1, 0, 1], 2.0).T, [1, 1, 1, 1, 0, 0, 0, 1], True),
        "rot180": (base @ _rot([1, 0, 0], np.pi).T + 0.5 + rng.normal(0, 0.01, (n, 3)), base, None, True),
        "rot180_neq": (base @ _rot([0, 0, 1], np.pi).T + rng.normal(0, 0.01, (n, 3)), base, [2, 1, 1, 1, 1, 1, 1, 3], True),
        "identical": (base, base, None, True),
        "collinear": (line @ _rot([0, 1, 0], 1.0).T * 1.05 + 0.2, line, None, True),
        "planar": (plane @ _rot([0, 0, 1], 0.6).T + rng.normal(0, 0.02, (n, 3)), plane, None, True),
    }
    rows = []
    for name, (x, ref, align, sq) in cases.items():
        p = {"type": "optimal", "reference": np.asarray(ref).tolist(), "squared": sq}
        if align is not None:
            p["align"] = [float(a) for a in align]
        cvs = [CVSpec("r", "rmsd", tuple(range(n)), True, p)]
        biases = [BiasSpec("h", "harmonic", ("r",), {"kappa": [2.0], "at": [0.0]})]
        system = _free_system(n, False)
        pa = PathAMolink(cvs, biases, system, None, force_group=1, readout_device="cpu")
        ctx = _context(system, "double", False)
        e = _eval(ctx, x, forces=False)
        x32 = np.asarray(x, dtype=np.float32).astype(np.float64)      # what the module sees (MOLINK ABI float32)
        s_np = cref.evaluate(pa.cvs, x32, None, pa.masses, use_pbc=False)["r"]
        s_mod = np.sqrt(max(e, 0.0))                                   # E = 0.5 * 2 * s^2
        tol = 1e3 * EPS64 * (1.0 + abs(s_np))
        rows.append((name, s_np, s_mod, abs(s_mod - s_np), tol))
        del ctx
    print()
    for name, s_np, s_mod, d, tol in rows:
        print(f"  {name:12s} numpy {s_np:.15e} module {s_mod:.15e} |d| {d:.1e} (bound {tol:.1e})")
    for name, s_np, s_mod, d, tol in rows:
        assert d <= tol, name


# ---------------------------------------------------------------- 4. create errors

def _module_context(config):
    from om_sampling.runtime.molink_force import module_library, molinkforce
    s = _free_system(4, False)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(module_library("ost_geom_bias"))
    f.setModuleConfig(json.dumps(config))
    f.addGlobalParameter("k", 1.0)
    f.addGlobalParameter("a", 0.0)
    s.addForce(f)
    return _context(s, "mixed", False)


@pytest.mark.parametrize("change,reason", [
    ({"msd_whole": [1]}, "msd_whole needs cv_pbc 1"),
    ({"msd_n": [4]}, "must hold one entry per atom"),
    ({"msd_atoms": [0, 1, 99]}, "atom indices must be integers in"),
    ({"msd_optimal": [2]}, "msd_optimal / msd_squared must be 0 or 1"),
    ({"msd_ref": [0.0] * 8}, "3 numbers per atom"),
    ({"msd_cv": [], "msd_optimal": [], "msd_squared": [], "msd_whole": [], "msd_n": [], "msd_atoms": [],
      "msd_ref": [], "msd_align": [], "msd_displace": []}, "has no msd_\\* entry"),
    ({"msd_squared": []}, "one entry per RMSD CV"),
    ({"cv_kind": [12]}, "cv_kind must be 0..11"),
])
def test_create_errors(change, reason):
    good = {"cv_kind": [9], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [0], "term_cv": [0], "term_kind": [0],
            "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
            "term_at": [1], "msd_cv": [0], "msd_optimal": [1], "msd_squared": [0], "msd_whole": [0], "msd_n": [3],
            "msd_atoms": [0, 1, 2], "msd_ref": [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2, 0.0],
            "msd_align": [1.0, 1.0, 1.0], "msd_displace": [1.0, 1.0, 1.0]}
    _module_context(good)       # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(good, **change))


# ---------------------------------------------------------------- 5. runner resume

def test_runner_resume_bitwise():
    """SegmentRunner, harmonic rmsd umbrella with a schedule on free particles in a periodic box (chaining), MOLINK leg:
    one run of 600 steps vs 300 + resume from the checkpoint in a new Context to 600: bitwise equal."""
    import shutil
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    n = 16
    rng = np.random.default_rng(41)
    start = rng.uniform(-0.6, 0.6, (n, 3))
    ref = start @ _rot([1, 1, 1], 0.5).T + rng.normal(0, 0.05, (n, 3))
    cvs = [{"name": "r", "kind": "rmsd", "atoms": list(range(n)), "type": "optimal", "reference": ref.tolist()}]
    b = {"name": "us", "kind": "harmonic", "cvs": ["r"], "kappa": [800.0], "at": [0.1],
         "update_schedule": [{"step": 0, "at": [0.1]}, {"step": 600, "at": [0.3]}]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _free_system(n, True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261108)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="r1", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_m3_rmsd")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; r {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb


# ---------------------------------------------------------------- 6. pathmsd still refused

def test_pathmsd_refused():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.cv.path import path_cv
    from om_sampling.spec import BiasSpec
    rng = np.random.default_rng(3)
    frames = [rng.normal(0, 0.3, (5, 3)).tolist() for _ in range(3)]
    cvs = list(path_cv("p", list(range(5)), lam=50.0, frames=frames, pbc=False))
    biases = [BiasSpec("h", "harmonic", ("ps",), {"kappa": [10.0], "at": [2.0]})]
    with pytest.raises(ValueError, match="has no MOLINK module yet"):
        PathAMolink(cvs, biases, _free_system(5, False), None, readout_device="cpu")
