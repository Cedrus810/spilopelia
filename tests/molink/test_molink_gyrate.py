"""MOLINK leg M3+ gyrate (user 2026-11-08 "gyrate 做" / "顺序接着做 gyrate"): PLUMED GYRATION TYPE=RADIUS (contract
§1.3) in ost_geom_bias 0.4.1 as a kind-9 MSD entry (reference 0, SIMPLE, atoms made whole - since
module 0.8.6 by chaining, msd_whole 1; 0.4.1-0.8.5 against the first atom, msd_whole 2) vs the TorchForce leg (backends/torch/cvset.py) and the numpy reference (cv/reference.py).

  1. parity (DHFR, periodic): gyrate geometric over 80 CA, gyrate mass-weighted over 400+ heavy atoms (> 256), an
     rmsd sharing the CA (both kinds in one module); bound as test_molink_rmsd (3x TorchForce's own mixed-vs-double
     difference + 1e3 eps); readout vs numpy; determinism;
  2. split cluster: free particles of different masses in a triclinic box, wrapped onto other cell faces: geometric
     and mass-weighted gyrate vs TorchForce and numpy;
  3. create error: msd_whole outside 0..2.
  4. (module 0.8.6, user 2026-11-15 "A": groups made whole by PLUMED's chaining) a whole chain molecule spanning ~5x
     half the box, wrapped atom by atom: gyrate (geometric / mass) and a COM distance on both legs equal the unwrapped
     molecule; the old first-atom rule differs.
Needs OM_ES_MOLINK_BUILD and the 0.4.1 module (4.: 0.8.6).
"""
import os

import numpy as np
import openmm.app as app
import openmm.unit as u
import pytest

from test_molink_rmsd import BOX, _compare, _context, _dhfr, _eval, _free_system, _module_context, _rot

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _legs(cvs, biases, make_system, topology, box):
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    legs = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = make_system()
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, topology, force_group=1, readout_device="cpu", **kw)
            legs[(leg, prec)] = (pa, _context(system, prec, True, box=box))
    return legs


def test_parity_and_determinism():
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    ca = [a.index for a in atoms if a.residue.index < 80 and a.name == "CA"]
    heavy = [a.index for a in atoms if a.residue.index < 60 and a.element.symbol != "H"]
    assert len(heavy) > 256
    rng = np.random.default_rng(9)
    ref_ca = pos0[ca] @ _rot([1, 0, 1], 0.3).T + rng.normal(0, 0.05, (len(ca), 3))
    cvs = [CVSpec("rg", "gyrate", tuple(ca), True, {}),
           CVSpec("rgm", "gyrate", tuple(heavy), True, {"center": "mass"}),
           CVSpec("r", "rmsd", tuple(ca), True, {"type": "optimal", "reference": ref_ca.tolist()})]
    biases = [BiasSpec("h", "harmonic", ("rg", "rgm", "r"), {"kappa": [500.0, 300.0, 200.0], "at": [1.4, 1.3, 0.1]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs = _legs(cvs, biases, make, prm.topology, box)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(12)]
    s_np = _compare(legs, frames, ["rg", "rgm", "r"], legs[("torch", "double")][0], box, tag="DHFR gyrate")
    assert np.all(s_np[:, :2] > 0.5)
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


def test_split_cluster_masses():
    from om_sampling.spec import BiasSpec, CVSpec
    n = 20
    rng = np.random.default_rng(29)
    masses = rng.choice([1.008, 12.01, 14.01, 16.0, 32.06], n)
    cluster = rng.normal(0, 0.35, (n, 3))

    def make():
        s = _free_system(n, True)
        for i in range(n):
            s.setParticleMass(i, masses[i])
        return s

    cvs = [CVSpec("g", "gyrate", tuple(range(n)), True, {}),
           CVSpec("gm", "gyrate", tuple(range(n)), True, {"center": "mass"})]
    biases = [BiasSpec("h", "harmonic", ("g", "gm"), {"kappa": [400.0, 400.0], "at": [0.4, 0.45]})]
    legs = _legs(cvs, biases, make, None, BOX)
    inv = np.linalg.inv(BOX)
    frames, split = [], 0
    for _ in range(8):
        x = cluster + rng.normal(0, 0.03, (n, 3)) + rng.uniform(-0.3, 0.3, 3)
        xw = x - np.floor(x @ inv) @ BOX
        split += int(np.abs(xw - x).max() > 1.0)
        frames.append(xw)
    print(f"\n  split cluster: {split}/8 frames have particles wrapped to other cell faces")
    assert split >= 6
    s_np = _compare(legs, frames, ["g", "gm"], legs[("torch", "double")][0], BOX, tag="split cluster gyrate")
    assert np.abs(s_np[:, 0] - s_np[:, 1]).max() > 1e-3          # mass weighting changes the value


def test_create_error_whole_mode():
    good = {"cv_kind": [9], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [0], "term_cv": [0], "term_kind": [0],
            "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
            "term_at": [1], "msd_cv": [0], "msd_optimal": [0], "msd_squared": [0], "msd_whole": [0], "msd_n": [3],
            "msd_atoms": [0, 1, 2], "msd_ref": [0.0] * 9, "msd_align": [1.0] * 3, "msd_displace": [1.0] * 3}
    _module_context(good)
    with pytest.raises(Exception, match="msd_whole must be 0 \\(none\\), 1 \\(chaining\\) or 2"):
        _module_context(dict(good, msd_whole=[3]))


def test_group_wider_than_half_box():
    from om_sampling.cv.reference import evaluate, mic
    from om_sampling.spec import BiasSpec, CVSpec
    n = 40
    rng = np.random.default_rng(73)
    steps = rng.normal(0, 1, (n - 1, 3))
    steps = 0.25 * steps / np.linalg.norm(steps, axis=1, keepdims=True) + np.array([0.15, 0.05, 0.02])
    whole = np.vstack([np.zeros(3), np.cumsum(steps, 0)]) + 1.0
    masses = rng.choice([1.008, 12.01, 14.01, 16.0], n)
    half = 0.5 * min(BOX[0, 0], BOX[1, 1], BOX[2, 2])
    span = np.abs(whole - whole[0]).max()
    assert span > 3 * half and np.linalg.norm(steps, axis=1).max() < half

    def make():
        s = _free_system(n, True)
        for i in range(n):
            s.setParticleMass(i, masses[i])
        return s

    grp = tuple(range(n))
    cvs = [CVSpec("g", "gyrate", grp, True, {}), CVSpec("gm", "gyrate", grp, True, {"center": "mass"}),
           CVSpec("d", "distance", (grp[:12], grp[-12:]), True, {})]
    biases = [BiasSpec("h", "harmonic", ("g", "gm", "d"), {"kappa": [50.0, 50.0, 50.0], "at": [2.0, 2.0, 5.0]})]
    legs = _legs(cvs, biases, make, None, BOX)
    frames = [whole + rng.normal(0, 0.01, (n, 3)) + rng.integers(-2, 3, (n, 3)) @ BOX for _ in range(6)]
    s_np = _compare(legs, frames, ["g", "gm", "d"], legs[("torch", "double")][0], BOX, tag="chain wider than half a box")
    pa = legs[("torch", "double")][0]
    raw = evaluate(pa.cvs, whole, None, masses, use_pbc=False)
    com = lambda g: (masses[list(g)][:, None] * whole[list(g)]).sum(0) / masses[list(g)].sum()
    raw["d"] = float(np.linalg.norm(mic(com(grp[-12:]) - com(grp[:12]), BOX)))   # between points: minimum image (§1)
    ref0 = evaluate(pa.cvs, whole + rng.integers(-2, 3, (n, 3)) @ BOX, BOX, masses)
    old = frames[0][0] + mic(frames[0] - frames[0][0], BOX)
    old_rg = np.sqrt(((old - old.mean(0)) ** 2).sum(1).mean())
    print(f"  span {span:.2f} nm (half box {half:.2f}); Rg {s_np[0, 0]:.4f} (old first-atom rule {old_rg:.4f})")
    for c in ("g", "gm", "d"):
        assert abs(ref0[c] - raw[c]) <= 1e-9 * max(1, abs(raw[c])), c
    assert abs(old_rg - s_np[0, 0]) > 0.1
