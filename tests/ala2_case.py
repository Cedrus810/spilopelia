"""ala2 test case shared by the Phase 1 tests: every CV kind, groups (mass and geometric centers, intra- and
cross-molecule), every bias kind, a periodic restraint centre near the branch cut, and walls that are active on some
frames and inactive on others. Frames: the 21 G0 frames (tests/data/ala2_frames.npy, = experiments/2026-10-15_G0)."""
import os
from types import SimpleNamespace

import numpy as np

from conftest import ALA2_DATA

HERE = os.path.dirname(__file__)


def compact_waters(frames, box, n=3, first_water=22):
    """n water oxygens (different molecules) whose mutual minimum-image distances stay smallest over all frames:
    greedy from the pair with the smallest maximum distance. Keeps the cross-molecule group well inside half a box."""
    from om_sampling.cv.reference import mic
    ox = np.arange(first_water, frames.shape[1], 3)
    dmax = np.zeros((len(ox), len(ox)))
    for f in frames:
        x = f[ox]
        dmax = np.maximum(dmax, np.linalg.norm(mic(x[:, None, :] - x[None, :, :], box), axis=-1))
    np.fill_diagonal(dmax, np.inf)
    i, j = np.unravel_index(np.argmin(dmax), dmax.shape)
    group = [i, j]
    while len(group) < n:
        cand = np.max(dmax[group], axis=0)
        cand[group] = np.inf
        group.append(int(np.argmin(cand)))
    return [int(ox[k]) for k in group]


def load():
    import openmm.app as app
    import openmm.unit as u

    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict

    prmtop = app.AmberPrmtopFile(os.path.join(ALA2_DATA, "alanine-dipeptide.prmtop"))
    inpcrd = app.AmberInpcrdFile(os.path.join(ALA2_DATA, "alanine-dipeptide.crd"))
    box = np.array([[v.x, v.y, v.z] for v in inpcrd.boxVectors.value_in_unit(u.nanometer)])
    frames = np.load(os.path.join(HERE, "data", "ala2_frames.npy"))
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])
    wo = compact_waters(frames, box)  # three water oxygens of different molecules: a cross-molecule group
    cvs = [
        {"name": "dcross", "kind": "distance", "atoms": [8, 1408]},                       # CA - water O, cross-molecule
        {"name": "dintra", "kind": "distance", "atoms": [1, 18]},
        {"name": "ang", "kind": "angle", "atoms": ["1:N", "1:CA", "1:C"]},
        {"name": "phi", "kind": "torsion", "atoms": "phi:1"},
        {"name": "psi", "kind": "torsion", "atoms": "psi:1"},
        {"name": "comw", "kind": "distance", "atoms": [["1:N", "1:CA", "1:C"], [1408, 1409, 1410]]},  # mass centers
        {"name": "cenm", "kind": "distance", "atoms": [8, wo], "center": "geometric"},   # 3 molecules in one group
        {"name": "comb", "kind": "combine", "args": ["dintra", "phi"], "coefficients": [1.0, 0.5],
         "offsets": [0.6, 1.0], "powers": [1, 2]},
    ]
    cfg0 = config_from_dict({"cvs": cvs})
    rcvs = resolve(cfg0.cvs, prmtop.topology, system.getNumParticles())
    vals = np.array([list(evaluate(rcvs, f, box, masses).values()) for f in frames])
    med = {c.name: float(np.median(vals[:, i])) for i, c in enumerate(rcvs)}
    biases = [
        {"name": "us", "kind": "harmonic", "cvs": ["phi", "psi"], "kappa": [200.0, 150.0], "at": [-1.2, 2.9]},
        {"name": "rd", "kind": "harmonic", "cvs": ["dcross", "comw"], "kappa": [500.0, 300.0], "at": [0.6, 0.8]},
        {"name": "uw", "kind": "upper_wall", "cvs": ["dintra"], "kappa": 400.0, "at": med["dintra"], "offset": 0.02},
        {"name": "lw", "kind": "lower_wall", "cvs": ["ang"], "kappa": 50.0, "at": med["ang"], "exp": 4, "eps": 0.5,
         "offset": 0.05},
        {"name": "rc", "kind": "harmonic", "cvs": ["comb"], "kappa": 100.0, "at": 0.2},
        {"name": "rcen", "kind": "harmonic", "cvs": ["cenm"], "kappa": 100.0, "at": 0.6},
    ]
    cfg = config_from_dict({"cvs": cvs, "biases": biases})
    return SimpleNamespace(prmtop=prmtop, topology=prmtop.topology, box=box, frames=frames, masses=masses,
                           config=cfg, cvs=rcvs, biases=cfg.biases, cv_values=vals, water_group=wo,
                           make_system=lambda: prmtop.createSystem(nonbondedMethod=app.PME,
                                                                   nonbondedCutoff=0.9 * u.nanometer,
                                                                   constraints=app.HBonds))


def context(system, precision, deterministic=False, seed=20261015, dt_ps=0.002):
    import openmm as mm
    import openmm.unit as u
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, dt_ps * u.picoseconds)
    integ.setRandomNumberSeed(seed)
    props = {"Precision": precision}
    if deterministic:
        props["DeterministicForces"] = "true"
    return mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), props)


def energy_forces(ctx, pos_nm, box, group=1):
    import openmm as mm
    import openmm.unit as u
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos_nm * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={group})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            np.array(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), dtype=np.float64))
