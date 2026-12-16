"""CV kinds added 12-15 / 12-16 whose spec names a PLUMED action, against `plumed driver` (2026-12-16, TODOLIST 1215
H123): DIHCOR, PUCKERING (5 and 6 atoms, every component), GYRATION TYPE= (both weightings), DISTANCE COMPONENTS
(displacement), PROJECTION_ON_AXIS, ANGLE with 4 atoms (vector_angle), VOLUME / CELL, on random frames in a triclinic
box; values within 1e4 eps64 max(1, |value|) (the bound of the other driver comparisons), and the energy + forces of
harmonic restraints on the atom CVs through PathABias against --dump-forces."""
import os

import numpy as np
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]
BOX = np.array([[3.0, 0.0, 0.0], [0.4, 3.2, 0.0], [-0.3, 0.5, 3.4]])


def _cvs():
    from om_sampling.spec.cv import CVSpec
    ring6 = (0, 1, 2, 3, 4, 5)
    out = [CVSpec("dc", "dihcor", ((0, 1, 2, 3, 1, 2, 3, 4), (2, 3, 4, 5, 3, 4, 5, 6)), True, {})]
    out += [CVSpec(f"p5{c}", "puckering", (0, 1, 2, 3, 4), True, {"component": c}) for c in ("phs", "amp", "Zx", "Zy")]
    out += [CVSpec(f"p6{c}", "puckering", ring6, True, {"component": c})
            for c in ("qx", "qy", "qz", "phi", "theta", "amplitude")]
    out += [CVSpec(f"g{t.replace('_', '')}{cen[0]}", "gyration_shape", tuple(range(8)), True,
                   {"type": t, "center": cen})
            for t in ("trace", "kappa2", "asphericity", "acylindricity", "gtpc_1", "gyration_2") for cen in
            ("geometric", "mass")]
    out += [CVSpec(f"dx{c}", "displacement", (0, 6), True, {"component": c}) for c in "xyz"]
    out += [CVSpec(f"ap{c}", "axis_projection", (0, 1, 7), True, {"component": c}) for c in ("proj", "ext")]
    out += [CVSpec("va", "vector_angle", (0, 1, 6, 7), True, {})]
    out += [CVSpec(f"c{c}", "cell", (), True, {"component": c}) for c in ("volume", "ax", "by", "cz", "bx", "cx", "cy")]
    return out


def test_new_kinds_vs_plumed():
    import openmm as mm
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    rng = np.random.default_rng(23)
    n = 8
    ring = np.array([[0, 0, 0], [0.15, 0, 0], [0.22, 0.13, 0.02], [0.15, 0.26, -0.03], [0.0, 0.26, 0.04],
                     [-0.07, 0.13, -0.02]], dtype=float)
    base = np.vstack([ring, [[0.4, 0.1, 0.3], [-0.2, 0.4, 0.2]]]) + 1.4
    frames = base + rng.normal(0, 0.03, (4, n, 3))
    masses = np.array([12.0, 14.0, 16.0, 12.0, 1.0, 12.0, 32.0, 12.0])
    cvs = resolve(_cvs(), None, n)
    atom_cvs = [c.name for c in cvs if c.kind != "cell" and not c.name.startswith(("p5phs", "p6phi"))]
    biases = [BiasSpec("b", "harmonic", tuple(atom_cvs), {"kappa": [5.0] * len(atom_cvs), "at": [0.1] * len(atom_cvs)})]
    pl = run_driver(os.path.join(OUT, "plumed_new_kinds"), frames, BOX, masses, cvs, biases)
    npv = np.array([list(evaluate(cvs, f, BOX, masses).values()) for f in pl["frames"]])
    worst = []
    for i, c in enumerate(cvs):
        d = np.abs(pl["cv"][:, i] - npv[:, i])
        if c.period > 0:
            d = np.minimum(d, 2 * np.pi - d)
        worst.append((float(d.max()), c.name))
    print("\n  worst numpy-plumed per CV: " + ", ".join(f"{nm} {v:.1e}" for v, nm in sorted(worst)[-6:]))
    tol = 1e4 * EPS64 * max(1.0, float(np.abs(pl["cv"]).max()))
    assert max(worst)[0] <= tol, max(worst)
    s = mm.System()
    for m in masses:
        s.addParticle(m)
    s.setDefaultPeriodicBoxVectors(*(mm.Vec3(*r) for r in BOX))
    zero = mm.CustomNonbondedForce("0.0")
    zero.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    zero.setCutoffDistance(1.0)
    for _ in range(n):
        zero.addParticle([])
    s.addForce(zero)
    PathABias(cvs, biases, s, None, cuda_graphs=False, readout_device="cpu")
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    de = df = 0.0
    for k, f in enumerate(pl["frames"]):
        ctx.setPositions(f * mm.unit.nanometer)
        ctx.setPeriodicBoxVectors(*(mm.Vec3(*r) for r in BOX))
        st = ctx.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
        F = st.getForces(asNumpy=True).value_in_unit(mm.unit.kilojoule_per_mole / mm.unit.nanometer)
        de = max(de, abs(e - pl["bias"][k]) / max(1.0, abs(pl["bias"][k])))
        df = max(df, np.abs(F - pl["forces"][k]).max() / max(1.0, np.abs(pl["forces"][k]).max()))
    print(f"  energy rel {de:.1e}  forces rel {df:.1e}")
    assert de <= 1e4 * EPS64 and df <= 1e4 * EPS64
