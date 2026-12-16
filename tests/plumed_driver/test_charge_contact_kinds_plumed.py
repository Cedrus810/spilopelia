"""dhenergy (one and two groups), dipole (norm and components), contactmap_dist, bridge, point_distance and native_q
against `plumed driver` DHENERGY / DIPOLE / CONTACTMAP CMDIST / BRIDGE / FIXEDATOM + DISTANCE / CONTACTMAP SUM with Q
switches and weight 1/N (2026-12-16, TODOLIST 1215 H124, native_q H125); the charges reach PLUMED through the masses.mc file (run_driver(charges=)) and ours through each CV's
"charges". Random frames in an orthorhombic box; values within 1e4 eps64 max(1, |value|), and the energy + forces of
harmonic restraints through PathABias against --dump-forces (same bound)."""
import os

import numpy as np
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]


def test_charge_contact_kinds_vs_plumed():
    import openmm as mm
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    rng = np.random.default_rng(31)
    n = 12
    box = np.diag([2.6, 2.8, 3.0])
    q = rng.uniform(-0.8, 0.8, n)
    masses = rng.uniform(1.0, 16.0, n)
    frames = rng.uniform(0.9, 1.9, (4, n, 3))
    A, B, K = (0, 1, 2), (3, 4), (5, 6, 7, 8)
    specs = [CVSpec("dh1", "dhenergy", (A,), True, {"ionic_strength": 0.15, "charges": list(q[list(A)])}),
             CVSpec("dh2", "dhenergy", (A, B), True, {"ionic_strength": 0.1, "temperature": 310.0, "epsilon": 70.0,
                                                      "charges": list(q[list(A + B)])}),
             CVSpec("mu", "dipole", (0, 1, 2, 3, 4), True, {"charges": list(q[:5])}),
             *[CVSpec(f"mu{c}", "dipole", (0, 1, 2, 3, 4), True, {"component": c, "charges": list(q[:5])})
               for c in "xyz"],
             CVSpec("cm", "contactmap_dist", ((0, 5), (1, 6), (2, 9)), True,
                    {"r0": 0.4, "nn": 6, "reference": [0.8, 0.2, 0.5], "weights": [1.0, 2.0, 0.5]}),
             CVSpec("br", "bridge", ((0, 1), (2, 3), K), True, {"r0_a": 0.45, "r0_b": 0.5, "nn": 6}),
             CVSpec("nq", "native_q", ((0, 5), (1, 6), (2, 9), (3, 10)), True,             # H125
                    {"reference": [0.5, 0.6, 0.4, 0.7], "beta": 40.0, "lambda": 1.5}),
             CVSpec("pd", "point_distance", (10,), True, {"point": [0.3, 2.5, 1.0]}),
             *[CVSpec(f"pd{c}", "point_distance", (11,), True, {"point": [1.2, 0.1, 2.9], "component": c})
               for c in "xyz"]]
    cvs = resolve(specs, None, n)
    biases = [BiasSpec("b", "harmonic", tuple(c.name for c in cvs),
                       {"kappa": [2.0] * len(cvs), "at": [0.1] * len(cvs)})]
    pl = run_driver(os.path.join(OUT, "plumed_charge_contact"), frames, box, masses, cvs, biases, charges=q)
    npv = np.array([list(evaluate(cvs, f, box, masses).values()) for f in pl["frames"]])
    worst = sorted((float(np.abs(pl["cv"][:, i] - npv[:, i]).max()), c.name) for i, c in enumerate(cvs))
    print("\n  worst numpy-plumed per CV: " + ", ".join(f"{nm} {v:.1e}" for v, nm in worst[-6:]))
    assert worst[-1][0] <= 1e4 * EPS64 * max(1.0, float(np.abs(pl["cv"]).max())), worst[-1]
    s = mm.System()
    for m in masses:
        s.addParticle(float(m))
    s.setDefaultPeriodicBoxVectors(*(mm.Vec3(*r) for r in box))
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
        st = ctx.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
        F = st.getForces(asNumpy=True).value_in_unit(mm.unit.kilojoule_per_mole / mm.unit.nanometer)
        de = max(de, abs(e - pl["bias"][k]) / max(1.0, abs(pl["bias"][k])))
        df = max(df, np.abs(F - pl["forces"][k]).max() / max(1.0, np.abs(pl["forces"][k]).max()))
    print(f"  energy rel {de:.1e}  forces rel {df:.1e}")
    assert de <= 1e4 * EPS64 and df <= 1e4 * EPS64
