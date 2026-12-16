"""min_distance vs `plumed driver` DISTANCES GROUPA / GROUPB MIN / ALT_MIN / MAX (2026-12-16, TODOLIST 1215 H102):
values on random periodic frames (bound 1e4 eps64 max(1, |value|), as the other driver comparisons) and the energy +
forces of harmonic restraints on them through PathABias against --dump-forces."""
import os

import numpy as np
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]


def test_min_distance_vs_plumed():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.cv import resolve
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    rng = np.random.default_rng(9)
    box = np.diag([2.0, 2.2, 2.4])
    n = 9
    frames = rng.uniform(0, 1, (4, n, 3)) * np.diag(box)
    masses = np.full(n, 12.0)
    cvs = resolve([CVSpec("mn", "min_distance", ((0, 1, 2), (3, 4, 5, 6)), True, {"beta": 50.0}),
                   CVSpec("am", "min_distance", ((0, 1), (5, 6, 7, 8)), True, {"beta": 20.0, "type": "alt_min"}),
                   CVSpec("mx", "min_distance", ((0, 1, 2), (7, 8)), True, {"beta": 0.05, "type": "max"})],
                  None, n)
    biases = [BiasSpec("b", "harmonic", ("mn", "am", "mx"), {"kappa": [100.0, 50.0, 20.0], "at": [0.3, 0.3, 1.0]})]
    pl = run_driver(os.path.join(OUT, "plumed_min_distance"), frames, box, masses, cvs, biases)
    from om_sampling.cv.reference import evaluate
    npv = np.array([list(evaluate(cvs, f, box, masses).values()) for f in pl["frames"]])
    d = np.abs(pl["cv"] - npv).max()
    print(f"  numpy-plumed max {d:.1e}; plumed range {pl['cv'].min():.4f}..{pl['cv'].max():.4f}")
    assert d <= 1e4 * EPS64 * max(1.0, np.abs(pl["cv"]).max())
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(*(mm.Vec3(*r) for r in box))
    zero = mm.CustomNonbondedForce("0.0")              # periodic System (as test_gyrate_position_ss_plumed)
    zero.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    zero.setCutoffDistance(0.9)
    for _ in range(n):
        zero.addParticle([])
    s.addForce(zero)
    pa = PathABias(cvs, biases, s, None, cuda_graphs=False, readout_device="cpu")
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    de, df = 0.0, 0.0
    for k, f in enumerate(pl["frames"]):
        c.setPositions(f * u.nanometer)
        st = c.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        F = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        de = max(de, abs(e - pl["bias"][k]) / max(1.0, abs(pl["bias"][k])))
        df = max(df, np.abs(F - pl["forces"][k]).max() / max(1.0, np.abs(pl["forces"][k]).max()))
    print(f"  energy rel {de:.1e}  forces rel {df:.1e}")
    assert de <= 1e4 * EPS64 and df <= 1e4 * EPS64
