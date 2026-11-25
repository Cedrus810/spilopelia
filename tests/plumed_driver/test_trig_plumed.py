"""kind trig (docs/design_ptp1b_base.md §1, B1; T-V1) vs `plumed driver` CUSTOM on the ala2 frames: PathABias
(TorchForce, Reference platform = float64, no GPU) and the numpy reference. cos / sin of the periodic phi and psi
(integer multipliers, offsets that put x - x0 across +-pi), a trig of a nested combine, a combine of trigs. Same
tolerance as test_plumed.py: 1e4 * eps64 * max|Q|."""
import os

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]


def _case(ala2):
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    base = [c for c in ala2.config.to_dict()["cvs"]]
    cvs = base + [
        {"name": "cphi", "kind": "trig", "args": ["phi"], "function": "cos"},
        {"name": "sphi", "kind": "trig", "args": ["phi"], "function": "sin", "coefficient": 2.0, "offset": 2.8,
         "multiplier": 2},
        {"name": "cpsi", "kind": "trig", "args": ["psi"], "function": "cos", "offset": -3.0, "multiplier": 3},
        {"name": "scomb", "kind": "trig", "args": ["comb"], "function": "sin", "coefficient": 0.7, "offset": 0.3,
         "multiplier": 1.7},
        {"name": "emb", "kind": "combine", "args": ["cphi", "sphi", "scomb"], "coefficients": [1.0, 0.5, -0.4],
         "offsets": [0.2, 0.0, 0.0], "powers": [2, 1, 1]},
    ]
    biases = [{"name": "h", "kind": "harmonic", "cvs": ["cphi", "sphi", "cpsi", "scomb", "emb"],
               "kappa": [40.0, 30.0, 20.0, 25.0, 15.0], "at": [0.3, -0.5, 0.1, 0.2, 0.4]}]
    cfg = config_from_dict({"cvs": cvs, "biases": biases})
    return resolve(cfg.cvs, ala2.topology, len(ala2.masses)), cfg.biases


def test_trig_vs_plumed(ala2):
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    cvs, biases = _case(ala2)
    pl = run_driver(os.path.join(OUT, "plumed_trig"), ala2.frames, ala2.box, ala2.masses, cvs, biases)
    frames = pl["frames"]
    system = ala2.make_system()
    for f in list(system.getForces()):
        f.setForceGroup(0)
    bias = PathABias(cvs, biases, system, ala2.topology, force_group=1, cuda_graphs=False, readout_device="cpu")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    S, E, F, S_np = [], [], [], []
    for x in frames:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
        S.append(bias.cv_values(ctx))
        S_np.append(list(evaluate(cvs, x, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    ok = True
    names = [c.name for c in cvs]
    for i, c in enumerate(cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][:, i]).max())
        d, dn = np.abs(S[:, i] - pl["cv"][:, i]).max(), np.abs(S_np[:, i] - pl["cv"][:, i]).max()
        print(f"  {c.name:7s} readout-plumed {d:.1e}  numpy-plumed {dn:.1e}  tol {tol:.1e}")
        ok &= d <= tol and dn <= tol
    tolE, tolF = 1e4 * EPS64 * np.abs(pl["bias"]).max(), 1e4 * EPS64 * np.abs(pl["forces"]).max()
    dE, dF = np.abs(E - pl["bias"]).max(), np.abs(F - pl["forces"]).max()
    print(f"  bias energy |E| <= {np.abs(pl['bias']).max():.1f}: dE {dE:.1e} tol {tolE:.1e}; "
          f"forces |F| <= {np.abs(pl['forces']).max():.1f}: dF {dF:.1e} tol {tolF:.1e}")
    assert ok and dE <= tolE and dF <= tolF
    for n in ("cphi", "sphi", "cpsi", "scomb", "emb"):           # every trig output actually varies over the frames
        assert np.ptp(S[:, names.index(n)]) > 0.05, n
    # the offsets put x - x0 across +-pi on some frames (the wrap branch is exercised)
    psi = S[:, names.index("psi")]
    assert np.any(np.abs(psi + 3.0) > np.pi)


def _cvpath_case(ala2):
    """cvpath (B2, T-V2) on (phi, psi, dintra): frames along a phi / psi line crossing psi = +-pi, s and z; a cvpath of
    a trig and a combine; a trig of a cvpath."""
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    base = [c for c in ala2.config.to_dict()["cvs"]]
    S = np.array(ala2.cv_values)
    names = [c.name for c in ala2.cvs]
    lo = S[:, [names.index("phi"), names.index("psi"), names.index("dintra")]].min(axis=0)
    hi = S[:, [names.index("phi"), names.index("psi"), names.index("dintra")]].max(axis=0)
    frames = [list(lo + (hi - lo) * t) for t in np.linspace(0.0, 1.0, 7)]
    frames[3][1] = 3.1                                  # one frame next to +pi (periodic difference)
    cvs = base + [
        {"name": "ps", "kind": "cvpath", "args": ["phi", "psi", "dintra"], "frames": frames, "lambda": 3.0,
         "coefficients": [1.0, 0.8, 5.0]},
        {"name": "pz", "kind": "cvpath", "args": ["phi", "psi", "dintra"], "frames": frames, "lambda": 3.0,
         "coefficients": [1.0, 0.8, 5.0], "component": "z"},
        {"name": "cphi", "kind": "trig", "args": ["phi"], "function": "cos"},
        {"name": "pq", "kind": "cvpath", "args": ["cphi", "comb"], "frames": [[-1.0, 0.0], [0.0, 0.5], [1.0, 1.0]],
         "lambda": 4.0},
        {"name": "sps", "kind": "trig", "args": ["ps"], "function": "sin", "multiplier": 0.5},
    ]
    biases = [{"name": "h", "kind": "harmonic", "cvs": ["ps", "pz", "pq", "sps"], "kappa": [10.0, 5.0, 20.0, 15.0],
               "at": [3.0, 0.5, 1.5, 0.2]}]
    cfg = config_from_dict({"cvs": cvs, "biases": biases})
    return resolve(cfg.cvs, ala2.topology, len(ala2.masses)), cfg.biases


def test_cvpath_vs_plumed(ala2):
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    cvs, biases = _cvpath_case(ala2)
    pl = run_driver(os.path.join(OUT, "plumed_cvpath"), ala2.frames, ala2.box, ala2.masses, cvs, biases)
    frames = pl["frames"]
    system = ala2.make_system()
    for f in list(system.getForces()):
        f.setForceGroup(0)
    bias = PathABias(cvs, biases, system, ala2.topology, force_group=1, cuda_graphs=False, readout_device="cpu")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    S, E, F, S_np = [], [], [], []
    for x in frames:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
        S.append(bias.cv_values(ctx))
        S_np.append(list(evaluate(cvs, x, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    ok = True
    names = [c.name for c in cvs]
    for i, c in enumerate(cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][:, i]).max())
        d, dn = np.abs(S[:, i] - pl["cv"][:, i]).max(), np.abs(S_np[:, i] - pl["cv"][:, i]).max()
        print(f"  {c.name:7s} readout-plumed {d:.1e}  numpy-plumed {dn:.1e}  tol {tol:.1e}")
        ok &= d <= tol and dn <= tol
    tolE, tolF = 1e4 * EPS64 * np.abs(pl["bias"]).max(), 1e4 * EPS64 * np.abs(pl["forces"]).max()
    dE, dF = np.abs(E - pl["bias"]).max(), np.abs(F - pl["forces"]).max()
    print(f"  bias energy |E| <= {np.abs(pl['bias']).max():.1f}: dE {dE:.1e} tol {tolE:.1e}; "
          f"forces |F| <= {np.abs(pl['forces']).max():.1f}: dF {dF:.1e} tol {tolF:.1e}")
    assert ok and dE <= tolE and dF <= tolF
    for n in ("ps", "pz", "pq", "sps"):
        assert np.ptp(S[:, names.index(n)]) > 0.05, n
