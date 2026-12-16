"""kind custom (2026-12-16, TODOLIST 1215 H132 / H133) vs `plumed driver` CUSTOM on the ala2 frames: PathABias
(TorchForce, Reference platform = float64) and the numpy reference (spec.expression.evaluate, Python's math on the
parsed tree; independent of the TorchScript postfix program). Expressions use every supported function, the Lepton
constants, ^ and **, user VAR names, a combine argument and the periodic phi / psi; harmonic biases on the custom
CVs. Same tolerance as test_plumed.py / test_trig_plumed.py: 1e4 * eps64 * max|Q|."""
import os

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]

FUNCS = {
    "c1": (["phi", "psi", "comb"], None, "exp(-x^2)*cos(y) + sqrt(abs(z)+0.1) - atan2(x, y)/pi"),
    "c2": (["phi", "psi"], ["a", "b"], "step(a)*square(b) + max(a,b) - min(a,b)**2 + select(step(a), tanh(b), erf(b))"),
    "c3": (["phi", "dintra"], ["u", "r"], "recip(2+cos(u)) + cube(sin(u))*log(1.5+sin(u)) + e^(-r^2/2) - erfc(r)"),
    "c4": (["psi", "ang"], ["p", "q"], "sec(p/3) + csc(1+q/4) + cot(1+q/4) + tan(p/4) + sinh(p/4)*cosh(q-2)"),
    "c5": (["dintra", "ang"], ["r", "q"], "asin(r/2) + acos(r/3) + atan(q) - 2^-r + pi_2*sqrt2 - ln2/log10e"),
}


def _case(ala2):
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    cvs = list(ala2.config.to_dict()["cvs"])
    for name, (args, var, func) in FUNCS.items():
        d = {"name": name, "kind": "custom", "args": args, "func": func}
        if var:
            d["var"] = var
        cvs.append(d)
    biases = [{"name": "h", "kind": "harmonic", "cvs": list(FUNCS), "kappa": [10.0, 8.0, 6.0, 5.0, 4.0],
               "at": [0.3, -0.5, 0.1, 0.2, 0.4]}]
    cfg = config_from_dict({"cvs": cvs, "biases": biases})
    return resolve(cfg.cvs, ala2.topology, len(ala2.masses)), cfg.biases


def test_custom_vs_plumed(ala2):
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    cvs, biases = _case(ala2)
    pl = run_driver(os.path.join(OUT, "plumed_custom"), ala2.frames, ala2.box, ala2.masses, cvs, biases)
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
    for n in FUNCS:                                              # every custom output varies over the frames
        assert np.ptp(S[:, names.index(n)]) > 0.01, n
    phi = S[:, names.index("phi")]
    assert (phi > 0).any() and (phi < 0).any()                   # both step / select branches taken
