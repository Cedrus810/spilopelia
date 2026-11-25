"""kind cvpath on the MOLINK leg (docs/design_ptp1b_base.md §2, B2, T-V2; module 0.8.14 CVPATH rows, comb_func 3):

  1. DHFR (periodic): s and z of a path in (torsion, COM distance, coordination) space (the torsion's frames cross
     +-pi), a path whose arguments are a trig and a combine, a combine of a path; harmonic bias on them. TorchForce vs
     MOLINK mixed / double within 3x TorchForce's own mixed-vs-double difference + 1e3 eps (as test_molink_cvgraph);
  2. finite differences of the MOLINK double bias energy vs its forces (bound as test_molink_cvgraph 2.);
  3. create errors of the cp_* tables by reason.
Needs OM_ES_MOLINK_BUILD and the 0.8.14 module (OM_ES_MOLINK_MODULES or build/molink).
"""
import os

import numpy as np
import openmm.app as app
import openmm.unit as u
import pytest

from test_molink_cvgraph import GOOD
from test_molink_groups import _legs
from test_molink_rmsd import _compare, _dhfr, _eval, _module_context

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _dhfr_cvpath():
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    res = lambda lo, hi, heavy=False: tuple(a.index for a in atoms if lo <= a.residue.index < hi
                                            and (not heavy or a.element.symbol != "H"))
    bb = lambda r: tuple(a.index for a in atoms if a.residue.index == r and a.name in ("N", "CA", "C"))
    base = [CVSpec("tor", "torsion", (bb(40), bb(41), bb(42), bb(43)), True, {}),
            CVSpec("dcom", "distance", (res(10, 11), res(60, 61)), True, {}),
            CVSpec("coord", "coordination", (res(70, 71, True), res(72, 73, True)), True, {"r0": 0.5, "nn": 6})]
    masses = [a.element.mass.value_in_unit(u.dalton) for a in atoms]
    v = evaluate(resolve(base, prm.topology, len(atoms)), pos0, box, masses)
    t0, d0, c0 = v["tor"], v["dcom"], v["coord"]
    ct0, c10 = np.cos(t0), 1.5 * (d0 - 0.5) ** 2 + 0.3 * c0          # trig / combine below, at the start frame
    # frames around the start values; the torsion frames go across +-pi (t0 + 2.6 wraps when |t0| is not small)
    frames = [[t0 - 0.6 + 0.4 * k, d0 - 0.1 + 0.05 * k, c0 * (0.8 + 0.1 * k)] for k in range(5)]
    frames.append([t0 + 2.6, d0 + 0.2, c0])
    path = {"args": ["tor", "dcom", "coord"], "frames": frames, "lambda": 4.0, "coefficients": [1.0, 3.0, 0.5]}
    cvs = base + [
        CVSpec("ps", "cvpath", (), True, dict(path)),
        CVSpec("pz", "cvpath", (), True, dict(path, component="z")),
        CVSpec("ct", "trig", (), True, {"args": ["tor"], "function": "cos"}),
        CVSpec("c1", "combine", (), True, {"args": ["dcom", "coord"], "coefficients": [1.5, 0.3], "offsets": [0.5, 0.0],
                                           "powers": [2.0, 1.0]}),
        CVSpec("pq", "cvpath", (), True, {"args": ["ct", "c1"], "frames": [[ct0 - 0.3, c10 - 0.05], [ct0, c10],
                                                                         [ct0 + 0.3, c10 + 0.05]], "lambda": 20.0}),
        CVSpec("cp", "combine", (), True, {"args": ["ps", "pq"], "coefficients": [1.0, 0.5], "powers": [2.0, 1.0]})]
    biases = [BiasSpec("h", "harmonic", ("ps", "pz", "pq", "cp"),
                       {"kappa": [50.0, 30.0, 100.0, 20.0], "at": [3.0, 0.2, 1.5, 9.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prm, pos0, box, cvs, biases, make


def test_cvpath_parity():
    prm, pos0, box, cvs, biases, make = _dhfr_cvpath()
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    cfg = legs[("molink", "mixed")][0].module_config
    print(f"\n  module CVs {len(cfg['cv_kind'])}, COMBINE rows {len(cfg['comb_cv'])}, comb_func {cfg['comb_func']}, "
          f"paths {len(cfg['cp_lambda'])} (frames {cfg['cp_nframes']})")
    assert cfg["comb_func"].count(3) == 3 and len(cfg["cp_lambda"]) == 3
    rng = np.random.default_rng(47)
    frames = [pos0 + rng.normal(0, 0.03, pos0.shape) for _ in range(12)]
    names = ["ps", "pz", "pq", "cp", "tor"]
    s_np = _compare(legs, frames, names, legs[("torch", "double")][0], box, tag="DHFR cvpath")
    for i, n in enumerate(names[:4]):
        assert np.ptp(s_np[:, i]) > 1e-3, n


def test_cvpath_finite_difference():
    prm, pos0, box, cvs, biases, make = _dhfr_cvpath()
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    pa, ctx = legs[("molink", "double")]
    atoms = [a.index for a in prm.topology.atoms() if a.residue.index in (10, 41, 70) and a.element.symbol != "H"][:6]
    e0, f0 = _eval(ctx, pos0)
    h, worst, scale = 1e-4, 0.0, 0.0
    for a in atoms:
        for k in range(3):
            xp, xm = pos0.copy(), pos0.copy()
            xp[a, k] += h
            xm[a, k] -= h
            fd = -(_eval(ctx, xp)[0] - _eval(ctx, xm)[0]) / (2 * h)
            worst = max(worst, abs(fd - f0[a, k]))
            scale = max(scale, abs(f0[a, k]))
    bound = 50 * abs(e0) * np.finfo(np.float32).eps / h + 1e-3 * scale   # as test_molink_cvgraph 2.
    print(f"\n  FD on {len(atoms)} atoms: max |F_fd - F| {worst:.2e} (bound {bound:.2e}), max |F| {scale:.2e}, E {e0:.3f}")
    assert scale > 1.0 and worst <= bound


# GOOD: CVs 0, 1 distances, 2 = combine(0, 1), 3 = combine(2, 0); make CV 3 a path over (0, 2) instead
PATH = dict(GOOD, comb_cv=[2, 2, 3], comb_arg=[0, 1, 0], comb_coef=[1.0, 1.0, 1.0], comb_off=[0.0] * 3,
            comb_pow=[1.0, 2.0, 0.0], comb_period=[0.0] * 3, comb_func=[0, 0, 3],
            cp_lambda=[2.0], cp_comp=[0], cp_nargs=[2], cp_nframes=[2], cp_args=[0, 2], cp_coef=[1.0, 1.0],
            cp_period=[0.0, 0.0], cp_frames=[0.0, 0.0, 1.0, 1.0])


@pytest.mark.parametrize("change,reason", [
    ({"cp_nframes": [1], "cp_frames": [0.0, 0.0]}, "cp_nframes must be 2..64"),
    ({"cp_nargs": [9]}, "cp_nargs must be 1..8"),
    ({"cp_lambda": [0.0]}, "cp_lambda must be finite > 0"),
    ({"cp_comp": [2]}, "cp_comp must be 0 \\(s\\) or 1 \\(z\\)"),
    ({"cp_args": [0, 7]}, "cp_args must index CVs of the module"),
    ({"cp_frames": [0.0, 0.0, 1.0]}, "too short"),
    ({"cp_frames": [0.0, 0.0, 1.0, 1.0, 2.0]}, "more entries than the paths use"),
    ({"comb_pow": [1.0, 2.0, 1.0]}, "needs comb_pow = a CV-space path index"),
    ({"comb_func": [0, 0, 0]}, "has no COMBINE row \\(comb_func 3\\)"),
    ({"comb_arg": [0, 1, 1]}, "comb_arg of a CVPATH row must be its first argument"),
    ({"cp_args": [0, 3], "comb_arg": [0, 1, 0]}, "a COMBINE cannot use itself as an argument"),
])
def test_create_errors(change, reason):
    _module_context(PATH)                                 # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(PATH, **change))
