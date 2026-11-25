"""kind trig on the MOLINK leg (docs/design_ptp1b_base.md §1, B1, T-V1; module 0.8.14 comb_func rows):

  1. DHFR (periodic): cos / sin of a backbone torsion (integer multiplier, offset putting x - x0 across +-pi), a sin of a
     combine with a coordination inside (non-integer multiplier), a combine of trigs; a harmonic bias on the trigs and
     the outer combine. TorchForce vs MOLINK mixed / double within 3x TorchForce's own mixed-vs-double difference +
     1e3 eps (as test_molink_cvgraph); readout vs numpy;
  2. finite differences of the MOLINK double bias energy vs its forces (bound as test_molink_cvgraph 2.);
  3. no trig row: module 0.8.14 vs 0.8.13 (experiments/2026-11-22_geombias/build_v2) on the nested-combine DHFR case of
     test_molink_cvgraph: energies and forces bitwise equal (configs without comb_func take the 0.8.13 path);
  4. create errors of comb_func by reason.
Needs OM_ES_MOLINK_BUILD and the 0.8.14 module (OM_ES_MOLINK_MODULES or build/molink).
"""
import os

import numpy as np
import openmm.app as app
import openmm.unit as u
import pytest

from test_molink_cvgraph import GOOD, _dhfr_nested
from test_molink_groups import _legs
from test_molink_rmsd import _compare, _context, _dhfr, _eval, _module_context

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OLD_0813 = os.path.join(ROOT, "experiments", "2026-11-22_geombias", "build_v2")


def _dhfr_trig():
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    res = lambda lo, hi, heavy=False: tuple(a.index for a in atoms if lo <= a.residue.index < hi
                                            and (not heavy or a.element.symbol != "H"))
    bb = lambda r: tuple(a.index for a in atoms if a.residue.index == r and a.name in ("N", "CA", "C"))
    cvs = [CVSpec("emb", "combine", (), True, {"args": ["ct", "st", "sc"], "coefficients": [1.0, 0.5, -0.4],
                                               "offsets": [0.2, 0.0, 0.0], "powers": [2.0, 1.0, 1.0]}),
           CVSpec("tor", "torsion", (bb(40), bb(41), bb(42), bb(43)), True, {}),
           CVSpec("dcom", "distance", (res(10, 11), res(60, 61)), True, {}),
           CVSpec("coord", "coordination", (res(70, 71, True), res(72, 73, True)), True, {"r0": 0.5, "nn": 6}),
           CVSpec("ct", "trig", (), True, {"args": ["tor"], "function": "cos", "offset": 3.0, "multiplier": 2}),
           CVSpec("st", "trig", (), True, {"args": ["tor"], "function": "sin", "coefficient": 1.5}),
           CVSpec("c1", "combine", (), True, {"args": ["dcom", "coord"], "coefficients": [1.5, 0.3],
                                              "offsets": [0.5, 0.0], "powers": [2.0, 1.0]}),
           CVSpec("sc", "trig", (), True, {"args": ["c1"], "function": "sin", "coefficient": 0.8, "offset": 0.1,
                                           "multiplier": 1.7})]
    biases = [BiasSpec("h", "harmonic", ("ct", "st", "sc", "emb"),
                       {"kappa": [40.0, 30.0, 25.0, 20.0], "at": [0.2, -0.3, 0.1, 0.5]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prm, pos0, box, cvs, biases, make


def test_trig_parity():
    prm, pos0, box, cvs, biases, make = _dhfr_trig()
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    cfg = legs[("molink", "mixed")][0].module_config
    print(f"\n  module CVs {len(cfg['cv_kind'])}, COMBINE rows {len(cfg['comb_cv'])}, comb_func {cfg['comb_func']}")
    assert sorted(cfg["comb_func"]) == [0, 0, 0, 0, 0, 1, 2, 2]
    rng = np.random.default_rng(41)
    frames = [pos0 + rng.normal(0, 0.03, pos0.shape) for _ in range(12)]
    names = ["emb", "tor", "ct", "st", "c1", "sc"]
    s_np = _compare(legs, frames, names, legs[("torch", "double")][0], box, tag="DHFR trig")
    for i, n in enumerate(names):
        if n != "tor":
            assert np.ptp(s_np[:, i]) > 0.01, n


def test_trig_finite_difference():
    prm, pos0, box, cvs, biases, make = _dhfr_trig()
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


@pytest.mark.skipif(not os.path.isfile(os.path.join(OLD_0813, "libost_geom_bias.so")), reason="0.8.13 build not present")
def test_no_trig_bitwise_vs_0813(monkeypatch):
    from om_sampling.runtime.molink_force import PathAMolink
    prm, pos0, box, cvs, biases, make = _dhfr_nested()
    rng = np.random.default_rng(43)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(6)]
    out = {}
    for tag, mod_dir in (("0.8.13", OLD_0813), ("new", None)):
        if mod_dir is not None:
            monkeypatch.setenv("OM_ES_MOLINK_MODULES", mod_dir)
        else:
            monkeypatch.undo()
        system = make()
        pa = PathAMolink(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu")
        assert "comb_func" not in pa.module_config
        ctx = _context(system, "mixed", True, box=box)
        ctx.setPositions(pos0 * u.nanometer)
        ctx.getState(getPositions=True)
        out[tag] = [_eval(ctx, x) for x in frames]
    same = all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(out["0.8.13"], out["new"]))
    print(f"\n  no trig row, nested combine, 6 DHFR frames: new == 0.8.13 bitwise: {same}")
    assert same


@pytest.mark.parametrize("change,reason", [
    ({"comb_func": [0, 0, 1]}, "comb_func must hold one entry per COMBINE row"),
    ({"comb_func": [0, 0, 4, 0]}, "comb_func must be 0 \\(power\\), 1 \\(cos\\), 2 \\(sin\\) or 3 \\(CVPATH\\)"),
    ({"comb_func": [0, 0.5, 0, 0]}, "comb_func must be 0 \\(power\\), 1 \\(cos\\), 2 \\(sin\\) or 3"),
    ({"comb_func": [0, 0, 3, 0]}, "a CVPATH row needs comb_pow = a CV-space path index"),
])
def test_create_errors(change, reason):
    _module_context(dict(GOOD, comb_func=[0, 0, 1, 2]))   # a valid comb_func creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(GOOD, **change))
