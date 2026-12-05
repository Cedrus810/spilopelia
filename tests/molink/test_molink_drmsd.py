"""CV kind drmsd (docs/design_drmsd.md, user "走起" 2026-11-26; module 0.8.20, pcv_fn 1 / pcv_sqrt):
DRMSD = sqrt((1/N) sum_k (r_k - d0_k)^2), squared -> the mean; gradient 0 where the mean is exactly 0.

  1. spec errors by reason (pairs, reference count / sign, squared type);
  2. TorchForce leg (CPU, double) vs the numpy reference: values, and autograd forces vs central finite differences of
     the numpy reference, on a periodic triclinic box with pairs across the boundary;
  3. DHFR (periodic): a 16 x 7 CA cross-group drmsd (the PTP1B G2 shape), a ~3,600-pair drmsd, a squared one, next to
     a distance and a coordination CV in the same module; harmonic bias. MOLINK mixed / double vs TorchForce double
     within 3x TorchForce's own mixed-vs-double difference + 1e3 eps (as test_molink_rmsd._compare); readout vs numpy;
  4. finite differences of the MOLINK double bias energy vs its forces (bound as test_molink_cvpath 2.);
  5. the mean exactly 0 (reference = the current distances): value 0 and zero forces on both legs, no NaN;
  6. module create errors by reason (pcv_fn / pcv_sqrt / d0 / cutoff / pair_share);
  7. runner: SegmentRunner with a harmonic bias on a drmsd CV, uninterrupted vs checkpoint + resume: bitwise.
Needs OM_ES_MOLINK_BUILD and the 0.8.20 module (OM_ES_MOLINK_MODULES or build/molink).
"""
import json
import os
import shutil

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import OUT
from test_molink_groups import _legs
from test_molink_pairs import BOX, _context, _system, _module_context as _pair_module_context
from test_molink_rmsd import _compare, _dhfr, _eval

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


# ---------------------------------------------------------------- 1. spec
@pytest.mark.parametrize("params,atoms,reason", [
    ({"reference": [0.5]}, [[0, 1], [2, 3]], "one finite reference distance > 0"),
    ({"reference": [0.5, -0.1]}, [[0, 1], [2, 3]], "one finite reference distance > 0"),
    ({}, [[0, 1]], "needs parameters\\['reference'\\]"),
    ({"reference": [0.5], "squared": 1}, [[0, 1]], "squared must be true or false"),
    ({"reference": [0.5], "r0": 0.3}, [[0, 1]], "unknown parameters"),
    ({"reference": [0.5, 0.6]}, [[0, 1], [1, 0]], "unique unordered pairs"),
    ({"reference": [0.5]}, [[0, 1, 2]], "explicit two-atom pairs"),
])
def test_spec_errors(params, atoms, reason):
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import CVSpec
    with pytest.raises(ValueError, match=reason):
        resolve([CVSpec("dr", "drmsd", atoms, True, params)], None, 10)


# ---------------------------------------------------------------- 2. TorchForce leg vs numpy (CPU, double)
def test_torch_vs_numpy_fd():
    import torch
    from om_sampling.backends.torch.cvset import CVSet
    from om_sampling.cv import reference as cref
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import CVSpec
    rng = np.random.default_rng(11)
    n = 12
    pos = rng.uniform(-0.5, 3.5, (n, 3))
    pairs = [(0, 5), (1, 7), (2, 11), (3, 4), (6, 9), (8, 10)]
    ref = list(rng.uniform(0.3, 1.5, len(pairs)))
    cvs = resolve([CVSpec("dr", "drmsd", pairs, True, {"reference": ref}),
                   CVSpec("dq", "drmsd", pairs[:4], True, {"reference": ref[:4], "squared": True})], None, n)
    m = CVSet(cvs, [12.0] * n, True).double()
    x = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(BOX, dtype=torch.float64)
    s = m(x, b)
    v = cref.evaluate(cvs, pos, BOX, [12.0] * n)
    assert abs(s[0].item() - v["dr"]) <= 1e-12 and abs(s[1].item() - v["dq"]) <= 1e-12
    worst = 0.0
    for k, name in enumerate(("dr", "dq")):
        g = torch.autograd.grad(s[k], x, retain_graph=True)[0].numpy()
        h = 1e-6
        for a in range(n):
            for d in range(3):
                xp, xm = pos.copy(), pos.copy()
                xp[a, d] += h
                xm[a, d] -= h
                fd = (cref.evaluate(cvs, xp, BOX, [12.0] * n)[name] - cref.evaluate(cvs, xm, BOX, [12.0] * n)[name]) / (2 * h)
                worst = max(worst, abs(fd - g[a, d]))
    print(f"\n  torch vs numpy: dr {v['dr']:.6f}, dq {v['dq']:.6f}; autograd vs FD max {worst:.1e}")
    assert worst <= 1e-7


# ---------------------------------------------------------------- 3. / 4. DHFR parity and FD
def _dhfr_drmsd():
    from om_sampling.cv.pairs import drmsd_cv
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    ca = lambda lo, hi: [a.index for a in atoms if lo <= a.residue.index < hi and a.name == "CA"]
    rng = np.random.default_rng(23)
    ref = pos0 + rng.normal(0, 0.05, pos0.shape)                      # a reference near the start
    ga, gb = ca(40, 56), ca(100, 107)                                  # 16 x 7, the PTP1B G2 shape
    big_a, big_b = ca(0, 60), ca(100, 160)
    heavy = lambda lo, hi: tuple(a.index for a in atoms if lo <= a.residue.index < hi and a.element.symbol != "H")
    cvs = [drmsd_cv("drs", ga, gb, ref[ga], ref[gb]),
           drmsd_cv("drb", big_a, big_b, ref[big_a], ref[big_b]),
           drmsd_cv("drq", ga, gb, ref[ga], ref[gb], squared=True),
           CVSpec("d1", "distance", (ga[0], gb[-1]), True, {}),
           CVSpec("co", "coordination", (heavy(70, 71), heavy(72, 73)), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("drs", "drb", "drq", "d1", "co"),
                       {"kappa": [4000.0, 3000.0, 2e5, 300.0, 5.0], "at": [0.02, 0.03, 0.0005, 1.0, 2.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prm, pos0, box, cvs, biases, make


def test_parity_with_torchforce():
    prm, pos0, box, cvs, biases, make = _dhfr_drmsd()
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    cfg = legs[("molink", "mixed")][0].module_config
    print(f"\n  module: pair CVs {len(cfg['pcv_cv'])}, pairs {len(cfg['pair_i'])}, pcv_fn {cfg['pcv_fn']}, "
          f"pcv_sqrt {cfg['pcv_sqrt']}, pair_share {'pair_share' in cfg}")
    assert cfg["pcv_fn"].count(1) == 3 and cfg["pcv_sqrt"].count(1) == 2 and "pair_share" not in cfg
    rng = np.random.default_rng(29)
    frames = [pos0 + rng.normal(0, 0.03, pos0.shape) for _ in range(10)]
    names = ["drs", "drb", "drq", "d1", "co"]
    s_np = _compare(legs, frames, names, legs[("torch", "double")][0], box, tag="DHFR drmsd")
    assert np.ptp(s_np[:, 0]) > 1e-4 and np.ptp(s_np[:, 1]) > 1e-4


def test_finite_difference():
    prm, pos0, box, cvs, biases, make = _dhfr_drmsd()
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    pa, ctx = legs[("molink", "double")]
    atoms = [cvs[0].atoms[0][0], cvs[0].atoms[-1][1], cvs[1].atoms[5][0], cvs[1].atoms[-3][1]]
    pos = pos0 + np.random.default_rng(31).normal(0, 0.02, pos0.shape)
    e0, f0 = _eval(ctx, pos)
    h, worst, scale = 1e-4, 0.0, 0.0
    for a in atoms:
        for k in range(3):
            xp, xm = pos.copy(), pos.copy()
            xp[a, k] += h
            xm[a, k] -= h
            fd = -(_eval(ctx, xp)[0] - _eval(ctx, xm)[0]) / (2 * h)
            worst = max(worst, abs(fd - f0[a, k]))
            scale = max(scale, abs(f0[a, k]))
    bound = 50 * abs(e0) * np.finfo(np.float32).eps / h + 1e-3 * scale   # as test_molink_cvpath 2.
    print(f"\n  FD on {len(atoms)} atoms: max |F_fd - F| {worst:.2e} (bound {bound:.2e}), max |F| {scale:.2e}, E {e0:.3f}")
    assert scale > 1.0 and worst <= bound


# ---------------------------------------------------------------- 5. mean exactly 0
def test_zero_mean():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec
    pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.5]])
    pairs = [(0, 1), (2, 3)]
    d0 = [float(np.linalg.norm(pos[j] - pos[i])) for i, j in pairs]   # float32-exact positions: r - d0 == 0 on GPU?
    cvs = [CVSpec("dr", "drmsd", pairs, False, {"reference": d0})]
    biases = [BiasSpec("h", "harmonic", ("dr",), {"kappa": [100.0], "at": [0.2]})]
    out = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        s = mm.System()
        for _ in range(4):
            s.addParticle(12.0)
        kw = {"cuda_graphs": False} if leg == "torch" else {}
        pa = cls(cvs, biases, s, None, force_group=1, readout_device="cpu", **kw)
        ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
        e, f = _eval(ctx, pos)
        out[leg] = (e, f, pa.cv_values(ctx)[0])
        print(f"\n  {leg}: value {out[leg][2]:.3e}, E {e:.6f}, max |F| {np.abs(f).max():.3e}")
        assert np.isfinite(e) and np.all(np.isfinite(f))
        assert out[leg][2] == 0.0 and np.abs(f).max() == 0.0
        assert abs(e - 0.5 * 100.0 * 0.2 ** 2) <= 1e-12


# ---------------------------------------------------------------- 6. module create errors
GOOD = {"cv_kind": [7], "cv_atoms": [-1, -1, -1, -1], "cv_pbc": [0], "term_cv": [0], "term_kind": [0],
        "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0], "term_period": [0.0], "term_kappa": [0],
        "term_at": [1], "pair_i": [0, 1], "pair_j": [1, 2], "pair_cv": [0, 0], "pair_w": [0.5, 0.6],
        "pcv_cv": [0], "pcv_r0": [1.0], "pcv_nn": [2], "pcv_cut_start": [0.0], "pcv_cut_end": [0.0],
        "pcv_fn": [1], "pcv_sqrt": [1]}


@pytest.mark.parametrize("change,reason", [
    ({"pcv_fn": [2]}, "pcv_fn must be 0 \\(switch\\) or 1 \\(drmsd\\)"),
    ({"pcv_fn": [0]}, "pcv_sqrt must be 0 or 1, and 1 only with pcv_fn 1"),
    ({"pcv_sqrt": [2]}, "pcv_sqrt must be 0 or 1"),
    ({"pair_w": [0.5, 0.0]}, "drmsd reference distance \\(pair_w\\) must be > 0"),
    ({"pcv_cut_start": [0.1], "pcv_cut_end": [0.5]}, "pcv_fn 1 takes no cutoff"),
    ({"pair_share": [1]}, "pair_share cannot be used with a drmsd pair CV"),
    ({"pcv_fn": [1, 0]}, "pcv_fn / pcv_sqrt must hold one entry per pair CV"),
])
def test_create_errors(change, reason):
    _pair_module_context(GOOD)                   # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _pair_module_context(dict(GOOD, **change))


# ---------------------------------------------------------------- 7. runner resume
def test_runner_resume_bitwise():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import SegmentRunner
    from om_sampling.spec import config_from_dict
    rng = np.random.default_rng(41)
    start = rng.uniform(-1.0, 4.0, (40, 3))
    pairs = [[a, b] for a in range(0, 8) for b in range(20, 25)]
    ref = [float(np.linalg.norm(start[b] - start[a])) + 0.1 for a, b in pairs]
    cvs = [{"name": "dr", "kind": "drmsd", "atoms": pairs, "reference": ref},
           {"name": "d01", "kind": "distance", "atoms": [0, 1]}]
    b = {"name": "us", "kind": "harmonic", "cvs": ["dr", "d01"], "kappa": [500.0, 400.0], "at": [0.05, 0.6]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})

    def run(d, steps, fresh):
        system = _system(True)
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261126)
        ctx = _context(system, "mixed", True, integ)
        if fresh:
            ctx.setPositions(start * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        SegmentRunner(ctx, pa, 25, d, run_id="drmsd", checkpoint_every=4, config=cfg).run(steps)
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))

    base = os.path.join(OUT, "molink_drmsd")
    shutil.rmtree(base, ignore_errors=True)
    a, b_ = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_, va = run(a, 600, True)
    run(b_, 300, True)
    pb, vb = run(b_, 600, False)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b_, "colvar.dat")).read()
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  runner: max |dpos| {np.abs(pa_ - pb).max():.1e}, |dvel| {np.abs(va - vb).max():.1e}, colvar identical "
          f"{ca == cb}; dr {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(pa_, pb) and np.array_equal(va, vb) and ca == cb
