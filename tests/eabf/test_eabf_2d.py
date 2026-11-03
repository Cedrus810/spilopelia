"""B-V1 .. B-V4 (docs/design_abf_2d.md §5): eABF / CZAR on two CVs.

  B-V1 estimators (EABF2DMethod / DRRGridND) vs an independent numpy reference: per-sample bias force (FULLSAMPLES ramp),
       counts and sums of both grids, CZAR gradient (per-axis stencils: centre, one-sided ends, periodic, empty
       neighbours), PLUMED's address order (first CV fastest); negative controls (axes swapped, stencil direction).
  B-V2 GradientIntegrator: O(h^2) recovery of a smooth potential from its bin-centre gradient (non-periodic and
       periodic), a pure curl field gives U = 0 to rounding, zero field -> 0, 1D = the exact cumulative integral,
       same input -> same output bit for bit, the solve time.
  B-V3 forces (Reference): springs + 2D table (+ walls, clamp) vs analytic with a bilinear table (which OpenMM's
       bicubic spline reproduces exactly); periodic CVs: energy at the table nodes = node value + springs, forces vs
       central finite differences; lambda readouts.
  B-V4 runner (Reference, MullerBrown2D, CVs = the particle's x, y): strict Sidecar == the in-process lag-1 reference
       bitwise (lag 0 diverges); MD crash with a pending commit + resume == uninterrupted bitwise.
No PLUMED oracle (the local PLUMED has no DRR action, decisions A6 / B6).
"""
import json
import math
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "metad"))
from test_metad_nonperiodic import Crash, _final, _jsonl, _read  # noqa: E402
from test_eabf_runner import _local_runner, _outdir, _rows, N, STRIDE, TOTAL, CK, PACE  # noqa: E402

pytestmark = [pytest.mark.cpu]
KB = 0.0083144621
T = 300.0
GX, GY = (-0.8, 0.6, 28), (-0.3, 1.05, 27)     # MullerBrown2D (length 0.5 nm): both minima and the saddle region


def _cfg2(periodic=False, grids=(GX, GY), fullsamples=4.0, maxfactor=None, walls=None, cv_names=("x", "y")):
    from om_sampling.spec import config_from_dict
    if periodic:
        cvs = [{"name": "p", "kind": "torsion", "atoms": [0, 1, 2, 3]},
               {"name": "q", "kind": "torsion", "atoms": [1, 2, 3, 4]}]
        g = {"grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"], "grid_bin": [grids[0][2], grids[1][2]]}
    else:
        cvs = [{"name": cv_names[0], "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
               {"name": cv_names[1], "kind": "position", "atoms": [0], "pbc": False, "component": "y"}]
        g = {"grid_min": [grids[0][0], grids[1][0]], "grid_max": [grids[0][1], grids[1][1]],
             "grid_bin": [grids[0][2], grids[1][2]]}
    b = {"name": "ea", "kind": "eabf", "cvs": [c["name"] for c in cvs], "temperature": T, "pace": PACE,
         "fullsamples": fullsamples, **g, **(walls or {})}
    if maxfactor is not None:
        b["maxfactor"] = maxfactor
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "eabf", "update_stride": STRIDE}})


# ---------------------------------------------------------------- B-V1
def _series2(periodic, n, seed):
    rng = np.random.default_rng(seed)
    if periodic:
        lam = np.cumsum(rng.normal(0, 0.3, (n, 2)), axis=0) + [0.3, -1.0]          # drifts over several periods
        xi = np.mod(lam + rng.normal(0, 0.15, (n, 2)) + math.pi, 2 * math.pi) - math.pi
        # next to a bin edge and the domain end. Exactly on an edge the result is rounding-ambiguous: PLUMED's wrap
        # (mid + Tools::pbc) and np.mod round -pi + 7 (2 pi / 20) to different sides (diagnosed 2026-11-03, bins 6 / 7),
        # both valid; exact edges are checked in the non-periodic case
        lam[5] = [-math.pi + 2 * math.pi / 20 * 7 + 1e-9, math.pi]
    else:
        t = np.arange(n)
        lam = np.stack([-0.1 + 0.6 * np.sin(t / 53.0), 0.4 + 0.6 * np.cos(t / 41.0)], axis=1) \
            + rng.normal(0, 0.12, (n, 2))                                            # some outside the grid
        xi = lam + rng.normal(0, 0.05, (n, 2))
        lam[5], xi[6], lam[7] = [GX[0] + 0.05 * 3, GY[1]], [GX[1], GY[0]], [GX[1], GY[1]]  # edge, max, min
    return xi, lam


def reference2(cfg, xi, lam):
    """Independent implementation: vectorised binning with a bin index pair (i, j) and arrays [i, j]; np.mod wrapping;
    running factor; per-axis log-count stencils as array expressions on [i, j]."""
    p = cfg.biases[0].parameters
    lo, hi, nb = np.array(p["grid_min"]), np.array(p["grid_max"]), np.array(p["grid_bin"])
    periodic = cfg.cvs[0].period > 0
    w = (hi - lo) / nb
    kbt = KB * T
    kappa = np.array(p["kappa"]) if p.get("kappa") is not None else kbt / w ** 2
    fs = p.get("fullsamples", 500.0)
    mf = np.array(p["maxfactor"]) if p.get("maxfactor") is not None else np.ones(2)
    if periodic:
        spring = np.mod(xi - lam + math.pi, 2 * math.pi) - math.pi
        lam_b = np.mod(lam + math.pi, 2 * math.pi) - math.pi
    else:
        spring, lam_b = xi - lam, lam
    f = kappa * spring

    def bins(x):
        inside = np.all((x >= lo) & (x <= hi), axis=1)
        k = np.minimum(np.floor((x - lo) / w).astype(int), nb - 1)
        return np.where(inside[:, None], k, -1)

    kl, kx = bins(lam_b), bins(xi)
    cnt, acc = np.zeros(nb, int), np.zeros((nb[0], nb[1], 2))
    fb = np.zeros((len(xi), 2))
    for s in range(len(xi)):
        i, j = kl[s]
        if i < 0:
            continue
        cnt[i, j] += 1
        acc[i, j] += f[s]
        fac0 = float(np.clip(2 * cnt[i, j] / fs - 1, 0, mf[0]))
        fac1 = min(max(fac0, 0.0), mf[1])
        fb[s] = -np.array([fac0, fac1]) * acc[i, j] / cnt[i, j]
    zc, zf = np.zeros(nb, int), np.zeros((nb[0], nb[1], 2))
    ok = kx[:, 0] >= 0
    np.add.at(zc, (kx[ok, 0], kx[ok, 1]), 1)
    np.add.at(zf, (kx[ok, 0], kx[ok, 1]), f[ok])
    with np.errstate(divide="ignore"):
        lc = np.where(zc > 0, np.log(np.maximum(zc, 1)), np.nan)
    d = np.zeros((nb[0], nb[1], 2))
    for ax in range(2):
        L_ = np.moveaxis(lc, ax, 0)                      # derivative along axis 0 of L_
        n = L_.shape[0]
        D = np.zeros_like(L_)
        if periodic:
            nxt, prv = np.roll(L_, -1, axis=0), np.roll(L_, 1, axis=0)
            D = (nxt - prv) / (2 * w[ax])
        else:
            D[1:-1] = (L_[2:] - L_[:-2]) / (2 * w[ax])
            D[0] = (-L_[2] + 4 * L_[1] - 3 * L_[0]) / (2 * w[ax])
            D[-1] = (3 * L_[-1] - 4 * L_[-2] + L_[-3]) / (2 * w[ax])
        D = np.where(np.isfinite(D), D, 0.0)
        d[..., ax] = np.moveaxis(D, 0, ax)
    czar = np.where(zc[..., None] > 0, -zf / np.maximum(zc, 1)[..., None] - kbt * d, 0.0)
    return {"fb": fb, "cnt": cnt, "acc": acc, "zc": zc, "zf": zf, "czar": czar, "kappa": kappa,
            "fmax": float(np.abs(f).max())}


def _to_ij(flat, nb, comps=None):
    """PLUMED order (first axis fastest) -> array [i, j(, comp)]."""
    a = np.asarray(flat, dtype=np.float64)
    if comps is None:
        return a.reshape(nb[1], nb[0]).T
    return a.reshape(nb[1], nb[0], comps).transpose(1, 0, 2)


def _run2(cfg, xi, lam):
    from om_sampling.sidecar.methods.eabf import EABFMethod
    m = EABFMethod(cfg, {})
    fb = []
    for s in range(len(xi)):
        m.on_sample({"step": s, "cv": [float(xi[s, 0]), float(xi[s, 1])], "aux": {"lambda": [float(lam[s, 0]),
                     float(lam[s, 1])]}, "update": True, "initial": s == 0})
        fb.append(list(m.last_bias_force))
    return m, np.array(fb)


@pytest.mark.parametrize("periodic", [False, True])
def test_estimators_2d_match_reference(periodic):
    """Tolerance as A-V1 (tests/eabf/test_eabf_estimators.py): the sides differ only by rounding of the wrap
    (<= 2 pi ulp(100) = 8.9e-14) and of the sums: per bin |d sum| <= N (kappa 8.9e-14 + eps |f|max); counts identical."""
    grids = ((None, None, 20), (None, None, 18)) if periodic else (GX, GY)
    cfg = _cfg2(periodic, grids=grids, fullsamples=6.0, maxfactor=[1.0, 0.7])
    n = 4000
    xi, lam = _series2(periodic, n, seed=11 if periodic else 12)
    ref = reference2(cfg, xi, lam)
    m, fb = _run2(cfg, xi, lam)
    nb = cfg.biases[0].parameters["grid_bin"]
    tol = n * (float(np.max(ref["kappa"])) * 8.9e-14 + EPS64 * ref["fmax"])
    d_cnt = int(np.abs(_to_ij(m.abf.counts, nb) - ref["cnt"]).max()) + int(np.abs(_to_ij(m.czar.counts, nb) - ref["zc"]).max())
    d_acc = max(float(np.abs(_to_ij(m.abf.forces, nb, 2) - ref["acc"]).max()),
                float(np.abs(_to_ij(m.czar.forces, nb, 2) - ref["zf"]).max()))
    d_fb = float(np.abs(fb - ref["fb"]).max())
    d_czar = float(np.abs(_to_ij(np.array(m.czar_gradient()).ravel(), nb, 2) - ref["czar"]).max())
    print(f"\n  {'periodic' if periodic else 'non-periodic'} {nb[0]}x{nb[1]}: {n} samples, {int(ref['cnt'].sum())} in "
          f"the lambda grid, {int(ref['zc'].sum())} in the xi grid, lambda bins sampled {int((ref['cnt'] > 0).sum())}")
    print(f"  counts max |d| {d_cnt}; sums {d_acc:.1e}, per-sample bias force {d_fb:.1e}, CZAR gradient {d_czar:.1e} "
          f"(rounding bound {tol:.1e})")
    assert d_cnt == 0 and d_acc <= tol and d_fb <= tol and d_czar <= tol + KB * T * 1e-12
    assert np.any(ref["fb"] != 0) and np.any(np.all(ref["fb"] == 0, axis=1)), "the factor ramp must be exercised"
    assert np.any(2 * ref["cnt"] / 6.0 - 1 > 0.7), "the per-axis MAXFACTOR (0.7 on the second axis) must act"
    if not periodic:
        assert int(ref["cnt"].sum()) < n, "samples outside the grid must be exercised"


def test_estimators_2d_negative_controls():
    cfg = _cfg2(False, fullsamples=6.0)
    xi, lam = _series2(False, 4000, seed=12)
    m, _ = _run2(cfg, xi, lam)
    base = np.array(m.czar_gradient())
    swapped, _ = _run2(_cfg2(False, grids=(GY, GX), fullsamples=6.0), xi[:, ::-1], lam[:, ::-1])
    sw = _to_ij(np.array(swapped.czar_gradient()).ravel(), (GY[2], GX[2]), 2).transpose(1, 0, 2)[..., ::-1]
    d_sw = float(np.abs(sw.reshape(-1, 2) - _to_ij(base.ravel(), (GX[2], GY[2]), 2).reshape(-1, 2)).max())
    # the same data with the axes swapped and swapped back must agree (layout consistency) ...
    print(f"\n  axes swapped and swapped back: CZAR max |d| {d_sw:.1e}")
    assert d_sw < 1e-9
    # ... while reading the PLUMED-order grid as if the second axis were fastest is wrong
    wrong = np.array(m.czar_gradient()).reshape(GX[2], GY[2], 2)
    right = _to_ij(base.ravel(), (GX[2], GY[2]), 2)
    d_layout = float(np.abs(wrong - right).max())
    no_ld = -np.array(m.czar.forces).reshape(-1, 2) / np.maximum(np.array(m.czar.counts), 1)[:, None]
    d_ld = float(np.abs(no_ld - base).max())
    print(f"  negative controls: layout transposed {d_layout:.2e}, CZAR without -kT d ln rho {d_ld:.2e}")
    assert d_layout > 1e-3 and d_ld > 1e-3


def test_state_round_trip_2d():
    cfg = _cfg2(True, grids=((None, None, 20), (None, None, 18)))
    xi, lam = _series2(True, 600, seed=3)
    m, _ = _run2(cfg, xi[:400], lam[:400])
    from om_sampling.sidecar.methods.eabf import EABFMethod
    m2 = EABFMethod(cfg, {})
    m2.load(json.loads(json.dumps(m.state())))
    for s in range(400, 600):
        for mm_ in (m, m2):
            mm_.on_sample({"step": s, "cv": list(xi[s]), "aux": {"lambda": list(lam[s])}, "update": True,
                           "initial": False})
    assert m.state() == m2.state() and m.table_values() == m2.table_values()


def test_spec_2d():
    from om_sampling.spec import config_from_dict
    with pytest.raises(ValueError, match="one or two CVs"):
        config_from_dict({"cvs": [{"name": a, "kind": "distance", "atoms": [0, i + 1]} for i, a in enumerate("abc")],
                          "biases": [{"name": "e", "kind": "eabf", "cvs": ["a", "b", "c"], "grid_min": [0] * 3,
                                      "grid_max": [1] * 3, "grid_bin": [10] * 3, "temperature": 300, "pace": 10}]})
    with pytest.raises(ValueError, match="mix periodic"):
        from om_sampling.sidecar.methods.eabf import EABFMethod
        c = config_from_dict({"cvs": [{"name": "p", "kind": "torsion", "atoms": [0, 1, 2, 3]},
                                      {"name": "d", "kind": "distance", "atoms": [0, 1]}],
                              "biases": [{"name": "e", "kind": "eabf", "cvs": ["p", "d"], "grid_min": ["-pi", 0],
                                          "grid_max": ["pi", 1], "grid_bin": [10, 10], "temperature": 300,
                                          "pace": 10}]})
        EABFMethod(c, {})


# ---------------------------------------------------------------- B-V2
def _smooth(periodic):
    if periodic:
        U = lambda x, y: np.cos(x) + 0.5 * np.sin(2 * y) + 0.3 * np.cos(x - y)
        G = lambda x, y: (-np.sin(x) - 0.3 * np.sin(x - y), np.cos(2 * y) + 0.3 * np.sin(x - y))
        return U, G, (-math.pi, math.pi)
    U = lambda x, y: x ** 4 - x ** 2 + 0.5 * y ** 2 + 0.3 * x * y + 0.2 * np.sin(3 * y)
    G = lambda x, y: (4 * x ** 3 - 2 * x + 0.3 * y, y + 0.3 * x + 0.6 * np.cos(3 * y))
    return U, G, (-1.0, 1.0)


def _field(G, lo, hi, n):
    w = (hi - lo) / n
    c = lo + w * (np.arange(n) + 0.5)
    X, Y = np.meshgrid(c, c, indexing="ij")
    gx, gy = G(X, Y)
    return np.stack([gx.T.ravel(), gy.T.ravel()], axis=1), w       # PLUMED order


@pytest.mark.parametrize("periodic", [False, True])
def test_integrator_recovers_potential(periodic):
    """The bin-centre gradient of a smooth U, integrated, gives U at the nodes up to the discretisation error, which
    must fall ~4x per halving of h (second order). No absolute threshold: the order is the check."""
    import time
    from om_sampling.sidecar.methods.eabf import GradientIntegrator
    U, G, (lo, hi) = _smooth(periodic)
    errs = []
    for n in (16, 32, 64):
        b, w = _field(G, lo, hi, n)
        gi = GradientIntegrator([n, n], [w, w], [periodic, periodic])
        t0 = time.perf_counter()
        tab = np.array(gi.table(b))
        dt = time.perf_counter() - t0
        e = np.linspace(lo, hi, n + 1)
        EX, EY = np.meshgrid(e, e, indexing="ij")
        ref = U(EX, EY) - U(e[0], e[0])
        got = tab.reshape(n + 1, n + 1, order="F")
        errs.append(float(np.abs(got - ref).max()))
        print(f"\n  {'periodic' if periodic else 'non-periodic'} {n}x{n}: max |U - exact| {errs[-1]:.2e}; "
              f"one solve {dt * 1e3:.2f} ms", end="")
        if periodic:
            assert np.array_equal(got[0], got[-1]) and np.array_equal(got[:, 0], got[:, -1])
    r1, r2 = errs[0] / errs[1], errs[1] / errs[2]
    print(f"\n  error ratios per halving: {r1:.2f}, {r2:.2f} (second order: ~4)")
    assert 3.0 < r1 < 5.5 and 3.0 < r2 < 5.5


def test_integrator_curl_zero_1d_determinism():
    from om_sampling.sidecar.methods.eabf import GradientIntegrator
    n = 24
    lo, hi = -1.0, 1.0
    # pure curl (divergence-free, zero normal component on the boundary): b = (dpsi/dy, -dpsi/dx), psi = sin^2 sin^2
    psi_y = lambda x, y: np.sin(np.pi * (x + 1) / 2) ** 2 * np.pi * np.sin(np.pi * (y + 1) / 2) * np.cos(np.pi * (y + 1) / 2)
    psi_x = lambda x, y: psi_y(y, x)
    b, w = _field(lambda x, y: (psi_y(x, y), -psi_x(x, y)), lo, hi, n)
    gi = GradientIntegrator([n, n], [w, w], [False, False])
    tab = np.array(gi.table(b))
    # the discrete curl part is removed only up to the discretisation of the bin-centre field: compare with a
    # gradient field of the same magnitude
    U, G, _ = _smooth(False)
    bg, _ = _field(G, lo, hi, n)
    scale = np.abs(b).max() / np.abs(bg).max()
    tg = np.array(gi.table(bg * scale))
    print(f"\n  pure curl field (|b| <= {np.abs(b).max():.2f}): max |U| {np.abs(tab).max():.2e}; a gradient field of the "
          f"same size gives max |U| {np.abs(tg).max():.2f}")
    assert np.abs(tab).max() < 0.05 * np.abs(tg).max()
    assert np.array_equal(np.array(gi.table(np.zeros_like(b))), np.zeros(len(tab)))
    assert gi.table(bg) == gi.table(bg.copy())                       # bit for bit
    # 1D: the exact cumulative integral
    g1 = GradientIntegrator([n], [w], [False])
    b1 = np.random.default_rng(1).normal(size=(n, 1))
    t1 = np.array(g1.table(b1))
    ref1 = np.concatenate([[0.0], np.cumsum(b1[:, 0] * w)])
    print(f"  1D vs cumulative sum: max |d| {np.abs(t1 - ref1).max():.1e}")
    assert np.abs(t1 - ref1).max() < 1e3 * EPS64 * np.abs(ref1).max()


# ---------------------------------------------------------------- B-V3
def _system_mb():
    from om_sampling.models import MullerBrown2D
    return MullerBrown2D().create_system()


def _setup2(cfg, positions=True, xy0=(-0.28, 0.72), force_group=1, system=None):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF
    system = system or _system_mb()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    ea = PathBEABF(pa, cfg.biases[0], system, cuda_graphs=False, force_group=force_group)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261103)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(xy0[0], xy0[1], 0.0)] + ea.dummy_positions(list(xy0)))
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, ea, ctx


WALLS = {"lambda_lower_wall": [{"at": -0.7, "kappa": 300.0}, None],
         "lambda_upper_wall": [None, {"at": 0.95, "kappa": 200.0}]}


@pytest.mark.parametrize("walls", [None, WALLS])
def test_forces_2d_bilinear(walls):
    """Table U(l1, l2) = c1 l1 + c2 l2 + c3 l1 l2 at the nodes: OpenMM's bicubic spline reproduces a bilinear function
    exactly, so the bias energy / force are analytic everywhere (clamped outside the grid). c1 != c2 catches swapped
    axes or a transposed layout. Bound as A-V2: 1e3 eps of the largest energy / force."""
    cfg = _cfg2(False, walls=walls)
    pa, ea, ctx = _setup2(cfg)
    c1, c2, c3 = 7.0, -3.0, 11.0
    ex, ey = np.linspace(GX[0], GX[1], GX[2] + 1), np.linspace(GY[0], GY[1], GY[2] + 1)
    EX, EY = np.meshgrid(ex, ey, indexing="ij")
    ea.set_values(ctx, list((c1 * EX + c2 * EY + c3 * EX * EY).flatten(order="F")))
    k1, k2 = ea.kappa
    rng = np.random.default_rng(5)
    worst_e = worst_f = worst_lam = emax = fmax = 0.0
    for _ in range(300):
        x, y = rng.uniform(-1.0, 0.8), rng.uniform(-0.5, 1.3)
        l1, l2 = rng.uniform(-1.0, 0.8), rng.uniform(-0.5, 1.3)
        ctx.setPositions([mm.Vec3(x, y, 0.0)] + ea.dummy_positions([l1, l2]))
        st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        F = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        in1, in2 = GX[0] < l1 < GX[1], GY[0] < l2 < GY[1]
        L1, L2 = min(max(l1, GX[0]), GX[1]), min(max(l2, GY[0]), GY[1])
        e_ref = 0.5 * k1 * (x - l1) ** 2 + 0.5 * k2 * (y - l2) ** 2 + c1 * L1 + c2 * L2 + c3 * L1 * L2
        d1 = -k1 * (x - l1) + ((c1 + c3 * L2) if in1 else 0.0)
        d2 = -k2 * (y - l2) + ((c2 + c3 * L1) if in2 else 0.0)
        if walls:
            if l1 < -0.7:
                e_ref += 300.0 * (-0.7 - l1) ** 2
                d1 += -600.0 * (-0.7 - l1)
            if l2 > 0.95:
                e_ref += 200.0 * (l2 - 0.95) ** 2
                d2 += 400.0 * (l2 - 0.95)
        (a1, b1), (a2, b2) = ea.pairs
        f_ref = {(0, 0): -k1 * (x - l1), (0, 1): -k2 * (y - l2), (b1, 0): -d1, (a1, 0): d1, (b2, 0): -d2, (a2, 0): d2}
        worst_e = max(worst_e, abs(e - e_ref))
        worst_f = max(worst_f, max(abs(F[i, c] - v) for (i, c), v in f_ref.items()))
        worst_lam = max(worst_lam, max(abs(a - b) for a, b in zip(ea.aux_from_state(st), (l1, l2))))
        emax, fmax = max(emax, abs(e_ref)), max(fmax, max(abs(v) for v in f_ref.values()))
    tol_e, tol_f = 1e3 * EPS64 * emax, 1e3 * EPS64 * fmax
    print(f"\n  walls {bool(walls)}: kappa {k1:.1f}, {k2:.1f}; E max |d| {worst_e:.1e} (bound {tol_e:.1e}); "
          f"F max |d| {worst_f:.1e} (bound {tol_f:.1e}); lambda readout {worst_lam:.1e}")
    assert worst_e <= tol_e and worst_f <= tol_f and worst_lam <= 4e-15


def test_forces_2d_periodic_nodes_and_fd():
    """Periodic CVs (two torsions of a 5-particle chain, no other force): with lambda on table nodes the energy is the
    node value + springs (layout); forces vs central differences of the energy (chain rule, wrap)."""
    nb = (20, 18)
    cfg = _cfg2(True, grids=((None, None, nb[0]), (None, None, nb[1])))
    system = mm.System()
    for _ in range(5):
        system.addParticle(12.0)
    pa, ea, ctx = _setup2(cfg, positions=False, system=system)
    rng = np.random.default_rng(8)
    vals = rng.normal(0, 3, (nb[0], nb[1]))
    vals = np.concatenate([vals, vals[:1]], axis=0)
    vals = np.concatenate([vals, vals[:, :1]], axis=1)          # periodic closure
    ea.set_values(ctx, list(vals.flatten(order="F")))
    xyz = np.array([[0, 0, 0], [0.15, 0, 0], [0.2, 0.14, 0], [0.35, 0.16, 0.05], [0.4, 0.3, 0.1]], float)
    phi = pa.evaluate_cvs(np.vstack([xyz, np.zeros((4, 3))]), None)[:2]
    worst_node = 0.0
    k1, k2 = ea.kappa
    for _ in range(40):
        i, j = rng.integers(0, nb[0] + 1), rng.integers(0, nb[1] + 1)
        l1 = -math.pi + 2 * math.pi * i / nb[0] + 2 * math.pi * rng.integers(-1, 2)
        l2 = -math.pi + 2 * math.pi * j / nb[1]
        ctx.setPositions([mm.Vec3(*r) for r in xyz] + ea.dummy_positions([l1, l2]))
        e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        wrap = lambda d: (d + math.pi) % (2 * math.pi) - math.pi
        e_ref = vals[i, j] + 0.5 * k1 * wrap(phi[0] - l1) ** 2 + 0.5 * k2 * wrap(phi[1] - l2) ** 2
        worst_node = max(worst_node, abs(e - e_ref))
    # finite differences on every coordinate of the 5 atoms and the dummies' x
    l1, l2 = 0.37, -2.1
    pos = np.vstack([xyz, np.array([[v.x, v.y, v.z] for v in ea.dummy_positions([l1, l2])])])
    ctx.setPositions([mm.Vec3(*r) for r in pos])
    F = ctx.getState(getForces=True, groups={1}).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    h, worst_fd, fscale = 1e-5, 0.0, float(np.abs(F).max())
    for a in list(range(5)) + ea.dummies:
        for c in range(3 if a < 5 else 1):
            ep = []
            for s in (+1, -1):
                q = pos.copy()
                q[a, c] += s * h
                ctx.setPositions([mm.Vec3(*r) for r in q])
                ep.append(ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
            worst_fd = max(worst_fd, abs(-(ep[0] - ep[1]) / (2 * h) - F[a, c]))
    print(f"\n  periodic: energy at nodes vs node value + springs max |d| {worst_node:.1e}; forces vs central FD "
          f"(h 1e-5) max |d| {worst_fd:.1e} (|F| <= {fscale:.0f})")
    assert worst_node <= 1e3 * EPS64 * (np.abs(vals).max() + 50)
    assert worst_fd <= 1e-4 * fscale   # FD truncation h^2 F''' ~ 1e-10 relative, rounding eps E / h ~ 1e-9


# ---------------------------------------------------------------- B-V4
@pytest.fixture(scope="module")
def ref2():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg2(False)
    d = _outdir("S2d")
    pa, ea, ctx = _setup2(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S2d", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    return {"cfg": cfg, "dir": d, "pv": _final(ctx)}


def test_strict_equals_local_lag1_2d(ref2):
    cfg = ref2["cfg"]
    out = {}
    for lag in (1, 0):
        d = _outdir(f"L2d{lag}")
        pa, ea, ctx = _setup2(cfg)
        loc = _local_runner(ctx, pa, ea, cfg, d, lag)
        loc.run(TOTAL)
        out[lag] = (d, _final(ctx), loc.method)
    d1, pv1, m1 = out[1]
    rs, r1 = _rows(ref2["dir"]), _rows(d1)
    cols = [c for c in range(rs.shape[1]) if c != 2]
    dp = np.abs(ref2["pv"][0] - pv1[0]).max()
    same_rows = rs.shape == r1.shape and np.array_equal(rs[:, cols], r1[:, cols])
    st = json.load(open(os.path.join(ref2["dir"], "state.json")))["sidecar"]["state"]["lanes"]["method"]["method"]
    same_state = st == json.loads(json.dumps(m1.state()))
    vers = [json.loads(l) for l in open(os.path.join(ref2["dir"], "bias_versions.jsonl"))]
    print(f"\n  2D strict Sidecar vs local lag 1: max |dpos| {dp:.1e} (incl. dummies), colvar rows identical {same_rows}, "
          f"state identical {same_state} ({st['n_samples']} samples, {sum(1 for c in st['abf']['counts'] if c)} lambda "
          f"bins sampled); {len(vers) - 1} table commits; x {rs[:, 3].min():.3f}..{rs[:, 3].max():.3f}, "
          f"y {rs[:, 4].min():.3f}..{rs[:, 4].max():.3f}")
    assert dp == 0 and same_rows and same_state
    assert len(vers) > 3, "the table must actually change during the run"
    first_commit = vers[1]["step"]
    r0 = _rows(out[0][0])
    diff = np.any(rs[:, 3:] != r0[:, 3:], axis=1)
    first = int(rs[np.argmax(diff), 0]) if diff.any() else None
    print(f"  negative control, local lag 0: first colvar difference at step {first} (first commit at {first_commit})")
    assert first == first_commit - 1 + N


def test_md_crash_resume_2d(ref2):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = ref2["cfg"]
    d = _outdir("S2d_mdcrash")
    pa, ea, ctx = _setup2(cfg)
    crash_at = 175

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == crash_at:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, d, run_id="S2d", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    st = json.load(open(os.path.join(d, "state.json")))
    assert st["step"] == 150 and st["sidecar"]["lag_pending"]["update"]
    del ctx, pa, ea
    pa, ea, ctx = _setup2(cfg, positions=False)
    SidecarRunner(ctx, pa, N, d, run_id="ignored", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    pv = _final(ctx)
    dp, dv = np.abs(ref2["pv"][0] - pv[0]).max(), np.abs(ref2["pv"][1] - pv[1]).max()
    same_colvar = _read(ref2["dir"], "colvar.dat") == _read(d, "colvar.dat")
    same_versions = [(r["version"], r["step"]) for r in _jsonl(os.path.join(ref2["dir"], "bias_versions.jsonl"))] == \
        [(r["version"], r["step"]) for r in _jsonl(os.path.join(d, "bias_versions.jsonl"))]
    print(f"\n  2D MD crash + resume: max |dpos| {dp:.1e}, |dvel| {dv:.1e}, colvar identical {same_colvar}, "
          f"versions identical {same_versions}")
    assert dp == 0 and dv == 0 and same_colvar and same_versions


def test_czar_fes_2d_common_mask():
    """czar_fes_2d (2026-11-04): min_count has no default; a list of replicas is integrated over one common mask (bins
    with >= min_count samples in every replica), so every replica's FES is defined on the same nodes; one method alone
    gives the same as before for that method."""
    from om_sampling.sidecar.methods.eabf import czar_fes_2d
    cfg = _cfg2(False)
    ms = [_run2(cfg, *_series2(False, 3000, seed=s))[0] for s in (21, 22)]
    with pytest.raises(TypeError):
        czar_fes_2d(ms[0])
    one, _ = czar_fes_2d(ms[0], 3)
    both, grids = czar_fes_2d(ms, 3)
    fin = [np.isfinite(b) for b in both]
    common = np.all([np.array(m.czar.counts) >= 3 for m in ms], axis=0)
    own = np.array(ms[0].czar.counts) >= 3
    print(f"\n  bins >= 3 samples: replica 0 {int(own.sum())}, common {int(common.sum())}; finite nodes: alone "
          f"{int(np.isfinite(one).sum())}, in the list {int(fin[0].sum())} (same for both: {np.array_equal(fin[0], fin[1])})")
    assert both.shape == (2, GX[2] + 1, GY[2] + 1) and np.array_equal(fin[0], fin[1])
    assert common.sum() < own.sum() and fin[0].sum() < np.isfinite(one).sum()
    with pytest.raises(ValueError, match="same grid"):
        czar_fes_2d([ms[0], _run2(_cfg2(False, grids=(GX, (-0.3, 1.05, 20))), *_series2(False, 50, 1))[0]], 3)
