"""MetaD grid semantics vs PLUMED METAD (GRID_*), no GPU, no torch.

A synthetic CV time series (a wrapped random walk of two torsion-like CVs, sampled every PACE steps) is fed to
  * our Sidecar method (sidecar/methods/metad.py, MetaDMethod.on_sample), and
  * `plumed driver --noatoms` with READ + METAD, same SIGMA/HEIGHT/PACE/BIASFACTOR/TEMP/GRID_* (diagnostics.metad_replay).
Compared: hill centres, deposited heights, V(s_k) and dV/ds(s_k) at every sample (PLUMED's COLVAR `bias` and
DUMPDERIVATIVES, evaluated before the hill of step k is added).

Centres: PLUMED stores every periodic value through Value::applyPeriodicity (min + difference(min, x), Tools::pbc
with its +100 offset); the Sidecar applies the same operation to the sample (review P3, 2026-10-16), and %.17g round
trips doubles exactly, so the centres must be identical bit for bit (measured: 0 of 1596 differ). Before the port of
applyPeriodicity they differed by up to 2 pi * ulp(100) = 8.9e-14 rad.

Tolerance (global rule §8): both sides add the same truncated Gaussians in the same order; they can differ by the
rounding of each kernel evaluation (exp may differ by an ulp between numpy and libm) and of the accumulation. With M
hills, h0 the largest height and Vmax the largest bias:
  |dV_node| <= M * eps * (10 * h0 + Vmax)      (about 10 flops per kernel term, M additions)
  |dV(s)|   <= 2^d * 4 * |dV_node|_max         (the spline combines 2^d corners with weights |C| <= ~2, and the
                                                 derivative ratio yy is affected the same way)
  |dh / h|  <= |dV(s)| / (kB T (gamma - 1)) + 4 eps  (WT exponent; + %.17g round trip and the gamma rescale)
  dV/ds: the spline derivative is sum_corners grid * D_j * prod C, |D_j| <= 1.5 / dx + |yy| and grid * yy = -dder, so
  |d(dV/ds)| <= 2^d * 4 * M * eps * ((10 h0 + Vmax) * 1.5 / dx_min + 10 h0 / sigma_min + Gmax)
This is a rounding bound, not a fitted number; a real defect (wrong cutoff, stretch, sigma convention, wrap, spline,
kB, a hill one sample late) is >= 1e-6 relative.
"""


import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import metad_replay
from om_sampling.sidecar.methods.metad import KB_PLUMED, MetaDMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.plumed]
PACE, DT = 500, 0.002
TOL_CENTRE = 0.0  # identical operations on identical doubles (module docstring)


def rounding_bound(n_hills, h0, vmax, d, biasfactor):
    """(bound on |dV(s)| in kJ/mol, bound on the relative height difference); see the module docstring."""
    tol_v = 2 ** d * 4 * n_hills * EPS64 * (10 * h0 + vmax)
    tol_h = (tol_v / (KB_PLUMED * 300.0 * (biasfactor - 1.0)) if biasfactor else 0.0) + 4 * EPS64
    return tol_v, tol_h


def _config(biasfactor, d=2, nbin=(60, 50), sigma=(0.35, 0.3)):
    cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]}, {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}][:d]
    b = {"name": "mtd", "kind": "metad", "cvs": [c["name"] for c in cvs], "sigma": list(sigma[:d]), "height": 1.2,
         "pace": PACE, "grid_min": ["-pi"] * d, "grid_max": ["pi"] * d, "grid_bin": list(nbin[:d]), "temperature": 300.0}
    if biasfactor is not None:
        b["biasfactor"] = biasfactor
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "metad"}})


def _walk(n, d, seed):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0.0, 0.25, size=(n, d)), axis=0) + rng.uniform(-math.pi, math.pi, size=d)
    return (x + math.pi) % (2 * math.pi) - math.pi  # (-pi, pi]


@pytest.mark.parametrize("d,biasfactor,wide", [(1, 8.0, False), (2, 6.0, False), (2, None, False), (1, 8.0, True)])
def test_hills_match_plumed(d, biasfactor, wide):
    """wide: sigma 1.2 on a 12-bin grid, so a hill's support (2 * 9 + 1 points) wraps onto itself and PLUMED adds
    some grid points twice; the port must do the same."""
    cfg = _config(biasfactor, d, nbin=(12,), sigma=(1.2,)) if wide else _config(biasfactor, d)
    cv = _walk(400, d, seed=11 + d)
    _compare_with_plumed(cfg, cv, [2 * math.pi] * d, f"replay_d{d}_bf{biasfactor}{'_wide' if wide else ''}")


# non-periodic grids (docs/design_nonperiodic_tables.md §6 V2): PLUMED keeps nbin + 1 nodes from GRID_MIN to GRID_MAX
# and clips a hill's support at the grid edges (tools/Grid.cpp:279-283, 78-83); the Sidecar port has these branches
NP_MIN, NP_MAX, NP_BIN, NP_SIGMA = (0.2, 0.3), (1.4, 1.0), (48, 35), (0.08, 0.06)


def _config_np(biasfactor, d):
    cvs = [{"name": "d1", "kind": "distance", "atoms": [0, 1]}, {"name": "d2", "kind": "distance", "atoms": [2, 3]}][:d]
    b = {"name": "mtd", "kind": "metad", "cvs": [c["name"] for c in cvs], "sigma": list(NP_SIGMA[:d]), "height": 1.2,
         "pace": PACE, "grid_min": list(NP_MIN[:d]), "grid_max": list(NP_MAX[:d]), "grid_bin": list(NP_BIN[:d]),
         "temperature": 300.0}
    if biasfactor is not None:
        b["biasfactor"] = biasfactor
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "metad"}})


def _walk_np(n, d, seed):
    """Random walk reflected into [GRID_MIN, GRID_MAX] (every sample inside the grid, as PLUMED requires), with steps
    large enough that many hills sit within one support of an edge."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(NP_MIN[:d]), np.array(NP_MAX[:d])
    x = np.empty((n, d))
    x[0] = lo + rng.uniform(0, 1, d) * (hi - lo)
    for k in range(1, n):
        y = x[k - 1] + rng.normal(0.0, 0.12, d)
        y = np.where(y < lo, 2 * lo - y, y)
        y = np.where(y > hi, 2 * hi - y, y)
        x[k] = np.clip(y, lo, hi)
    return x


@pytest.mark.parametrize("d,biasfactor", [(1, 8.0), (2, 6.0), (2, None)])
def test_hills_match_plumed_nonperiodic(d, biasfactor):
    from om_sampling.sidecar.methods.metad import SUPPORT
    cfg = _config_np(biasfactor, d)
    cv = _walk_np(400, d, seed=21 + d)
    near = [np.mean((cv[:, i] - NP_MIN[i] < SUPPORT * NP_SIGMA[i]) | (NP_MAX[i] - cv[:, i] < SUPPORT * NP_SIGMA[i]))
            for i in range(d)]
    print(f"\nnon-periodic d={d}: fraction of samples whose support is clipped by an edge, per axis: "
          + ", ".join(f"{f:.2f}" for f in near))
    assert min(near) > 0.05, "the edge clipping must actually be exercised"
    _compare_with_plumed(cfg, cv, [0.0] * d, f"replay_np_d{d}_bf{biasfactor}")


def test_nonperiodic_negative_control():
    """The non-periodic comparison must detect an axis treated as periodic (support wrapped instead of clipped): the
    same samples on a grid built with periodic=True change V(s_k) near the edges by far more than the rounding bound."""
    from om_sampling.sidecar.methods.metad import PlumedGrid
    d = 1
    cfg = _config_np(8.0, d)
    cv = _walk_np(200, d, seed=7)
    p = cfg.biases[0].parameters
    m = MetaDMethod(cfg, {})
    for k in range(len(cv)):
        m.on_sample({"step": k * PACE, "sim_time_ps": 0.0, "cv": list(cv[k]), "update": True, "initial": k == 0})
    wrong = PlumedGrid(p["grid_min"], p["grid_max"], p["grid_bin"], [True])
    for _, _, c, h, _w in m.hills:
        wrong.add_hill(c, p["sigma"], h)
    xs = np.linspace(NP_MIN[0], NP_MAX[0] - 1e-9, 97)
    diff = max(abs(m.grid.get_value([x]) - wrong.get_value([x])) for x in xs)
    tol_v, _ = rounding_bound(len(m.hills), 1.2, float(np.abs(m.grid.value).max()), d, 8.0)
    print(f"\n  negative control (periodic axis on a non-periodic CV): max |dV| {diff:.2e} kJ/mol (bound {tol_v:.1e})")
    assert diff > 100 * tol_v


NP_INTERVAL = (0.35, 1.2)


def _config_interval(biasfactor, interval=NP_INTERVAL):
    cfg = _config_np(biasfactor, 1)
    d = cfg.to_dict()
    d["biases"][0]["interval"] = list(interval) if interval is not None else None
    return config_from_dict(d)


@pytest.mark.parametrize("biasfactor", [8.0, None])
def test_interval_matches_plumed(biasfactor):
    """PLUMED METAD INTERVAL (design N2, §6 V3) on a 1D non-periodic grid: samples inside and outside [lo, hi]; hills
    whose support crosses a limit update the whole grid (MetaD::getGaussianSupport). Same bounds as above."""
    from om_sampling.sidecar.methods.metad import SUPPORT
    cfg = _config_interval(biasfactor)
    cv = _walk_np(400, 1, seed=31)
    lo, hi = NP_INTERVAL
    out = np.mean((cv[:, 0] < lo) | (cv[:, 0] > hi))
    cross = np.mean((cv[:, 0] + SUPPORT * NP_SIGMA[0] > hi) | (cv[:, 0] - SUPPORT * NP_SIGMA[0] < lo))
    print(f"\ninterval {NP_INTERVAL}: samples outside {out:.2f}, hills updating the whole grid {cross:.2f}")
    assert out > 0.05 and cross > out
    _compare_with_plumed(cfg, cv, [0.0], f"replay_interval_bf{biasfactor}")


def test_interval_negative_control():
    """Without INTERVAL the same hills give a different bias outside [lo, hi] (far beyond the rounding bound), so the
    INTERVAL comparison has power. With it, every grid node outside [lo, hi] holds the value at the limit with
    derivative 0, so PLUMED's spline is constant in cells whose two nodes are both outside; the cell next to a limit
    is not flat (its inner node keeps its derivative) -- that is PLUMED's grid, and the MD clamp differs there
    (contract §5)."""
    cv = _walk_np(200, 1, seed=8)
    grids = {}
    for tag, iv in (("with", NP_INTERVAL), ("without", None)):
        m = MetaDMethod(_config_interval(8.0, iv), {})
        for k in range(len(cv)):
            m.on_sample({"step": k * PACE, "sim_time_ps": 0.0, "cv": list(cv[k]), "update": True, "initial": k == 0})
        grids[tag] = m
    lo, hi = NP_INTERVAL
    xs = np.concatenate([np.linspace(NP_MIN[0], lo, 20, endpoint=False), np.linspace(hi, NP_MAX[0] - 1e-9, 20)[1:]])
    diff = max(abs(grids["with"].grid.get_value([x]) - grids["without"].grid.get_value([x])) for x in xs)
    tol_v, _ = rounding_bound(len(grids["with"].hills), 1.2, float(np.abs(grids["with"].grid.value).max()), 1, 8.0)
    g = grids["with"].grid
    dx = float(g.dx[0])
    far_lo, far_hi = xs[xs < lo - dx], xs[xs > hi + dx]
    flat_lo = max(abs(g.get_value([x]) - g.get_value([lo])) for x in far_lo)
    flat_hi = max(abs(g.get_value([x]) - g.get_value([hi])) for x in far_hi)
    near = max(abs(g.get_value([x]) - g.get_value([lo])) for x in np.linspace(lo - dx, lo, 7)[1:-1])
    print(f"\n  negative control (no INTERVAL): max |dV| outside {diff:.2e} kJ/mol (bound {tol_v:.1e}); with INTERVAL, "
          f"V - V(limit) more than one cell outside: {flat_lo:.1e} / {flat_hi:.1e}; in the cell next to lo: {near:.1e}")
    assert diff > 100 * tol_v
    assert len(far_lo) and len(far_hi) and flat_lo <= tol_v and flat_hi <= tol_v


def test_interval_validation():
    from om_sampling.spec import config_from_dict as cfd
    with pytest.raises(ValueError, match="only for one CV"):
        d = _config_np(None, 2).to_dict()
        d["biases"][0]["interval"] = [0.4, 0.9]
        cfd(d)
    with pytest.raises(ValueError, match="grid_min <= lo < hi <= grid_max"):
        _config_interval(None, (0.1, 1.0))
    with pytest.raises(ValueError, match="periodic"):
        d = _config(None, 1).to_dict()
        d["biases"][0]["interval"] = [-1.0, 1.0]
        MetaDMethod(cfd(d), {})


def test_outside_grid_is_a_typed_error():
    """A CV outside a non-periodic grid raises CVOutsideGridError (the Sidecar maps it to ERROR CV_OUTSIDE_GRID, the
    MD's readout check raises it before sending); the edge itself is inside, as in PLUMED (getIndices)."""
    from om_sampling.sidecar.methods.metad import CVOutsideGridError
    m = MetaDMethod(_config_np(8.0, 1), {})
    m.on_sample({"step": 0, "sim_time_ps": 0.0, "cv": [0.5], "update": True, "initial": True})
    for x in (NP_MIN[0], NP_MAX[0]):
        m.on_sample({"step": PACE, "sim_time_ps": 0.0, "cv": [x], "update": True, "initial": False})
    for x in (NP_MIN[0] - 1e-9, NP_MAX[0] + 1.0):
        with pytest.raises(CVOutsideGridError):
            m.on_sample({"step": 2 * PACE, "sim_time_ps": 0.0, "cv": [x], "update": True, "initial": False})
    assert len(m.hills) == 2  # the failing samples deposited nothing


def test_multiwalker_rounds_nonperiodic_match_plumed():
    """3 walkers on the 2D non-periodic grid, WALKERS_MPI rounds vs PLUMED (same bounds as the periodic case)."""
    from om_sampling.diagnostics.plumed_driver import metad_replay_multi
    nw, n, d = 3, 120, 2
    cfg = _config_np(6.0, d)
    bias = cfg.biases[0]
    cvs = [_walk_np(n, d, seed=200 + w) for w in range(nw)]
    steps = [k * PACE for k in range(n)]
    times = [s * DT for s in steps]
    m = MetaDMethod(cfg, {})
    for k in range(n):
        m.on_round([{"step": steps[k], "sim_time_ps": times[k], "cv": list(cvs[w][k]), "update": True,
                     "initial": k == 0, "walker_id": w} for w in range(nw)], rescale=True)
    ours = np.array([[t] + list(c) + list(bias.parameters["sigma"]) + [h] for _, t, c, h, _w in m.hills])
    pl = metad_replay_multi(os.path.join(OUT, "metad", "replay_multi_np"), steps, times, cvs, list(bias.cvs),
                            [0.0] * d, bias, PACE, DT)
    H = pl["hills"]
    assert len(H) == len(ours) == nw * (n - 1)
    dc = np.abs(H[:, 1:1 + d] - ours[:, 1:1 + d]).max()
    h_rel = (np.abs(H[:, -1] - ours[:, -1]) / ours[:, -1]).max()
    vmax = float(max(max(np.abs(b).max() for b in pl["bias"]), 1.0))
    _, tol_h = rounding_bound(len(ours), 1.2, vmax, d, 6.0)
    print(f"\n  {nw} walkers x {n - 1} rounds, non-periodic: centres max |d| {dc:.1e}, heights max rel d {h_rel:.1e} "
          f"(bound {tol_h:.1e})")
    assert dc == 0.0 and h_rel <= tol_h


def _compare_with_plumed(cfg, cv, periods, tag):
    """Feed cv (n, d) to MetaDMethod and to PLUMED METAD (diagnostics.metad_replay); compare hills, V and dV/ds at
    every sample against the rounding bounds of the module docstring."""
    bias = cfg.biases[0]
    p = bias.parameters
    biasfactor = p.get("biasfactor")
    n, d = cv.shape
    steps = [k * PACE for k in range(n)]
    times = [s * DT for s in steps]
    m = MetaDMethod(cfg, {})
    v_ours, g_ours = [], []
    for k in range(n):
        v, g = m.grid.get_value_and_derivatives(list(cv[k]))  # before the hill of step k, like PLUMED's bias at k
        v_ours.append(v)
        g_ours.append(g)
        m.on_sample({"step": steps[k], "sim_time_ps": times[k], "cv": list(cv[k]), "update": True, "initial": k == 0})
    ours = np.array([[t] + list(c) + list(p["sigma"]) + [h] for _, t, c, h, _w in m.hills])
    pl = metad_replay(os.path.join(OUT, "metad", tag), steps, times, cv, list(bias.cvs), periods, bias, PACE, DT)
    H = pl["hills"]
    print(f"\n{tag}: {len(ours)} hills (ours), {len(H)} (PLUMED)")
    assert len(H) == len(ours) == n - 1, "PLUMED deposits at every PACE except the first step"
    dc = np.abs(H[:, 1:1 + d] - ours[:, 1:1 + d]).max()
    dt = np.abs(H[:, 0] - ours[:, 0]).max()
    ds = np.abs(H[:, 1 + d:1 + 2 * d] - ours[:, 1 + d:1 + 2 * d]).max()
    h_rel = np.abs(H[:, -1] - ours[:, -1]) / ours[:, -1]
    v_pl = pl["bias"]
    vmax = float(max(np.max(np.abs(v_pl)), 1.0))
    tol_v, tol_h = rounding_bound(len(ours), 1.2, vmax, d, biasfactor)
    dv = np.abs(np.array(v_ours) - v_pl).max()
    dg = np.abs(np.array(g_ours) - pl["dbias"]).max()
    gmax = float(max(np.abs(pl["dbias"]).max(), 1.0))
    print(f"  centres max|d| {dc:.1e} rad (bound {TOL_CENTRE:.1e}), times {dt:.1e}, sigma {ds:.1e}")
    print(f"  V(s_k): max|d| {dv:.2e} kJ/mol (Vmax {vmax:.1f}; rounding bound {tol_v:.1e})")
    dx_min = min((hi - lo) / nb for lo, hi, nb in zip(p["grid_min"], p["grid_max"], p["grid_bin"]))
    tol_g = 2 ** d * 4 * len(ours) * EPS64 * ((10 * 1.2 + vmax) * 1.5 / dx_min + 10 * 1.2 / min(p["sigma"]) + gmax)
    print(f"  dV/ds (bias force on the CVs): max|d| {dg:.2e} kJ/mol/rad (max |dV/ds| {gmax:.1f}; rounding bound {tol_g:.1e})")
    assert dg <= tol_g
    print(f"  heights: max rel d {h_rel.max():.2e} (bound {tol_h:.1e}); h range {ours[:, -1].min():.4f}..{ours[:, -1].max():.4f}")
    assert dc <= TOL_CENTRE and ds == 0.0
    assert dt <= 1e-12 * max(times)
    assert dv <= tol_v
    assert h_rel.max() <= tol_h
    if biasfactor:  # the WT heights must actually decay, otherwise the height comparison has no power
        assert ours[:, -1].min() < 0.5 * ours[:, -1].max()


def test_negative_controls():
    """The comparison above must be able to fail: a wrong kB (OpenMM's R instead of PLUMED's), no stretch, and hills
    centred one sample late (hill k at the CV of sample k - 1) each change the heights by more than 100x the rounding
    bound."""
    import om_sampling.sidecar.methods.metad as M
    cfg = _config(6.0, 2)
    n = 200
    cv = _walk(n, 2, seed=5)

    def run(late=False, **patch):
        saved = {k: getattr(M, k) for k in patch}
        try:
            for k, v in patch.items():
                setattr(M, k, v)
            m = M.MetaDMethod(cfg, {})
            for k in range(n):
                x = cv[max(k - 1, 0)] if late else cv[k]
                m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(x), "update": True,
                             "initial": k == 0})
            return np.array([r[3] for r in m.hills])
        finally:
            for k, v in saved.items():
                setattr(M, k, v)

    ref = run()
    _, tol_h = rounding_bound(len(ref), 1.2, 40.0, 2, 6.0)  # Vmax 40 kJ/mol is above every run here
    kb = run(KB_PLUMED=0.00831446261815324)   # OpenMM / CODATA 2018 R in kJ/mol/K
    nostretch = run(STRETCH_A=1.0, STRETCH_B=0.0)
    late = run(late=True)
    for name, alt in (("kB", kb), ("no stretch", nostretch), ("centre one sample late", late)):
        rel = np.abs(alt - ref).max() / ref.max()
        print(f"  negative control {name}: max rel height change {rel:.2e} (detection bound {tol_h:.1e})")
        assert rel > 100 * tol_h


@pytest.mark.parametrize("d", [1, 3])
def test_openmm_table_layout(d):
    """table_values() in an OpenMM Continuous{1,3}DFunction (Reference platform, double) returns the grid value at
    every node: x-fastest order and periodic duplicates (2D is checked on the ala2 run, test_metad_runner check 3).
    Bound: the spline evaluated exactly at a node reduces to the node value up to a handful of roundings of terms
    bounded by ~10 Vmax: 1e3 eps Vmax. A wrong axis order or a missing duplicate is O(Vmax)."""
    import openmm as mm
    import openmm.unit as u
    from om_sampling.spec import config_from_dict
    names = ["phi", "psi", "omg"][:d]
    nbin = [16, 12, 10][:d]
    cfg = config_from_dict({
        "cvs": [{"name": n, "kind": "torsion", "atoms": [i, i + 1, i + 2, i + 3]} for i, n in enumerate(names)],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": names, "sigma": [0.6] * d, "height": 1.2, "pace": PACE,
                    "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi"] * d, "grid_max": ["pi"] * d,
                    "grid_bin": nbin}]})
    m = MetaDMethod(cfg, {})
    cv = _walk(30, d, seed=40 + d)
    for k in range(30):
        m.on_sample({"step": k * PACE, "sim_time_ps": 0.0, "cv": list(cv[k]), "update": True, "initial": k == 0})
    vals, sh = m.grid.table_values(), m.grid.table_shape()
    sys_ = mm.System()
    sys_.addParticle(1.0)
    cvf = mm.CustomCVForce(f"t({','.join('c' + str(i) for i in range(d))})")
    for i, e in enumerate("xyz"[:d]):
        f = mm.CustomExternalForce(e)
        f.addParticle(0, [])
        cvf.addCollectiveVariable(f"c{i}", f)
    lim = [-math.pi, math.pi] * d
    tab = mm.Continuous1DFunction(vals, *lim, True) if d == 1 else mm.Continuous3DFunction(*sh, vals, *lim, True)
    cvf.addTabulatedFunction("t", tab)
    sys_.addForce(cvf)
    ctx = mm.Context(sys_, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    worst = 0.0
    for flat in range(len(m.grid.value)):
        idx, k = [], flat
        for i in range(d):
            idx.append(k % m.grid.nbin[i])
            k //= m.grid.nbin[i]
        x = [m.grid.axes[i][idx[i]] for i in range(d)] + [0.0] * (3 - d)
        ctx.setPositions([mm.Vec3(*x)])
        e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        worst = max(worst, abs(e - m.grid.value[flat]))
    vmax = float(np.abs(m.grid.value).max())
    print(f"\n  {d}D OpenMM table at {len(m.grid.value)} nodes vs grid: max |d| {worst:.1e} kJ/mol (Vmax {vmax:.2f}, "
          f"bound {1e3 * EPS64 * vmax:.1e})")
    assert vmax > 1.0 and worst <= 1e3 * EPS64 * vmax


@pytest.mark.parametrize("biasfactor", [6.0, None])
def test_multiwalker_rounds_match_plumed_walkers_mpi(biasfactor):
    """3 walkers, rounds as in PLUMED METAD WALKERS_MPI (MetaDMethod.on_round with the height round trip), vs
    `mpirun -np 3 plumed driver --multi 3` with WALKERS_MPI. Same bounds as the single-walker test, with M = all hills.
    Negative control: without the round (each walker's height computed after the previous walker's hill of the same
    step) the heights move far beyond the bound."""
    from om_sampling.diagnostics.plumed_driver import metad_replay_multi
    nw, n, d = 3, 150, 2
    cfg = _config(biasfactor, d)
    bias = cfg.biases[0]
    cvs = [_walk(n, d, seed=100 + w) for w in range(nw)]
    steps = [k * PACE for k in range(n)]
    times = [s * DT for s in steps]

    def run(rounds=True):
        m = MetaDMethod(cfg, {})
        for k in range(n):
            smp = [{"step": steps[k], "sim_time_ps": times[k], "cv": list(cvs[w][k]), "update": True,
                    "initial": k == 0, "walker_id": w} for w in range(nw)]
            if rounds:
                m.on_round(smp, rescale=True)
            else:
                for x in smp:
                    m.on_round([x], rescale=True)
        return m
    m = run()
    ours = np.array([[t] + list(c) + list(bias.parameters["sigma"]) + [h] for _, t, c, h, _w in m.hills])
    assert [w for *_, w in m.hills] == list(range(nw)) * (n - 1)
    pl = metad_replay_multi(os.path.join(OUT, "metad", f"replay_multi_bf{biasfactor}"), steps, times, cvs,
                            list(bias.cvs), [2 * math.pi] * d, bias, PACE, DT)
    H = pl["hills"]
    assert len(H) == len(ours) == nw * (n - 1)
    dc = np.abs(H[:, 1:1 + d] - ours[:, 1:1 + d]).max()
    h_rel = (np.abs(H[:, -1] - ours[:, -1]) / ours[:, -1]).max()
    vmax = float(max(max(np.abs(b).max() for b in pl["bias"]), 1.0))
    _, tol_h = rounding_bound(len(ours), 1.2, vmax, d, biasfactor)
    alt = run(rounds=False)
    rel_alt = max(abs(a[3] - b[3]) / b[3] for a, b in zip(alt.hills, m.hills))
    print(f"\n  {nw} walkers x {n - 1} rounds, biasfactor {biasfactor}: centres max |d| {dc:.1e}, heights max rel d "
          f"{h_rel:.1e} (bound {tol_h:.1e}); negative control (no rounds): {rel_alt:.1e}")
    assert dc == 0.0 and h_rel <= tol_h
    if biasfactor:
        assert rel_alt > 100 * tol_h
