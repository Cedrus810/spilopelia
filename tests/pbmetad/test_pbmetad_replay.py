"""PB-V1 (docs/design_pbmetad.md §4): the Sidecar's PBMetaD (sidecar/methods/pbmetad.py) vs PLUMED 2.10 PBMETAD
(`plumed driver --noatoms`, diagnostics.pbmetad_replay), no GPU, no torch.

A synthetic CV time series (random walks; periodic CVs wrapped to (-pi, pi], non-periodic ones reflected inside their
grid), sampled every PACE steps, is fed to both. Compared per family: hill centres (identical: both apply
Value::applyPeriodicity to the same %.17g doubles), times, sigmas, deposited heights (softmax split of HEIGHT and the
WT factor with the family's own V_i); per sample: V_pb (PLUMED COLVAR pb.bias, PBMetaD::calculate before the hills of
that step) and dV_pb/ds_i (DUMPDERIVATIVES = softmax_i * dV_i/ds_i).

Tolerance (global rule §8), from tests/metad/test_metad_grid.py's rounding bound for one 1-D family with M hills,
h0 = HEIGHT and Vmax the largest family bias:
  dV_i  <= 2 * 4 * M * eps * (10 h0 + Vmax)                                    (tol_v1; d = 1)
  V_pb  = bmin - kT log(sum exp((bmin - V_i)/kT)/N): one min, N exps, N adds, a log: |dV_pb| <= tol_v1 + 16 eps (|V| + kT (1 + ln N))
  height_i = h0 * softmax_i * exp(-V_i/(kT(gamma-1))): |dh/h| <= 2 tol_v1 / kT + tol_v1 / (kT (gamma - 1)) + (8 N + 4) eps
  dV_pb/ds_i = softmax_i * dV_i/ds_i: |d| <= tol_g1 + Gmax * (2 tol_v1 / kT + 8 N eps), tol_g1 the 1-D derivative bound
A wrong combination (equal split instead of softmax, V_pb instead of the family's own V_i in the WT factor, a hill one
sample late, MetaD's stretched kernel instead of PBMetaD's plain truncated Gaussian) moves the heights by >> 100x the
bound (negative controls below).
"""
import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import pbmetad_replay
from om_sampling.sidecar.methods.metad import KB_PLUMED
from om_sampling.sidecar.methods.pbmetad import PBMetaDMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.plumed]
PACE, DT, T, H0 = 500, 0.002, 300.0, 1.2
KT = KB_PLUMED * T

# name, kind (periodic torsion / non-periodic distance), sigma, grid
_CVS = {
    "t1": ("torsion", [0, 1, 2, 3], 0.35, "-pi", "pi", 60),
    "t2": ("torsion", [1, 2, 3, 4], 0.30, "-pi", "pi", 50),
    "d1": ("distance", [0, 5], 0.05, 0.2, 1.4, 120),
    "d2": ("distance", [1, 6], 0.08, 0.3, 2.0, 85),
}


def _config(names, biasfactor):
    cvs = [{"name": n, "kind": _CVS[n][0], "atoms": _CVS[n][1]} for n in names]
    b = {"name": "pb", "kind": "pbmetad", "cvs": list(names), "sigma": [_CVS[n][2] for n in names], "height": H0,
         "pace": PACE, "temperature": T, "grid_min": [_CVS[n][3] for n in names],
         "grid_max": [_CVS[n][4] for n in names], "grid_bin": [_CVS[n][5] for n in names]}
    if biasfactor is not None:
        b["biasfactor"] = biasfactor
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "pbmetad"}})


def _walk(names, n, seed):
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(names)))
    for j, nm in enumerate(names):
        kind, _, sig, lo, hi, _ = _CVS[nm]
        if kind == "torsion":
            x = np.cumsum(rng.normal(0.0, 0.25, n)) + rng.uniform(-math.pi, math.pi)
            out[:, j] = (x + math.pi) % (2 * math.pi) - math.pi
        else:
            lo, hi = float(lo) + 2 * sig, float(hi) - 2 * sig
            x, path = rng.uniform(lo, hi), []
            for _ in range(n):
                x += rng.normal(0.0, 0.6 * sig)
                while x < lo or x > hi:  # reflect inside the grid
                    x = 2 * lo - x if x < lo else 2 * hi - x
                path.append(x)
            out[:, j] = path
    return out


def _run_ours(cfg, cv):
    m = PBMetaDMethod(cfg, {})
    vpb, grads = [], []
    for k in range(len(cv)):
        # V_pb and its CV derivatives before the hills of step k (PLUMED's calculate at k precedes update)
        cen = [m.grids[i].bring_back(0, float(cv[k, i])) for i in range(m.n)]
        vg = [m.grids[i].get_value_and_derivatives([cen[i]]) for i in range(m.n)]
        v = [x[0] for x in vg]
        bmin = min(v)
        w = [math.exp((-x + bmin) / m.kbt) for x in v]
        ene = sum(w)
        grads.append([w[i] / ene * vg[i][1][0] for i in range(m.n)])
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        vpb.append(m.last_v_pb)
        assert m.last_v_pb == m._v_pb(v)
    return m, np.array(vpb), np.array(grads)


@pytest.mark.parametrize("names,biasfactor", [(("t1", "t2"), 8.0), (("t1", "t2"), None), (("d1", "d2"), 6.0),
                                              (("t1", "d1", "t2", "d2"), 8.0), (("t1", "d1", "t2", "d2"), None)])
def test_pbmetad_matches_plumed(names, biasfactor):
    cfg = _config(names, biasfactor)
    bias = cfg.biases[0]
    p = bias.parameters
    n = 300
    cv = _walk(names, n, seed=len(names) * 10 + (biasfactor is None))
    steps = [k * PACE for k in range(n)]
    times = [s * DT for s in steps]
    m, vpb, grads = _run_ours(cfg, cv)
    periods = [2 * math.pi if _CVS[nm][0] == "torsion" else 0.0 for nm in names]
    tag = f"pbmetad_{'_'.join(names)}_{biasfactor}"
    pl = pbmetad_replay(os.path.join(OUT, "pbmetad", tag), steps, times, cv, list(names), periods, bias, PACE, DT)
    N = len(names)
    vmax = max(float(np.max(g.value)) if hasattr(g, "value") else 0.0 for g in m.grids)
    vmax = max(vmax, float(np.abs(pl["bias"]).max()), 1.0)
    dx_min = min((hi - lo) / nb for lo, hi, nb in zip(p["grid_min"], p["grid_max"], p["grid_bin"]))
    gmax = float(max(np.abs(pl["dbias"]).max(), 1.0))
    print(f"\n{tag}: {n} samples, Vmax {vmax:.2f} kJ/mol, max |dV_pb/ds| {gmax:.2f}")
    worst_h = 0.0
    for f in range(N):
        ours = np.array([[r[1], r[3][0], p["sigma"][f], r[4]] for r in m.hills if r[2] == f])
        H = pl["hills"][f]
        assert len(H) == len(ours) == n - 1, "one hill per family at every PACE except the first step"
        assert np.abs(H[:, 1] - ours[:, 1]).max() == 0.0, "centres must be identical"
        assert np.abs(H[:, 2] - ours[:, 2]).max() == 0.0
        assert np.abs(H[:, 0] - ours[:, 0]).max() <= 1e-12 * max(times)
        worst_h = max(worst_h, float((np.abs(H[:, 3] - ours[:, 3]) / ours[:, 3]).max()))
    M = n - 1
    tol_v1 = 2 * 4 * M * EPS64 * (10 * H0 + vmax)
    tol_vpb = tol_v1 + 16 * EPS64 * (vmax + KT * (1 + math.log(N)))
    tol_h = 2 * tol_v1 / KT + (tol_v1 / (KT * (biasfactor - 1.0)) if biasfactor else 0.0) + (8 * N + 4) * EPS64
    tol_g1 = 2 * 4 * M * EPS64 * ((10 * H0 + vmax) * 1.5 / dx_min + 10 * H0 / min(p["sigma"]) + gmax)
    tol_g = tol_g1 + gmax * (2 * tol_v1 / KT + 8 * N * EPS64)
    dv = float(np.abs(vpb - pl["bias"]).max())
    dg = float(np.abs(grads - pl["dbias"]).max())
    print(f"  heights max rel d {worst_h:.2e} (bound {tol_h:.1e}); V_pb max|d| {dv:.2e} kJ/mol (bound {tol_vpb:.1e}); "
          f"dV_pb/ds max|d| {dg:.2e} (bound {tol_g:.1e})")
    assert worst_h <= tol_h and dv <= tol_vpb and dg <= tol_g
    # the comparison must have power: the softmax split is not uniform and (WT) the heights decay
    hs = np.array([r[4] for r in m.hills])
    assert hs.max() > 1.5 * hs.min()


def test_negative_controls():
    """Equal split of HEIGHT instead of the softmax, the WT factor from V_pb instead of the family's own V_i, and hills
    one sample late each change the heights far beyond the rounding bound of the matching test."""
    names, biasfactor = ("t1", "d1", "t2", "d2"), 8.0
    cfg = _config(names, biasfactor)
    n = 200
    cv = _walk(names, n, seed=41)

    def run(mode=None):
        import om_sampling.sidecar.methods.metad as MD
        import om_sampling.sidecar.methods.pbmetad as PB
        saved = PB.NO_STRETCH
        if mode == "stretch":
            PB.NO_STRETCH = (MD.STRETCH_A, MD.STRETCH_B)
        try:
            return _run(mode)
        finally:
            PB.NO_STRETCH = saved

    def _run(mode):
        m = PBMetaDMethod(cfg, {})
        for k in range(n):
            x = cv[max(k - 1, 0)] if mode == "late" else cv[k]
            sample = {"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(x), "update": True, "initial": k == 0}
            if mode in ("equal", "wt_vpb") and k > 0:
                cen = [m.grids[i].bring_back(0, float(x[i])) for i in range(m.n)]
                v = [m.grids[i].get_value([cen[i]]) for i in range(m.n)]
                vp = m._v_pb(v)
                bmin = min(v)
                w = [math.exp((-a + bmin) / m.kbt) for a in v]
                for i in range(m.n):
                    split = 1.0 / m.n if mode == "equal" else w[i] / sum(w)
                    vv = v[i] if mode == "equal" else vp
                    h = H0 * split * math.exp(-vv / (m.kbt * (biasfactor - 1.0)))
                    m.grids[i].add_hill([cen[i]], [m.sigma[i]], h)
                    m.hills.append([k * PACE, k * PACE * DT, i, [cen[i]], h, 0])
                continue
            m.on_sample(sample)
        return np.array([r[4] for r in m.hills])

    ref = run()
    vmax = 60.0  # above every family bias in these runs
    tol_v1 = 2 * 4 * len(ref) * EPS64 * (10 * H0 + vmax)
    tol_h = 2 * tol_v1 / KT + tol_v1 / (KT * (biasfactor - 1.0)) + (8 * 4 + 4) * EPS64
    for mode in ("equal", "wt_vpb", "late", "stretch"):
        alt = run(mode)
        rel = float(np.abs(alt - ref).max() / ref.max())
        print(f"  negative control {mode}: max rel height change {rel:.2e} (bound {tol_h:.1e})")
        assert rel > 100 * tol_h
