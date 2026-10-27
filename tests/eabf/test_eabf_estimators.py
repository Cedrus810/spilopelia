"""A-V1 (docs/design_abf.md §4): the eABF / CZAR estimators of sidecar/methods/eabf.py vs an independent numpy
reference. No MD, no torch. (No PLUMED oracle: the local PLUMED has no DRR action, decision A6.)

The reference is written differently from the port: vectorised binning (np.floor / np.bincount), periodic wrapping with
np.mod instead of Tools::pbc, the FULLSAMPLES factor from a running count, the CZAR log-derivative stencils as array
expressions, the table as a cumulative sum. Series: (xi, lambda) random walks, lambda drifting over several periods for
a periodic CV (exercises bring-back), values exactly on bin edges and on max, values outside a non-periodic grid.

Tolerance (global rule §8): the two sides differ only by rounding of the wrap (np.mod vs the +100 offset of
Tools::pbc: |d spring| <= 2 pi ulp(100) = 8.9e-14) and of the sums (N additions of terms <= kappa |d|): per bin
|d sum| <= N (kappa 8.9e-14 + eps kappa |d|max); counts identical. A wrong sign, bin, factor or stencil is O(1)
(negative controls below).
"""


import math

import numpy as np
import pytest

from conftest import EPS64
from om_sampling.sidecar.methods.eabf import EABFMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.cpu]
KB = 0.0083144621
T = 300.0


def _cfg(periodic, nbin=24, fullsamples=6.0, maxfactor=1.0, kappa=None):
    if periodic:
        cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]}]
        grid = {"grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [nbin]}
    else:
        cvs = [{"name": "d", "kind": "distance", "atoms": [0, 1]}]
        grid = {"grid_min": [0.2], "grid_max": [1.4], "grid_bin": [nbin]}
    b = {"name": "ea", "kind": "eabf", "cvs": [cvs[0]["name"]], "temperature": T, "pace": 50,
         "fullsamples": fullsamples, "maxfactor": maxfactor, **grid}
    if kappa is not None:
        b["kappa"] = kappa
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "eabf"}})


def _series(periodic, n, seed):
    rng = np.random.default_rng(seed)
    if periodic:
        lam = np.cumsum(rng.normal(0, 0.35, n)) + 0.3            # drifts over several periods
        xi = np.mod(lam + rng.normal(0, 0.15, n) + math.pi, 2 * math.pi) - math.pi
        lam[5], xi[6] = -math.pi + 2 * math.pi / 24 * 7, math.pi  # a bin edge, the domain end
    else:
        lam = 0.8 + 0.5 * np.sin(np.arange(n) / 37.0) + rng.normal(0, 0.25, n)  # some outside [0.2, 1.4]
        xi = lam + rng.normal(0, 0.1, n)
        lam[5], xi[6], lam[7], xi[8] = 0.2 + 0.05 * 4, 1.4, 1.4, 0.2  # bin edge, max, max, min
    return xi, lam


def reference(cfg, xi, lam):
    """Independent implementation (see module docstring). Returns per-sample bias force, final grids, CZAR gradient
    and the table."""
    p = cfg.biases[0].parameters
    lo, hi, nb = p["grid_min"][0], p["grid_max"][0], p["grid_bin"][0]
    periodic = cfg.cvs[0].period > 0
    w = (hi - lo) / nb
    kbt = KB * T
    kappa = p.get("kappa", kbt / w ** 2)
    fs, mf = p.get("fullsamples", 500.0), p.get("maxfactor", 1.0)
    if periodic:
        spring = np.mod(xi - lam + math.pi, 2 * math.pi) - math.pi
        lam_b = np.mod(lam + math.pi, 2 * math.pi) - math.pi
    else:
        spring, lam_b = xi - lam, lam
    f = kappa * spring

    def bins(x):
        inside = (x >= lo) & (x <= hi)
        k = np.minimum(np.floor((x - lo) / w).astype(int), nb - 1)
        return np.where(inside, k, -1)

    kl, kx = bins(lam_b), bins(xi)
    cnt, acc = np.zeros(nb, int), np.zeros(nb)
    fb = np.zeros(len(xi))
    for i in range(len(xi)):                                   # running quantities (the factor uses the new count)
        k = kl[i]
        if k < 0:
            continue
        cnt[k] += 1
        acc[k] += f[i]
        fb[i] = -np.clip(2 * cnt[k] / fs - 1, 0, mf) * acc[k] / cnt[k]
    zc = np.bincount(kx[kx >= 0], minlength=nb)
    zf = np.bincount(kx[kx >= 0], weights=f[kx >= 0], minlength=nb)
    with np.errstate(divide="ignore"):
        lc = np.where(zc > 0, np.log(np.maximum(zc, 1)), np.nan)
    d = np.zeros(nb)
    for k in range(nb):
        if periodic:
            a, b = lc[(k + 1) % nb], lc[(k - 1) % nb]
            d[k] = (a - b) / (2 * w) if np.isfinite(a) and np.isfinite(b) else 0.0
        elif k == 0:
            v = lc[[0, 1, 2]]
            d[k] = (-v[2] + 4 * v[1] - 3 * v[0]) / (2 * w) if np.all(np.isfinite(v)) else 0.0
        elif k == nb - 1:
            v = lc[[nb - 3, nb - 2, nb - 1]]
            d[k] = (3 * v[2] - 4 * v[1] + v[0]) / (2 * w) if np.all(np.isfinite(v)) else 0.0
        else:
            a, b = lc[k + 1], lc[k - 1]
            d[k] = (a - b) / (2 * w) if np.isfinite(a) and np.isfinite(b) else 0.0
    czar = np.where(zc > 0, -zf / np.maximum(zc, 1) - kbt * d, 0.0)
    slope = np.where(cnt > 0, np.clip(2 * cnt / fs - 1, 0, mf) * acc / np.maximum(cnt, 1), 0.0)
    if periodic:
        slope = slope - slope.mean()
    table = np.concatenate([[0.0], np.cumsum(slope * w)])
    if periodic:
        table[-1] = 0.0
    return {"fb": fb, "cnt": cnt, "acc": acc, "zc": zc, "zf": zf, "czar": czar, "table": table, "kappa": kappa,
            "fmax": float(np.abs(f).max())}


def run_port(cfg, xi, lam):
    m = EABFMethod(cfg, {})
    fb = []
    for i in range(len(xi)):
        m.on_sample({"step": i, "cv": [float(xi[i])], "aux": {"lambda": [float(lam[i])]}, "update": True,
                     "initial": i == 0})
        fb.append(m.last_bias_force)
    return m, np.array(fb)


@pytest.mark.parametrize("periodic", [True, False])
def test_estimators_match_reference(periodic):
    cfg = _cfg(periodic)
    n = 3000
    xi, lam = _series(periodic, n, seed=7 if periodic else 8)
    ref = reference(cfg, xi, lam)
    m, fb = run_port(cfg, xi, lam)
    tol_sum = n * (ref["kappa"] * 8.9e-14 + EPS64 * ref["fmax"])
    tol_f = tol_sum                                   # a bias force is a sum / count times a factor <= 1
    d_cnt = int(np.abs(np.array(m.abf.counts) - ref["cnt"]).max()) + int(np.abs(np.array(m.czar.counts) - ref["zc"]).max())
    d_acc = max(float(np.abs(np.array(m.abf.forces) - ref["acc"]).max()), float(np.abs(np.array(m.czar.forces) - ref["zf"]).max()))
    d_fb = float(np.abs(fb - ref["fb"]).max())
    d_czar = float(np.abs(np.array(m.czar_gradient()) - ref["czar"]).max())
    d_tab = float(np.abs(np.array(m.table_values()) - ref["table"]).max())
    outside = int(np.sum(ref["cnt"])) < n
    print(f"\n  {'periodic' if periodic else 'non-periodic'}: {n} samples, {int(ref['cnt'].sum())} in the lambda grid, "
          f"{int(ref['zc'].sum())} in the xi grid; bins with factor 1: {int(np.sum(2 * ref['cnt'] / 6.0 - 1 >= 1))}/24")
    print(f"  counts max |d| {d_cnt}; sums {d_acc:.1e}, per-sample bias force {d_fb:.1e}, CZAR gradient {d_czar:.1e}, "
          f"table {d_tab:.1e} (rounding bound {tol_sum:.1e}; kappa {ref['kappa']:.1f})")
    assert d_cnt == 0 and d_acc <= tol_sum and d_fb <= tol_f
    assert d_czar <= tol_sum + KB * T * 1e-12 and d_tab <= tol_sum * 24 * 0.3
    if not periodic:
        assert outside, "samples outside the grid must be exercised"
    assert np.any(ref["fb"] != 0) and np.any(ref["fb"] == 0), "the factor ramp must be exercised"


def test_negative_controls():
    """Each plausible defect moves the result by much more than the rounding bound."""
    cfg = _cfg(False)
    xi, lam = _series(False, 3000, seed=8)
    m, _ = run_port(cfg, xi, lam)
    base_czar, base_tab = np.array(m.czar_gradient()), np.array(m.table_values())
    class BinnedByXi(EABFMethod):  # the ABF sample binned at xi instead of lambda
        def on_sample(self, sample):
            xi_, lam_ = float(sample["cv"][0]), float(sample["aux"]["lambda"][0])
            fm = self.kappa * self.axis.difference(lam_, xi_)
            self.abf.store_getbias(xi_, fm, self.fullsamples, self.maxfactor)
            self.czar.store(xi_, fm)

    m2 = BinnedByXi(cfg, {})
    for i in range(len(xi)):
        m2.on_sample({"step": i, "cv": [float(xi[i])], "aux": {"lambda": [float(lam[i])]}, "update": True,
                      "initial": False})
    controls = {
        "spring sign flipped": run_port(cfg, lam, xi)[0],                       # stores kappa (lambda - xi)
        "ABF binned by xi": m2,
    }
    for name, mm_ in controls.items():
        dt = float(np.abs(np.array(mm_.table_values()) - base_tab).max())
        dc = float(np.abs(np.array(mm_.czar_gradient()) - base_czar).max())
        print(f"  negative control {name}: table max |d| {dt:.2e}, CZAR gradient max |d| {dc:.2e}")
        assert max(dt, dc) > 1e-3

    # the FULLSAMPLES ramp acts on the bias force during the run (at the end every bin here is full, factor 1)
    _, fb = run_port(cfg, xi, lam)
    _, fb_noramp = run_port(_cfg(False, fullsamples=1e-9), xi, lam)
    dr = float(np.abs(fb_noramp - fb).max())
    print(f"  negative control no FULLSAMPLES ramp: per-sample bias force max |d| {dr:.2e}")
    assert dr > 1e-3

    # CZAR stencil: drop the -kT dln(rho)/dxi term
    no_ld = -np.array(m.czar.forces) / np.maximum(np.array(m.czar.counts), 1)
    dl = float(np.abs(no_ld - base_czar).max())
    print(f"  negative control CZAR without the -kT d ln rho term: max |d| {dl:.2e}")
    assert dl > 1e-3


def test_state_round_trip():
    cfg = _cfg(True)
    xi, lam = _series(True, 500, seed=3)
    m, _ = run_port(cfg, xi[:300], lam[:300])
    m2 = EABFMethod(cfg, {})
    import json
    m2.load(json.loads(json.dumps(m.state())))
    for i in range(300, 500):
        for mm_ in (m, m2):
            mm_.on_sample({"step": i, "cv": [float(xi[i])], "aux": {"lambda": [float(lam[i])]}, "update": True,
                           "initial": False})
    assert m.state() == m2.state() and m.table_values() == m2.table_values()


def test_spec_validation():
    # two CVs are allowed since 2026-11-03 (docs/design_abf_2d.md, B1; tests/eabf/test_eabf_2d.py); three are refused
    with pytest.raises(ValueError, match="one or two CVs"):
        config_from_dict({"cvs": [{"name": "a", "kind": "distance", "atoms": [0, 1]},
                                  {"name": "b", "kind": "distance", "atoms": [0, 2]},
                                  {"name": "c", "kind": "distance", "atoms": [0, 3]}],
                          "biases": [{"name": "e", "kind": "eabf", "cvs": ["a", "b", "c"], "grid_min": [0, 0, 0],
                                      "grid_max": [1, 1, 1], "grid_bin": [10, 10, 10], "temperature": 300,
                                      "pace": 10}]})
    with pytest.raises(ValueError, match="unknown eabf"):
        config_from_dict({"cvs": [{"name": "a", "kind": "distance", "atoms": [0, 1]}],
                          "biases": [{"name": "e", "kind": "eabf", "cvs": ["a"], "grid_min": [0], "grid_max": [1],
                                      "grid_bin": [10], "temperature": 300, "pace": 10, "friction": 8.0}]})
