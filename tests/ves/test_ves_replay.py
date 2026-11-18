"""VE-V1 (docs/design_ves.md §4): the Sidecar's VES (sidecar/methods/ves.py) vs PLUMED 2.10 VES_LINEAR_EXPANSION +
OPT_AVERAGED_SGD (`plumed driver --noatoms`, diagnostics.ves_replay), no GPU, no torch.

A synthetic CV series (frames every STRIDE = 10 steps; one coefficient iteration every K frames, PACE = 10 K) is fed to
both. PLUMED accumulates <f> at every frame, our Sidecar at every boundary sample: the same samples. Compared at every
iteration: averaged coefficients a, auxiliary coefficients, gradient, diagonal Hessian, target averages <f>_p; at every
frame: V(s) and dV/ds (COLVAR / DUMPDERIVATIVES; 0 outside the interval, PLUMED applies no force there).

Tolerance (global rule §8): |f_i| <= 1 for Legendre (inside) and Fourier, so a running mean over K + 1 samples has
err_g <= (4 K + 8) eps (periodic CVs pass through PLUMED's applyPeriodicity on both sides, otherwise the +100-offset
rounding alone moves cos/sin by up to 9e-14); the diagonal Hessian beta (<f^2> - <f>^2) err <= 3 beta err_g. One averaged-SGD step moves aux by
mu (g + H (aux - a)): err_aux grows per iteration by <= mu (err_g + Hmax |aux - a| ...) ~ mu err_g + 8 eps Cmax, and a
follows aux; after M iterations tol_c = 2 M (mu err_g + 8 eps Cmax) (factor 2 for the Hessian term). Well-tempered
target updates add, per iteration, mu * tol_td with tol_td = Npts * 4 eps + (beta / gamma) * tol_v (the exp of the F grid).
V = sum a_i f_i: tol_v = nc (tol_c + 4 eps Cmax); dV/ds: the same with max |f'| (Legendre: order^2 * derivf) as factor.
Negative controls (gradient sign, the MD seeing aux instead of the average, Hessian without beta, samples outside the
interval not dropped, the initial sample not accumulated) must move the coefficients by > 100 tol_c.
"""
import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import ves_replay
from om_sampling.sidecar.methods.metad import KB_PLUMED
from om_sampling.sidecar.methods.ves import VESMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.plumed]
STRIDE, DT, T = 10, 0.002, 300.0
BETA = 1.0 / (KB_PLUMED * T)

CVS = {"x": ("distance", [0, 1], "legendre", 0.2, 1.4), "y": ("distance", [0, 2], "legendre", 0.3, 1.1),
       "t": ("torsion", [0, 1, 2, 3], "fourier", "-pi", "pi")}


def _config(names, orders, nbins, K, target, mu=1.0):
    cvs = [{"name": n, "kind": CVS[n][0], "atoms": CVS[n][1]} for n in names]
    b = {"name": "ves1", "kind": "ves", "cvs": list(names), "basis": [CVS[n][2] for n in names], "order": list(orders),
         "basis_min": [CVS[n][3] for n in names], "basis_max": [CVS[n][4] for n in names], "grid_bin": list(nbins),
         "pace": STRIDE * K, "temperature": T, "stepsize": mu}
    if target == "wt":
        b.update(target="welltempered", biasfactor=8.0, targetdist_stride=2)
    return config_from_dict({"cvs": cvs, "biases": [b]})


def _walk(names, n, seed, outside=0.03):
    """Random walks: torsions wrapped; distances reflected in [lo - 0.08, hi + 0.08] so a few samples lie outside."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(names)))
    for j, nm in enumerate(names):
        if CVS[nm][2] == "fourier":
            out[:, j] = (np.cumsum(rng.normal(0, 0.3, n)) + rng.uniform(-math.pi, math.pi) + math.pi) % (2 * math.pi) - math.pi
        else:
            lo, hi = CVS[nm][3] - 0.08, CVS[nm][4] + 0.08
            x, path = 0.5 * (lo + hi), []
            for _ in range(n):
                x += rng.normal(0, 0.06)
                while x < lo or x > hi:
                    x = 2 * lo - x if x < lo else 2 * hi - x
                path.append(x)
            out[:, j] = path
    return out


def _run(cfg, cv, K, cls=VESMethod):
    m = cls(cfg, {})
    its, vb, gb = [], [], []
    for k in range(len(cv)):
        v, g, _ = m.bias_and_derivatives(list(cv[k]))
        vb.append(v)
        gb.append(g)
        m.on_sample({"step": k * STRIDE, "sim_time_ps": k * STRIDE * DT, "cv": list(cv[k]),
                     "update": k % K == 0, "initial": k == 0})
        if m.last is not None and m.last["step"] == k * STRIDE:
            its.append((m.iteration, np.array(m.coeffs), np.array(m.aux), np.array(m.last["gradient"]),
                        np.array(m.last["hessian"]), np.array(m.td_aver)))
    return m, its, np.array(vb), np.array(gb)


CASES = [  # names, orders, grid bins, K, target
    (("x",), (8,), (60,), 10, "uniform"),
    (("x",), (8,), (60,), 10, "wt"),
    (("t",), (5,), (50,), 10, "uniform"),
    (("t",), (5,), (50,), 8, "wt"),
    (("x", "y"), (4, 3), (30, 25), 12, "wt"),
]


@pytest.mark.parametrize("names,orders,nbins,K,target", CASES)
def test_ves_matches_plumed(names, orders, nbins, K, target):
    cfg = _config(names, orders, nbins, K, target)
    bias = cfg.biases[0]
    n = 40 * K + 1
    cv = _walk(names, n, seed=len(names) * 7 + K + (target == "wt"))
    steps = [k * STRIDE for k in range(n)]
    times = [s * DT for s in steps]
    m, its, vb, gb = _run(cfg, cv, K)
    periods = [2 * math.pi if CVS[nm][2] == "fourier" else 0.0 for nm in names]
    tag = f"ves_{'_'.join(names)}_{target}_K{K}"
    pl = ves_replay(os.path.join(OUT, "ves", tag), steps, times, cv, list(names), periods, bias, STRIDE, DT)
    pc, pg, ph, pt = (dict(pl[k]) for k in ("coeffs", "gradient", "hessian", "td_aver"))
    M = len(its)
    assert M == max(pc) == 40, (M, max(pc))
    cmax = max(1.0, float(max(np.abs(pc[it][:, 0]).max() for it in pc)))
    nc = m.nc
    npts = len(m.pts)
    err_g = (4 * K + 8) * EPS64
    tol_c = 2 * M * (1.0 * err_g + 8 * EPS64 * cmax)
    tol_v = nc * (tol_c + 4 * EPS64 * cmax)
    if target == "wt":
        tol_td = npts * 4 * EPS64 + BETA / 8.0 * tol_v
        tol_c += M * 1.0 * tol_td
        tol_v = nc * (tol_c + 4 * EPS64 * cmax)
    else:
        tol_td = 0.0
    fpmax = max(b.derivf * (b.order ** 2 if b.kind == "legendre" else b.order) for b in m.bases)
    tol_dv = nc * (tol_c + 4 * EPS64 * cmax) * fpmax
    dc = max(float(np.abs(c - pc[it][:, 0]).max()) for it, c, a, g, h, t in its)
    da = max(float(np.abs(a - pc[it][:, 1]).max()) for it, c, a, g, h, t in its)
    dg = max(float(np.abs(g - pg[it][:, 0]).max()) for it, c, a, g, h, t in its)
    dh = max(float(np.abs(h - ph[it][:, 0]).max()) for it, c, a, g, h, t in its)
    dt = max(float(np.abs(t - pt[it][:, 0]).max()) for it, c, a, g, h, t in its if it in pt)
    dv = float(np.abs(vb - pl["bias"]).max())
    ddv = float(np.abs(gb - pl["dbias"]).max())
    print(f"\n{tag}: {M} iterations, {nc} coefficients, max |a| {cmax:.2f}; samples outside the interval "
          f"{int(np.sum([not m._f(list(r))[1] for r in cv]))}/{n}")
    print(f"  a {dc:.1e} aux {da:.1e} (bound {tol_c:.1e}); gradient {dg:.1e} (bound {err_g + tol_td:.1e}); "
          f"Hessian {dh:.1e} (bound {3 * BETA * err_g:.1e}); <f>_p {dt:.1e}; V {dv:.1e} (bound {tol_v:.1e}); "
          f"dV/ds {ddv:.1e} (bound {tol_dv:.1e})")
    assert dc <= tol_c and da <= tol_c and dg <= err_g + tol_td and dh <= 3 * BETA * err_g
    assert dt <= tol_td + 4 * EPS64 * npts and dv <= tol_v and ddv <= tol_dv
    assert cmax > 0.5, "the coefficients must actually move, otherwise the comparison has no power"


class _Variant(VESMethod):
    """Negative controls: one deliberate deviation from PLUMED's algorithm per mode."""
    mode = None

    def on_sample(self, sample):
        mode = self.mode
        if mode == "no_initial" and sample["initial"]:
            return
        if mode == "keep_outside":
            s = [float(sample["cv"][i]) for i in self.idx]
            f, _ = self._f(s)
            n1 = float(self.count) + 1.0
            for i in range(self.nc):
                self.aver[i] += (f[i] - self.aver[i]) / n1
                self.cross[i] += (f[i] * f[i] - self.cross[i]) / n1
            self.count += 1
            saved, self._f = self._f, (lambda s: (saved(s)[0], False))
            try:
                super().on_sample(sample)
            finally:
                del self._f
            return
        if mode in ("sign", "nobeta"):
            sgn = -1.0 if mode == "sign" else 1.0
            saved_td, saved_beta = list(self.td_aver), self.beta
            if mode == "sign":   # gradient = <f>_pi - <f>_p: flip the target average around the sampled one
                self.td_aver = [2 * a - t for a, t in zip(self.aver, self.td_aver)] if sample["update"] else self.td_aver
            else:
                self.beta = 1.0
            try:
                super().on_sample(sample)
            finally:
                if mode == "sign":
                    self.td_aver = saved_td if self.target == "uniform" else self.td_aver
                self.beta = saved_beta
            return
        super().on_sample(sample)
        if mode == "aux":
            self.coeffs = list(self.aux) if sample["update"] and not sample["initial"] else self.coeffs


def test_negative_controls():
    names, orders, nbins, K = ("x",), (8,), (60,), 10
    cfg = _config(names, orders, nbins, K, "uniform")
    n = 40 * K + 1
    cv = _walk(names, n, seed=3, outside=0.1)
    _, ref, _, _ = _run(cfg, cv, K)
    cref = np.array([c for _, c, *_ in ref])
    cmax = max(1.0, float(np.abs(cref).max()))
    tol_c = 2 * len(ref) * ((4 * K + 8) * EPS64 + 8 * EPS64 * cmax)
    for mode in ("sign", "aux", "nobeta", "keep_outside", "no_initial"):
        cls = type(f"V_{mode}", (_Variant,), {"mode": mode})
        _, alt, _, _ = _run(cfg, cv, K, cls)
        calt = np.array([c for _, c, *_ in alt])
        d = float(np.abs(calt - cref).max())
        print(f"  negative control {mode}: max |d a| {d:.2e} (bound {tol_c:.1e})")
        assert d > 100 * tol_c, mode
