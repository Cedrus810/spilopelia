"""S-V1 (docs/design_string.md §3): the string numerical core (sidecar/methods/string_method.py), no MD.

(a) evolve + reparametrize vs an independent reference (loops for the evolution, np.interp per coordinate on the scaled
    cumulative arc length for the reparametrization), with mixed units (scales) and a periodic CV crossing the branch
    cut. Bound: both sides do the same arithmetic in another order; |d| <= 64 eps of the coordinate scale.
(b) zero-temperature string on the Mueller-Brown surface (models.MullerBrown2D) with the exact gradient (M = I):
    * the converged string satisfies the MEP condition (grad U)_perp = 0 up to discretisation. With linear-
      interpolation reparametrization (as [MRV14]) the fixed point keeps g_perp ~= 0.5 k |g_par| ds (1 - f), k the
      path curvature, f = h |g_par| / ds: each tangential step is pulled back onto a chord whose sagitta balances
      h g_perp (experiments/2026-10-21_string/s_v1_residual_mechanism*.log: ratio 0.93-0.99, corr 0.9999). So:
      the raw residual falls at first order in ds (order > 0.8 between N = 31 and 121, measured 0.93), and what is left
      after removing that term is mainly an O(h) artefact of the fixed point: at N = 121 it must shrink by more than 2x
      when h -> h/4 (pure O(h): 4x; at N = 61 other terms still show, measured only 2x, so N = 121 is used).
      The straight initial line must have a residual of order 1 (negative control);
    * both saddles, found independently with scipy.optimize.root on grad U from the highest images and confirmed by
      one negative Hessian eigenvalue, lie on the converged polyline within a distance that falls with N;
    * the barrier from profile() (trapezoidal integral of the gradient along the string) approaches U(saddle) - U(A)
      as N grows.
"""


import math

import numpy as np
import pytest
from scipy.optimize import minimize, root

from conftest import EPS64
from om_sampling.models import MullerBrown2D
from om_sampling.sidecar.methods import string_method as S

pytestmark = [pytest.mark.cpu]

# ---------------------------------------------------------------- (a)
def _ref_reparam(z, scales):
    seg = np.sqrt((((z[1:] - z[:-1]) / scales) ** 2).sum(1))
    l = np.concatenate([[0.0], np.cumsum(seg)])
    t = l[-1] * np.arange(len(z)) / (len(z) - 1)
    out = np.stack([np.interp(t, l, z[:, j]) for j in range(z.shape[1])], axis=1)
    out[0], out[-1] = z[0], z[-1]
    return out


def _ref_evolve(z, g, m, h):
    out = z.copy()
    for i in range(len(z)):
        for a in range(z.shape[1]):
            out[i, a] = z[i, a] - h * sum(m[i, a, b] * g[i, b] for b in range(z.shape[1]))
    return out


@pytest.mark.parametrize("periodic", [False, True])
def test_evolve_reparam_vs_reference(periodic):
    rng = np.random.default_rng(3)
    n, d = 25, 2
    s = np.linspace(0, 1, n)
    z = np.stack([0.8 * s + 0.05 * np.sin(9 * s), 2.5 * s - 1.2 + 0.3 * np.cos(5 * s)], axis=1)   # nm, rad
    if periodic:
        z[:, 1] = np.mod(z[:, 1] + 2.4 + math.pi, 2 * math.pi) - math.pi                          # crosses +-pi
    periods = [0.0, 2 * math.pi if periodic else 0.0]
    scales = [0.1, 0.5]
    g = rng.normal(0, 30, (n, d))
    m = np.array([[[1.0, 0.2], [0.2, 2.0 + i / n]] for i in range(n)]) * 0.01
    h = 0.3
    ours = S.iterate(z, g, m, h, scales, periods)
    ev = _ref_evolve(z, g, m, h)
    ev = S.unwrap_path(ev, periods) if periodic else ev
    ref = _ref_reparam(ev, np.array(scales))
    d_max = float(np.abs(ours - ref).max())
    seg = np.sqrt((((ref[1:] - ref[:-1]) / scales) ** 2).sum(1))
    jumps = float(np.abs(np.diff(ours[:, 1])).max())
    print(f"\n  {'periodic' if periodic else 'non-periodic'}: iterate vs reference max |d| {d_max:.1e}; scaled segment "
          f"lengths {seg.min():.4f}..{seg.max():.4f}; largest step in the second CV {jumps:.3f} rad")
    assert d_max <= 64 * EPS64 * 3.0
    assert jumps < math.pi                                     # unwrapped: no jump across the branch cut
    # the end images are the evolved ones (S4 free end points); fixed_ends keeps them
    assert np.array_equal(ours[0], ev[0]) and np.array_equal(ours[-1], ev[-1])
    fixed = S.iterate(z, g, m, h, scales, periods, fixed_ends=True)
    assert np.array_equal(fixed[0], z[0]) and np.array_equal(fixed[-1], S.unwrap_path(z, periods)[-1] if periodic else z[-1])


def test_profile_and_step_fraction():
    z = np.stack([np.linspace(0, 1, 11), np.zeros(11)], axis=1)
    g = np.stack([2 * z[:, 0], np.zeros(11)], axis=1)               # W = x^2 along x
    p = S.profile(z, g)
    assert abs(p[-1] - 1.0) < 1e-15 and abs(p[5] - 0.25) < 1e-15   # trapezoid is exact for a linear gradient
    lam = S.step_fraction(0.01, [100.0, 400.0], np.array([np.diag([1.0, 0.5])] * 3))
    assert np.allclose(lam, 2.0)                                    # max(0.01*100*1, 0.01*400*0.5) = 2


# ---------------------------------------------------------------- (b)
MB = MullerBrown2D()


def _grad(z):
    gx, gy = MB.gradient_xy(z[:, 0], z[:, 1])
    return np.stack([gx, gy], axis=1)


def _minimum(guess):
    r = minimize(lambda p: float(MB.energy_xy(p[0], p[1])), guess,
                 jac=lambda p: np.array(MB.gradient_xy(p[0], p[1]), dtype=float), method="BFGS", options={"gtol": 1e-12})
    return r.x


def _zero_t_string(n, iters=40000, hfac=1.0):
    a, b = _minimum([-0.558 * 0.5, 1.442 * 0.5]), _minimum([0.623 * 0.5, 0.028 * 0.5])
    z = S.linear_string([a, b], n, [1.0, 1.0], [0.0, 0.0])
    xs, ys = np.meshgrid(np.linspace(-0.8, 0.6, 141), np.linspace(-0.25, 1.0, 126))
    hxx, hxy, hyy = MB.hessian_xy(xs, ys)
    lam_max = float(np.max(0.5 * (hxx + hyy) + np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)))
    h = 0.2 / lam_max * hfac                                        # explicit Euler stable for h * curvature < 2
    m = np.array([np.eye(2)] * n)
    for _ in range(iters):
        z_new = S.iterate(z, _grad(z), m, h, [1.0, 1.0], [0.0, 0.0])
        last = float(np.abs(z_new - z).max())
        z = z_new
    return z, a, last, h


def _perp_residual(z, h=None):
    """max over interior images of |g_perp| / max |g|; with h, minus the interpolation term 0.5 k |g_par| ds (1 - f)."""
    g = _grad(z)
    t = z[2:] - z[:-2]
    t /= np.linalg.norm(t, axis=1)[:, None]
    gi = g[1:-1]
    gperp = (gi * np.stack([-t[:, 1], t[:, 0]], axis=1)).sum(1)
    if h is not None:
        gpar = np.abs((gi * t).sum(1))
        p0, p1, p2 = z[:-2], z[1:-1], z[2:]
        cross = (p1 - p0)[:, 0] * (p2 - p1)[:, 1] - (p1 - p0)[:, 1] * (p2 - p1)[:, 0]
        k = 2 * cross / (np.linalg.norm(p1 - p0, axis=1) * np.linalg.norm(p2 - p1, axis=1) * np.linalg.norm(p2 - p0, axis=1))
        ds = np.linalg.norm(z[1:] - z[:-1], axis=1).mean()
        gperp = gperp - 0.5 * k * gpar * ds * (1 - h * gpar / ds)
    return float(np.abs(gperp).max() / np.linalg.norm(g, axis=1).max())


def _dist_to_polyline(p, z):
    best = math.inf
    for k in range(len(z) - 1):
        a, b = z[k], z[k + 1]
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * (b - a) - p)))
    return best


def test_zero_temperature_string_on_mueller_brown():
    straight = S.linear_string([_minimum([-0.279, 0.721]), _minimum([0.3115, 0.014])], 61, [1, 1], [0, 0])
    r0 = _perp_residual(straight)
    res, saddle_d, barrier_err = {}, {}, {}
    saddles = None
    for n in (31, 61, 121):
        z, a, last, h = _zero_t_string(n)
        if saddles is None:  # find the saddles independently from the energy maxima along the first string
            e = MB.energy_xy(z[:, 0], z[:, 1])
            peaks = [k for k in range(1, n - 1) if e[k] > e[k - 1] and e[k] > e[k + 1]]
            saddles = []
            for k in peaks:
                r = root(lambda p: np.array(MB.gradient_xy(p[0], p[1]), dtype=float), z[k], tol=1e-14)
                hxx, hxy, hyy = MB.hessian_xy(*r.x)
                ev = np.linalg.eigvalsh(np.array([[hxx, hxy], [hxy, hyy]]))
                assert r.success and ev[0] < 0 < ev[1], "a saddle has exactly one negative curvature"
                saddles.append(r.x)
            assert len(saddles) == 2
        res[n] = _perp_residual(z)
        if n == 121:
            z121, h121 = z, h
        saddle_d[n] = max(_dist_to_polyline(s, z) for s in saddles)
        p = S.profile(z, _grad(z))
        ua = float(MB.energy_xy(*a))
        barrier_err[n] = abs(p.max() - (max(float(MB.energy_xy(*s)) for s in saddles) - ua))
        print(f"\n  N {n}: last iteration moved {last:.1e} nm; (grad U)_perp / max|grad U| {res[n]:.2e}; saddles "
              f"from the polyline {saddle_d[n]:.2e} nm; barrier from profile() off by {barrier_err[n]:.2e} kJ/mol")
    print(f"  saddles (nm): {[tuple(np.round(s, 5)) for s in saddles]}; straight initial line residual {r0:.2f}")
    order_raw = math.log(res[31] / res[121]) / math.log(4)
    z4, _, _, h4 = _zero_t_string(121, iters=160000, hfac=0.25)
    rem1, rem4 = _perp_residual(z121, h121), _perp_residual(z4, h4)
    print(f"  raw residual order {order_raw:.2f} (N 31 -> 121); N 121 remainder after the interpolation term: h "
          f"{rem1:.2e}, h/4 {rem4:.2e}")
    assert r0 > 0.3, "negative control: a non-MEP path has an O(1) perpendicular gradient"
    assert res[121] < res[61] < res[31] and order_raw > 0.8
    assert rem4 < 0.5 * rem1
    assert saddle_d[121] < saddle_d[61] < saddle_d[31] and barrier_err[121] < barrier_err[61] < barrier_err[31]
