"""Pick the B-V6 v2 test surface (2026-11-04): a smooth, non-separable 2D potential whose wells are wide compared
with the bins. Candidate: a curved ("banana") double well rotated by theta,
  U(x, y) = B ((u/a)^2 - 1)^2 + 0.5 k (v - c u^2)^2,  (u, v) = rotation of (x, y) by theta,
so F(x, y) = U(x, y) + C exactly with CVs x, y (z separable). For each candidate: well widths at the minima, the
number of bins with U <= UMAX, and the limit of PLUMED's CZAR stencil for the unbiased distribution with infinite
sampling (as ../2026-11-04_eabf_2d_fes/bv6_discretisation.py): gradient RMSE vs grad U at bin centres, and the FES
after GradientIntegrator (B5) vs U at the nodes (constant aligned), both over the region."""
import itertools
import math
import sys

import numpy as np

sys.path.insert(0, "/home/ruigengji/openmm-ES/src")
from om_sampling.sidecar.methods.eabf import GradientIntegrator  # noqa: E402

KT = 0.0083144621 * 300.0


def surface(B, a, k, c, th):
    ct, st = math.cos(th), math.sin(th)

    def U(x, y):
        u, v = ct * x + st * y, -st * x + ct * y
        return B * ((u / a) ** 2 - 1) ** 2 + 0.5 * k * (v - c * u * u) ** 2

    def G(x, y):
        u, v = ct * x + st * y, -st * x + ct * y
        du = 4 * B * u / a ** 2 * ((u / a) ** 2 - 1) + k * (v - c * u * u) * (-2 * c * u)
        dv = k * (v - c * u * u)
        return ct * du - st * dv, st * du + ct * dv
    return U, G


def evaluate(B, a, k, c, th, w, umax, q=12):
    U, G = surface(B, a, k, c, th)
    # domain: the box containing U <= umax + 3 kT, rounded out to whole bins
    xs = np.linspace(-3, 3, 1201)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    m = U(X, Y) <= umax + 3 * KT
    lo = [math.floor(X[m].min() / w) * w, math.floor(Y[m].min() / w) * w]
    hi = [math.ceil(X[m].max() / w) * w, math.ceil(Y[m].max() / w) * w]
    nx, ny = int(round((hi[0] - lo[0]) / w)), int(round((hi[1] - lo[1]) / w))
    fx = lo[0] + (np.arange(nx * q) + 0.5) * w / q
    fy = lo[1] + (np.arange(ny * q) + 0.5) * w / q
    FX, FY = np.meshgrid(fx, fy, indexing="ij")
    uf = U(FX, FY)
    cnt = np.exp(-(uf - uf.min()) / KT).reshape(nx, q, ny, q).sum(axis=(1, 3))
    lc = np.log(cnt)
    d = np.zeros((nx, ny, 2))
    for ax in (0, 1):
        L = np.moveaxis(lc, ax, 0)
        D = np.zeros_like(L)
        D[1:-1] = (L[2:] - L[:-2]) / (2 * w)
        D[0] = (-L[2] + 4 * L[1] - 3 * L[0]) / (2 * w)
        D[-1] = (3 * L[-1] - 4 * L[-2] + L[-3]) / (2 * w)
        d[..., ax] = np.moveaxis(D, 0, ax)
    lim = -KT * d
    cx, cy = lo[0] + w * (np.arange(nx) + 0.5), lo[1] + w * (np.arange(ny) + 0.5)
    BX, BY = np.meshgrid(cx, cy, indexing="ij")
    umin = uf.min()
    reg = U(BX, BY) - umin <= umax
    gx, gy = G(BX, BY)
    gerr = np.stack([lim[..., 0] - gx, lim[..., 1] - gy], -1)[reg]
    gscale = np.abs(np.stack([gx, gy], -1)[reg]).max()
    # FES from the limit gradient (mask = region bins), nodes compared over nodes with U <= umax
    b = np.stack([lim[..., 0].T.ravel(), lim[..., 1].T.ravel()], 1)
    gi = GradientIntegrator([nx, ny], [w, w], [False, False], mask=reg.T.ravel())
    fes = np.array(gi.table(b)).reshape(ny + 1, nx + 1).T
    ex, ey = lo[0] + w * np.arange(nx + 1), lo[1] + w * np.arange(ny + 1)
    EX, EY = np.meshgrid(ex, ey, indexing="ij")
    un = U(EX, EY) - umin
    nm = (un <= umax) & np.isfinite(fes)
    e = fes[nm] - un[nm]
    e -= e.mean()
    # widths at the minima: Hessian by finite differences at the minimum of the fine grid
    i = np.unravel_index(np.argmin(uf), uf.shape)
    x0, y0, h = FX[i], FY[i], 1e-4
    hxx = (U(x0 + h, y0) - 2 * U(x0, y0) + U(x0 - h, y0)) / h ** 2
    hyy = (U(x0, y0 + h) - 2 * U(x0, y0) + U(x0, y0 - h)) / h ** 2
    hxy = (U(x0 + h, y0 + h) - U(x0 + h, y0 - h) - U(x0 - h, y0 + h) + U(x0 - h, y0 - h)) / (4 * h * h)
    ev = np.linalg.eigvalsh([[hxx, hxy], [hxy, hyy]])
    # barrier: the highest U along the minimum-energy valley v = c u^2 between the wells is B at u = 0
    return {"grid": (nx, ny), "lo": lo, "hi": hi, "region_bins": int(reg.sum()),
            "sigma_min_over_w": float(math.sqrt(KT / ev.max()) / w), "sigma_max_over_w": float(math.sqrt(KT / ev.min()) / w),
            "grad_rmse": float(np.sqrt(np.mean(gerr ** 2))), "grad_max": float(np.abs(gerr).max()), "grad_scale": float(gscale),
            "fes_rmse": float(np.sqrt(np.mean(e ** 2))), "fes_max": float(np.abs(e).max()), "fes_nodes": int(nm.sum())}


print("B a k c theta w umax | grid region_bins sigma/w(min,max) | stencil limit: grad RMSE/max (|grad| max) | FES RMSE/max")
for B, a, k, c, w, umax in [(20, 1.0, 160, 0.3, 0.05, 25), (20, 1.0, 160, 0.3, 0.06, 25), (20, 0.8, 250, 0.3, 0.05, 25),
                            (15, 1.0, 120, 0.3, 0.06, 20), (15, 1.0, 120, 0.3, 0.07, 20), (12, 0.8, 120, 0.4, 0.06, 18),
                            (20, 0.5, 640, 0.0, 0.025, 25)]:
    r = evaluate(B, a, k, c, math.radians(30), w, umax)
    print(f"{B} {a} {k} {c} 30 {w} {umax} | {r['grid'][0]}x{r['grid'][1]} {r['region_bins']} "
          f"({r['sigma_min_over_w']:.2f}, {r['sigma_max_over_w']:.2f}) | {r['grad_rmse']:.2f}/{r['grad_max']:.2f} "
          f"({r['grad_scale']:.0f}) | {r['fes_rmse']:.3f}/{r['fes_max']:.3f} ({r['fes_nodes']} nodes)")
