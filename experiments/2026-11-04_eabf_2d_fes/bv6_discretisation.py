"""B-V6 diagnosis 2 (2026-11-04): the discretisation error of the CZAR stencil itself, with no sampling noise.
Unbiased equilibrium (no bias on lambda, so <lambda - xi>_xi = 0 and CZAR = -kT d ln rho / dxi): the expected count of
each bin is the exact integral of exp(-beta U) over the bin (fine quadrature); PLUMED's stencils (centre / one-sided)
on ln(count) give the estimator's limit for infinite sampling; compared with the exact grad U at the bin centre.
Also the well width sqrt(kT / k) at minimum A (smallest Hessian eigenvalue -> widest direction, largest -> narrowest)
vs the bin width. Grid widths 0.05 (the run), 0.025, 0.0125 nm over the same domain."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bv6_analyze import GX, GY, MB, UMAX  # noqa: E402

KT = 0.0083144621 * 300.0
hxx, hxy, hyy = MB.hessian_xy(-0.2791, 0.7210)
ev = np.linalg.eigvalsh(np.array([[hxx, hxy], [hxy, hyy]]))
print(f"Hessian at minimum A: eigenvalues {ev.round(0)} kJ/mol/nm^2 -> well widths sqrt(kT/k) "
      f"{np.sqrt(KT / ev[::-1]).round(4)} nm (narrowest, widest); bin width of the run 0.05 nm")
umin = None
for w in (0.05, 0.025, 0.0125):
    nx, ny = int(round((GX[1] - GX[0]) / w)), int(round((GY[1] - GY[0]) / w))
    q = 16                                                  # quadrature points per bin and axis
    xs = GX[0] + (np.arange(nx * q) + 0.5) * w / q
    ys = GY[0] + (np.arange(ny * q) + 0.5) * w / q
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    U = MB.energy_xy(X, Y)
    umin = U.min() if umin is None else umin
    rho = np.exp(-(U - U.min()) / KT)
    cnt = rho.reshape(nx, q, ny, q).sum(axis=(1, 3))
    lc = np.log(cnt)
    d = np.zeros((nx, ny, 2))
    for ax, n in ((0, nx), (1, ny)):
        L = np.moveaxis(lc, ax, 0)
        D = np.zeros_like(L)
        D[1:-1] = (L[2:] - L[:-2]) / (2 * w)
        D[0] = (-L[2] + 4 * L[1] - 3 * L[0]) / (2 * w)
        D[-1] = (3 * L[-1] - 4 * L[-2] + L[-3]) / (2 * w)
        d[..., ax] = np.moveaxis(D, 0, ax)
    czar = -KT * d
    cx, cy = GX[0] + w * (np.arange(nx) + 0.5), GY[0] + w * (np.arange(ny) + 0.5)
    BX, BY = np.meshgrid(cx, cy, indexing="ij")
    gx, gy = MB.gradient_xy(BX, BY)
    reg = MB.energy_xy(BX, BY) - umin <= UMAX
    err = np.stack([czar[..., 0] - gx, czar[..., 1] - gy], axis=-1)[reg]
    print(f"width {w} nm ({nx}x{ny}): region {int(reg.sum())} bins; CZAR-stencil limit vs grad U at bin centres: "
          f"RMSE {np.sqrt(np.mean(err ** 2)):.2f}, max |err| {np.abs(err).max():.2f} kJ/mol/nm")
