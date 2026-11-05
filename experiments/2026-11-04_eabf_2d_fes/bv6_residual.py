"""B-V6 diagnosis 3 (2026-11-04): bin by bin, the replica-mean CZAR gradient vs the stencil's own infinite-sampling
limit for the UNBIASED distribution (bv6_discretisation.py, width 0.05 nm), instead of vs grad U. If the grid alone
explains the errors, the residual is at the SE level where the run's bias is negligible; where the ABF bias on lambda
has grown (factor > 0), rho~(xi) is not the unbiased one and the limit differs, so the bins are split by the largest
ABF factor among the lambda bins near the xi bin (same index; approximate, since lambda ~ xi within 0.05 nm)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bv6_analyze import CX, CY, GX, GY, MB, UMAX, replica  # noqa: E402

KT = 0.0083144621 * 300.0
runs = os.path.join(HERE, "runs")
dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs) if d.startswith("r") and
               os.path.exists(os.path.join(runs, d, "state.json"))), key=lambda p: int(os.path.basename(p)[1:]))
reps = [replica(d, 50) for d in dirs]
zc = np.stack([r["zc"] for r in reps])
ac = np.stack([r["ac"] for r in reps])
cz = np.stack([r["czar"] for r in reps])
w, q = 0.05, 16
nx, ny = GX[2], GY[2]
xs = GX[0] + (np.arange(nx * q) + 0.5) * w / q
ys = GY[0] + (np.arange(ny * q) + 0.5) * w / q
X, Y = np.meshgrid(xs, ys, indexing="ij")
U = MB.energy_xy(X, Y)
lc = np.log(np.exp(-(U - U.min()) / KT).reshape(nx, q, ny, q).sum(axis=(1, 3)))
lim = np.zeros((nx, ny, 2))
for ax in (0, 1):
    L = np.moveaxis(lc, ax, 0)
    D = np.zeros_like(L)
    D[1:-1] = (L[2:] - L[:-2]) / (2 * w)
    D[0] = (-L[2] + 4 * L[1] - 3 * L[0]) / (2 * w)
    D[-1] = (3 * L[-1] - 4 * L[-2] + L[-3]) / (2 * w)
    lim[..., ax] = -KT * np.moveaxis(D, 0, ax)
BX, BY = np.meshgrid(CX, CY, indexing="ij")
ucen = MB.energy_xy(BX, BY) - U.min()
pad = np.pad(zc, ((0, 0), (1, 1), (1, 1)))
smin = np.minimum.reduce([pad[:, 1:-1, 1:-1], pad[:, :-2, 1:-1], pad[:, 2:, 1:-1], pad[:, 1:-1, :-2],
                          pad[:, 1:-1, 2:]]).min(axis=0)
fac = np.clip(2 * ac.max(axis=0) / 500.0 - 1, 0, 1)      # largest ABF factor of the same-index lambda bin
mean, se = cz.mean(axis=0), cz.std(axis=0, ddof=1) / np.sqrt(len(reps))
gx, gy = MB.gradient_xy(BX, BY)
exact = np.stack([gx, gy], axis=-1)
for name, m in (("stencil >= 200, ABF factor 0", (ucen <= UMAX) & (smin >= 200) & (fac == 0)),
                ("stencil >= 200, ABF factor > 0", (ucen <= UMAX) & (smin >= 200) & (fac > 0)),
                ("stencil >= 50", (ucen <= UMAX) & (smin >= 50))):
    if not m.any():
        print(f"{name}: no bins")
        continue
    r_lim, r_ex, s = (mean - lim)[m], (mean - exact)[m], se[m]
    print(f"{name}: {int(m.sum())} bins; vs grad U: RMSE {np.sqrt(np.mean(r_ex ** 2)):.2f}, rms z "
          f"{np.sqrt(np.mean((r_ex / s) ** 2)):.1f}; vs the stencil's unbiased limit: RMSE "
          f"{np.sqrt(np.mean(r_lim ** 2)):.2f}, rms z {np.sqrt(np.mean((r_lim / s) ** 2)):.1f}, max |z| "
          f"{np.abs(r_lim / s).max():.1f}; median SE {np.median(s):.2f}")
