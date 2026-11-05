"""B-V6 v2 diagnosis (2026-11-04): where does the FES deviation (rms z 2.6) sit? (1) FES deviation of the replica mean
by node energy band; (2) the FES integrated only over bins with >= N CZAR samples in every replica (N = 1, 20, 100),
compared over the nodes common to all variants; (3) the gradient z by the bin's smallest count over replicas."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import surface  # noqa: E402
from bv6v2_analyze import CX, CY, EX, EY, GX, GY, UMAX, W, replica, stats  # noqa: E402
from om_sampling.sidecar.methods.eabf import GradientIntegrator  # noqa: E402

runs = os.path.join(HERE, "runs")
dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs) if d.startswith("r") and
               os.path.exists(os.path.join(runs, d, "state.json"))), key=lambda p: int(os.path.basename(p)[1:]))
reps = [replica(d, 50) for d in dirs]
zc = np.stack([r["zc"] for r in reps])
cmin = zc.min(axis=0)
fine = np.linspace(-2, 2, 2001)
umin = float(surface.energy_xy(*np.meshgrid(fine, fine, indexing="ij")).min())
NX, NY = np.meshgrid(EX, EY, indexing="ij")
unode = surface.energy_xy(NX, NY) - umin


def fes_with(nmin):
    mask = (cmin >= nmin).T.ravel()                         # PLUMED order
    gi = GradientIntegrator([GX[2], GY[2]], [W, W], [False, False], mask=mask)
    out = []
    for r in reps:
        b = np.stack([r["czar"][..., 0].T.ravel(), r["czar"][..., 1].T.ravel()], 1)
        out.append(np.array(gi.table(b)).reshape(GY[2] + 1, GX[2] + 1).T)
    return np.stack(out)

variants = {n: fes_with(n) for n in (1, 20, 100)}
common = (unode <= UMAX) & np.all([np.all(np.isfinite(v), axis=0) for v in variants.values()], axis=0)
print(f"{len(reps)} replicas; nodes with U <= {UMAX} finite in every variant: {int(common.sum())}")
for n, v in variants.items():
    ex = unode[common]
    est = np.stack([f[common] - (f[common].mean() - ex.mean()) for f in v])
    s = stats(est, ex)
    print(f"FES from bins with >= {n} samples in every replica ({int((cmin >= n).sum())} bins): RMSE {s['rmse']:.3f}, "
          f"max {s['max_abs_dev']:.3f}, median SE {s['median_se']:.3f}, rms z {s['rms_z']:.2f}, max |z| {s['max_abs_z']:.1f}")
v = variants[1]
ex = unode[common]
est = np.stack([f[common] - (f[common].mean() - ex.mean()) for f in v])
mean, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))
for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 12.01)):
    m = (ex >= lo) & (ex < hi)
    print(f"  nodes with U in [{lo}, {hi}): {int(m.sum())}, mean dev {np.mean(mean[m] - ex[m]):+.3f}, "
          f"RMSE {np.sqrt(np.mean((mean[m] - ex[m]) ** 2)):.3f}, rms z {np.sqrt(np.mean(((mean[m] - ex[m]) / se[m]) ** 2)):.2f}")
BX, BY = np.meshgrid(CX, CY, indexing="ij")
gx, gy = surface.gradient_xy(BX, BY)
reg = surface.energy_xy(BX, BY) - umin <= UMAX
cz = np.stack([r["czar"] for r in reps])
gm, gs = cz.mean(0), cz.std(0, ddof=1) / np.sqrt(len(reps))
z = np.stack([(gm[..., 0] - gx) / gs[..., 0], (gm[..., 1] - gy) / gs[..., 1]], -1)
for lo, hi in ((1, 20), (20, 100), (100, 500), (500, 10 ** 9)):
    m = reg & (cmin >= lo) & (cmin < hi)
    if m.any():
        zz = z[m]
        print(f"  gradient, bins with min count [{lo}, {hi}): {int(m.sum())}, rms z {np.sqrt(np.mean(zz ** 2)):.2f}, "
              f"mean z {zz.mean():+.2f}")
