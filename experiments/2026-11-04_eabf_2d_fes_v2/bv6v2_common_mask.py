"""B-V6 v2 diagnosis 3 (2026-11-04; user "可以直接重算积分"): re-integrate every replica's CZAR gradient with ONE
common mask (bins with >= N samples in every replica), instead of each replica's own mask (czar_fes_2d), and compare
with the exact U over all region nodes (U <= 12 kJ/mol) that the common mask reaches; per-replica masks shown for
reference on the same nodes. Offline: reads the 38 state.json files only."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import surface  # noqa: E402
from bv6v2_analyze import EX, EY, GX, GY, UMAX, W, replica, stats  # noqa: E402
from om_sampling.sidecar.methods.eabf import GradientIntegrator  # noqa: E402

runs = os.path.join(HERE, "runs")
dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs) if d.startswith("r") and
               os.path.exists(os.path.join(runs, d, "state.json"))), key=lambda p: int(os.path.basename(p)[1:]))
reps = [replica(d, 50) for d in dirs]
cmin = np.stack([r["zc"] for r in reps]).min(axis=0)
fine = np.linspace(-2, 2, 2001)
umin = float(surface.energy_xy(*np.meshgrid(fine, fine, indexing="ij")).min())
NX, NY = np.meshgrid(EX, EY, indexing="ij")
unode = surface.energy_xy(NX, NY) - umin
own = np.stack([r["fes"] for r in reps])


def common(nmin):
    gi = GradientIntegrator([GX[2], GY[2]], [W, W], [False, False], mask=(cmin >= nmin).T.ravel())
    return np.stack([np.array(gi.table(np.stack([r["czar"][..., 0].T.ravel(), r["czar"][..., 1].T.ravel()], 1)))
                     .reshape(GY[2] + 1, GX[2] + 1).T for r in reps])


def report(name, fes, reg):
    ex = unode[reg]
    est = np.stack([f[reg] - (f[reg].mean() - ex.mean()) for f in fes])
    s = stats(est, ex)
    mean, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))
    bands = []
    for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 12.01)):
        m = (ex >= lo) & (ex < hi)
        if m.any():
            bands.append(f"[{lo},{hi:g}) n={int(m.sum())} rmse {np.sqrt(np.mean((mean[m] - ex[m]) ** 2)):.3f} "
                         f"rms z {np.sqrt(np.mean(((mean[m] - ex[m]) / se[m]) ** 2)):.2f}")
    print(f"{name}: {s['points']} nodes, RMSE {s['rmse']:.3f}, max {s['max_abs_dev']:.3f}, median SE {s['median_se']:.3f}, "
          f"rms z {s['rms_z']:.2f}, max |z| {s['max_abs_z']:.1f}\n    " + "; ".join(bands))


for n in (1, 5):
    fc = common(n)
    reg = (unode <= UMAX) & np.all(np.isfinite(fc), axis=0)
    print(f"--- common mask: bins with >= {n} samples in every replica ({int((cmin >= n).sum())} bins)")
    report("common mask", fc, reg)
    report("own masks, same nodes", own, reg & np.all(np.isfinite(own), axis=0))
