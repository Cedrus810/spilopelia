"""B-V6 v2 diagnosis 2 (2026-11-04): the replica-mean CZAR FES vs (a) the exact U and (b) the FES integrated from the
CZAR stencil's unbiased infinite-sampling limit (stencil_limit), with the same integrator and the same mask (bins with
>= 1 sample in every replica), over the region nodes. If the FES deviation is the stencil's discretisation, (b) brings
rms z near 1. With the ABF bias active the actual limit differs from the unbiased one, so (b) is approximate."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import surface  # noqa: E402
from bv6v2_analyze import EX, EY, GX, GY, UMAX, W, replica, stats, stencil_limit  # noqa: E402
from om_sampling.sidecar.methods.eabf import GradientIntegrator  # noqa: E402

runs = os.path.join(HERE, "runs")
dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs) if d.startswith("r") and
               os.path.exists(os.path.join(runs, d, "state.json"))), key=lambda p: int(os.path.basename(p)[1:]))
reps = [replica(d, 50) for d in dirs]
cmin = np.stack([r["zc"] for r in reps]).min(axis=0)
gi = GradientIntegrator([GX[2], GY[2]], [W, W], [False, False], mask=(cmin >= 1).T.ravel())
lim = stencil_limit()
flim = np.array(gi.table(np.stack([lim[..., 0].T.ravel(), lim[..., 1].T.ravel()], 1))).reshape(GY[2] + 1, GX[2] + 1).T
fine = np.linspace(-2, 2, 2001)
umin = float(surface.energy_xy(*np.meshgrid(fine, fine, indexing="ij")).min())
NX, NY = np.meshgrid(EX, EY, indexing="ij")
unode = surface.energy_xy(NX, NY) - umin
fes = np.stack([r["fes"] for r in reps])
reg = (unode <= UMAX) & np.all(np.isfinite(fes), axis=0) & np.isfinite(flim)
for name, ref in (("exact U", unode[reg]), ("integrated unbiased stencil limit", flim[reg] - flim[reg].mean() + unode[reg].mean())):
    est = np.stack([f[reg] - (f[reg].mean() - ref.mean()) for f in fes])
    s = stats(est, ref)
    print(f"FES vs {name} ({s['points']} nodes): RMSE {s['rmse']:.3f}, max {s['max_abs_dev']:.3f}, median SE "
          f"{s['median_se']:.3f}, rms z {s['rms_z']:.2f}, max |z| {s['max_abs_z']:.1f}")
d = flim[reg] - flim[reg].mean() - (unode[reg] - unode[reg].mean())
print(f"integrated unbiased stencil limit vs exact U on these nodes: RMSE {np.sqrt(np.mean(d ** 2)):.3f}")
