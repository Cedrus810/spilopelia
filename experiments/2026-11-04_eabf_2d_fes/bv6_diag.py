"""B-V6 diagnosis (2026-11-04): where do the CZAR gradient errors come from? Errors of the replica-mean CZAR gradient
vs the exact grad U at the bin centre, grouped by the smallest count over the bin and its 4 neighbours (in any
replica), for bins with U <= Umin + 25. If the errors sit at bins with an empty / sparse neighbour (PLUMED sets the
-kT dln rho term to 0 there), restricting to well-sampled stencils should remove them."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bv6_analyze import CX, CY, GX, GY, MB, UMAX, replica  # noqa: E402

runs = os.path.join(HERE, "runs")
dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs) if d.startswith("r") and
               os.path.exists(os.path.join(runs, d, "state.json"))), key=lambda p: int(os.path.basename(p)[1:]))
reps = [replica(d, 50) for d in dirs]
zc = np.stack([r["zc"] for r in reps])                      # (n, nx, ny)
cz = np.stack([r["czar"] for r in reps])                    # (n, nx, ny, 2)
BX, BY = np.meshgrid(CX, CY, indexing="ij")
umin = float(MB.energy_xy(*np.meshgrid(np.linspace(GX[0], GX[1], 561), np.linspace(GY[0], GY[1], 541), indexing="ij")).min())
ucen = MB.energy_xy(BX, BY) - umin
gx, gy = MB.gradient_xy(BX, BY)
pad = np.pad(zc, ((0, 0), (1, 1), (1, 1)), constant_values=0)
stencil_min = np.minimum.reduce([pad[:, 1:-1, 1:-1], pad[:, :-2, 1:-1], pad[:, 2:, 1:-1], pad[:, 1:-1, :-2],
                                 pad[:, 1:-1, 2:]]).min(axis=0)          # over the 5-point stencil and all replicas
own_min = zc.min(axis=0)
mean = cz.mean(axis=0)
se = cz.std(axis=0, ddof=1) / np.sqrt(len(reps))
err = np.stack([mean[..., 0] - gx, mean[..., 1] - gy], axis=-1)
reg = ucen <= UMAX
print(f"{len(reps)} replicas; region U <= {UMAX}: {int(reg.sum())} bins; total samples per replica "
      f"{reps[0]['samples']}; CZAR counts in region, median over bins of the replica-min: "
      f"{int(np.median(own_min[reg]))}")
print("stencil min count | bins | RMSE |err| (kJ/mol/nm) | median SE | rms z | max |z|")
for lo, hi in ((1, 10), (10, 50), (50, 200), (200, 1000), (1000, 10 ** 9)):
    m = reg & (stencil_min >= lo) & (stencil_min < hi)
    if not m.any():
        print(f"[{lo}, {hi}) | 0")
        continue
    e, s = err[m], se[m]
    z = e / s
    print(f"[{lo}, {hi}) | {int(m.sum())} | {np.sqrt(np.mean(e ** 2)):.2f} | {np.median(s):.2f} | "
          f"{np.sqrt(np.mean(z ** 2)):.2f} | {np.abs(z).max():.1f}")
m0 = reg & (own_min >= 1) & (stencil_min == 0)
if m0.any():
    print(f"own bin sampled but a neighbour empty in some replica: {int(m0.sum())} bins, RMSE "
          f"{np.sqrt(np.mean(err[m0] ** 2)):.2f}")
# where is the sampling? fraction of samples per basin
for name, cond in (("A (x<-0.1, y>0.45)", (BX < -0.1) & (BY > 0.45)), ("C/B side (else)", ~((BX < -0.1) & (BY > 0.45)))):
    print(f"samples in {name}: {zc[:, cond].sum() / zc.sum():.3f}")
