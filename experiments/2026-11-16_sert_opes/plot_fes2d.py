"""Two 2D panels (H, L starts) of our MOLINK OPES production: where the run sampled in (dleu, nw) and the OPES free
energy estimate there (user 2026-11-17: "反正 最后给俩 2d 图", "然后告诉你都采到了"). F = -V / (1 - 1/gamma) from the
final kernels (same formula as OuterUS opes_row, bias-based estimate), in kT, shown only on bins the trajectory visited;
grey dots = sampled points (every 5th colvar row). Dashed line: g- / trans split 0.355 nm. -> fes2d_HL.png / .pdf
    python plot_fes2d.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/home/ruigengji/OuterUS/experiments/2026-11-08_opes")
from analyze_opes import KT, bias_V, opes_params  # noqa: E402

RUNS = {"H": HERE / "prod_fulda" / "molink_H", "L": HERE / "prod_fulda" / "molink_L_local"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, constrained_layout=True)
for ax, (s, rd) in zip(axes, RUNS.items()):
    col = np.loadtxt(rd / "colvar.dat")
    x, y = col[:, 3], col[:, 4]
    st = json.loads((rd / "state.json").read_text())
    m = st["sidecar"]["state"]["lanes"]["method"]["method"]
    b = st["sidecar"]["state"]["biases"][0]
    pf, eps, cut2 = opes_params(b)
    gx = np.linspace(b["grid_min"][0], b["grid_max"][0], b["grid_bin"][0] + 1)
    gy = np.linspace(b["grid_min"][1], b["grid_max"][1], b["grid_bin"][1] + 1)
    X, Y = np.meshgrid(gx, gy)
    F = -bias_V(np.c_[X.ravel(), Y.ravel()], m["kernels"], m["sum_weights"], m["zed"], pf, eps, cut2).reshape(X.shape)
    F = F / pf / KT
    # visited mask on the grid cells
    H2, _, _ = np.histogram2d(y, x, bins=[gy, gx])
    Fc = 0.25 * (F[:-1, :-1] + F[1:, :-1] + F[:-1, 1:] + F[1:, 1:])
    Fc = np.where(H2 > 0, Fc - Fc[H2 > 0].min(), np.nan)
    pc = ax.pcolormesh(gx, gy, Fc, cmap="viridis", vmin=0, vmax=np.nanpercentile(Fc, 99), shading="flat",
                       rasterized=True)
    ax.scatter(x[::5], y[::5], s=0.3, c="0.6", alpha=0.25, linewidths=0, rasterized=True)
    ax.axvline(0.355, color="w", ls="--", lw=0.8)
    lo, hi = np.percentile(y, [0.2, 99.8])
    ax.set_xlim(0.26, 0.42)
    ax.set_ylim(min(-1, lo - 1), hi + 1)
    ax.set_title(f"start {s}: {len(x) * 500 * 0.002 / 1000:.0f} ns, {len(m['kernels'])} kernels", fontsize=9)
    ax.set_xlabel("Leu434 d(N, CG) / nm")
    ax.text(0.30, 0.97, "g−", transform=ax.transAxes, ha="center", va="top", color="k", fontsize=8)
    ax.text(0.80, 0.97, "trans", transform=ax.transAxes, ha="center", va="top", color="k", fontsize=8)
axes[0].set_ylabel("ligand hydration nw")
fig.colorbar(pc, ax=axes, label="F (kT), OPES bias estimate", shrink=0.9)
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fes2d_HL.{ext}", dpi=300)
print("saved fes2d_HL.png / .pdf")
