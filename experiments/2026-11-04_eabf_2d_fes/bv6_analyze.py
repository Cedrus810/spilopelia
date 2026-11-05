"""B-V6 analysis (docs/design_abf_2d.md §5): two-CV CZAR of each eABF replica vs the exact F(x, y) = U(x, y) + C of
MullerBrown2D. The 2D twin of experiments/2026-10-20_eabf_fes/av4_analyze.py.

From each replica's final Sidecar state (the CZAR grid over (x, y), 28 x 27 bins of 0.05 nm):
  1. gradient (no integration): the CZAR gradient per bin (EABF2DMethod.czar_gradient = PLUMED's estimator) vs the
     exact grad U at the bin centre, both components;
  2. FES: czar_fes_2d (GradientIntegrator on the bins with >= MIN_COUNT samples) vs the exact U at the bin-edge nodes,
     each replica's constant aligned over the region;
  3. naive ABF over lambda: its gradient vs grad U, reported only (biased for finite kappa).
Region: bins (nodes) whose exact U <= Umin + UMAX and, for the gradient, bins sampled (>= MIN_COUNT) by every replica;
for the FES, nodes finite in every replica. Statistics across replicas: mean, SE = std / sqrt(n), z = (mean - exact) /
SE, RMSE, rms z (as V6 / O-V4 / A-V4). Power: the same numbers for the exact surface scaled by 1.04 (its highest
saddle above minimum A moves by about +1.06 kJ/mol): an error of that size must stand out from the SE.
No pass / fail line (global rule §8). The bin-centre comparison carries the O(width^2) error of the bin average and of
the log-count stencil; it is not subtracted.
Run: PYTHONPATH=src python experiments/2026-11-04_eabf_2d_fes/bv6_analyze.py [runs dir] [seg] -> analysis.json in the
runs dir's parent (or next to the given dir)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bv6_run import GX, GY, TEMP, config  # noqa: E402
from om_sampling.models import MullerBrown2D  # noqa: E402
from om_sampling.sidecar.methods.eabf import EABFMethod, czar_fes_2d  # noqa: E402

UMAX, MIN_COUNT, SCALE_CTRL = 25.0, 1, 1.04
MB = MullerBrown2D()
WX, WY = (GX[1] - GX[0]) / GX[2], (GY[1] - GY[0]) / GY[2]
CX, CY = GX[0] + WX * (np.arange(GX[2]) + 0.5), GY[0] + WY * (np.arange(GY[2]) + 0.5)
EX, EY = np.linspace(GX[0], GX[1], GX[2] + 1), np.linspace(GY[0], GY[1], GY[2] + 1)


def _ij(flat, comps=None):
    a = np.asarray(flat, dtype=np.float64)
    return a.reshape(GY[2], GX[2]).T if comps is None else a.reshape(GY[2], GX[2], comps).transpose(1, 0, 2)


def replica(d, seg):
    st = json.load(open(os.path.join(d, "state.json")))
    m = EABFMethod(config(seg), {})
    m.load(st["sidecar"]["state"]["lanes"]["method"]["method"])
    fes, _ = czar_fes_2d(m, MIN_COUNT)
    return {"step": st["step"], "czar": _ij(np.array(m.czar_gradient()).ravel(), 2),
            "abf": _ij(np.array(m.abf_gradient()).ravel(), 2), "zc": _ij(m.czar.counts), "ac": _ij(m.abf.counts),
            "fes": fes, "samples": m.n_samples}


def stats(est, exact):
    mean = est.mean(axis=0)
    se = est.std(axis=0, ddof=1) / np.sqrt(len(est))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (mean - exact) / se, np.nan)   # SE 0 (identical replicas): no z
    return {"points": int(exact.size), "rmse": float(np.sqrt(np.mean((mean - exact) ** 2))),
            "max_abs_dev": float(np.abs(mean - exact).max()), "median_se": float(np.median(se)),
            "rms_z": float(np.sqrt(np.nanmean(z ** 2))), "max_abs_z": float(np.nanmax(np.abs(z))),
            "points_without_z": int(np.isnan(z).sum())}


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    seg = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs)
                   if d.startswith("r") and os.path.exists(os.path.join(runs, d, "state.json"))),
                  key=lambda p: int(os.path.basename(p)[1:]))
    reps = [replica(d, seg) for d in dirs]
    n = len(reps)
    out = {"replicas": n, "steps": [r["step"] for r in reps], "samples": [r["samples"] for r in reps],
           "umax_kJmol": UMAX, "min_count": MIN_COUNT}
    Umin = float(MB.energy_xy(*np.meshgrid(np.linspace(GX[0], GX[1], 561), np.linspace(GY[0], GY[1], 541),
                                           indexing="ij")).min())
    # 1. gradient at bin centres
    BX, BY = np.meshgrid(CX, CY, indexing="ij")
    ucen = MB.energy_xy(BX, BY) - Umin
    gx, gy = MB.gradient_xy(BX, BY)
    sampled = np.all(np.stack([r["zc"] >= MIN_COUNT for r in reps]), axis=0)
    reg = (ucen <= UMAX) & sampled
    out["gradient_region_bins"] = int(reg.sum())
    out["gradient_region_bins_without_sampling_mask"] = int((ucen <= UMAX).sum())
    if n >= 2 and reg.any():
        for name, key in (("czar", "czar"), ("naive_abf", "abf")):
            est = np.stack([np.concatenate([r[key][..., 0][reg], r[key][..., 1][reg]]) for r in reps])
            exact = np.concatenate([gx[reg], gy[reg]])
            out[f"gradient_{name}"] = stats(est, exact)
            if name == "czar":
                out["gradient_czar_vs_control_x1.04"] = stats(est, SCALE_CTRL * exact)
        out["gradient_counts_min_in_region"] = int(min(r["zc"][reg].min() for r in reps))
    # 2. FES at nodes
    NX, NY = np.meshgrid(EX, EY, indexing="ij")
    unode = MB.energy_xy(NX, NY) - Umin
    finite = np.all(np.stack([np.isfinite(r["fes"]) for r in reps]), axis=0)
    nreg = (unode <= UMAX) & finite
    out["fes_region_nodes"] = int(nreg.sum())
    if n >= 2 and nreg.any():
        exact = unode[nreg]
        est = np.stack([r["fes"][nreg] - (r["fes"][nreg].mean() - exact.mean()) for r in reps])
        out["fes_czar"] = stats(est, exact)
        ctrl = SCALE_CTRL * exact
        est_c = np.stack([e - (e.mean() - ctrl.mean()) for e in est])
        out["fes_czar_vs_control_x1.04"] = stats(est_c, ctrl)
        out["control_saddle_shift_kJmol"] = float((SCALE_CTRL - 1) * (MB.energy_xy(-0.411, 0.312) - Umin))
    path = os.path.join(os.path.dirname(os.path.abspath(runs)), "analysis.json") if len(sys.argv) <= 1 else \
        os.path.join(os.path.abspath(runs), "analysis.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
