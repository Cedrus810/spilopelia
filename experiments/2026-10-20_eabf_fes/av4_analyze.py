"""A-V4 analysis (PLAN.md): CZAR FES of each eABF replica vs the exact F(x) of DoubleWell2D(barrier=20).

From each replica's final Sidecar state (state.json: the CZAR grid over xi and the ABF grid over lambda, 96 bins of
0.025 nm on [-1.2, 1.2]):
  CZAR: dA/dxi per bin = -sum / count - kT d ln count / dxi (EABFMethod.czar_gradient, PLUMED's estimator); the PMF at
        the bin edges by cumulative integration (PLUMED write1DPMF); compared with the exact F at the edges.
  naive ABF: -sum / count over lambda, integrated the same way; reported only (biased for finite kappa).
Region: edges with exact U_x <= 30 kJ/mol (12 kT), and only edges between bins sampled by every replica. Each replica's
constant is aligned over the region; mean, SE = std / sqrt(n), z = (mean - exact) / SE, RMSE (as V6 / O-V4); power:
the exact F of a 19 kJ/mol barrier. No pass / fail line (global rule §8). (A first version also printed a stencil-error
estimate of d ln rho from the exact unbiased F''' (138 kJ/mol/nm); that was wrong: CZAR differentiates the biased
density, so the estimate was removed, 2026-10-20.)
Run: PYTHONPATH=src python experiments/2026-10-20_eabf_fes/av4_analyze.py [runs dir] -> analysis.json next to runs dir
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from av4_run import GRID, TEMP, config  # noqa: E402
from om_sampling.models import DoubleWell2D  # noqa: E402
from om_sampling.sidecar.methods.eabf import EABFMethod  # noqa: E402

UMAX, BARRIER = 30.0, 20.0


def replica(d, seg):
    st = json.load(open(os.path.join(d, "state.json")))
    m = EABFMethod(config(seg), {})
    m.load(st["sidecar"]["state"]["lanes"]["method"]["method"])
    return {"step": st["step"], "czar_pmf": np.array(m.czar_pmf()), "abf_pmf": np.concatenate(
        [[0.0], np.cumsum(np.array(m.abf_gradient()) * m.axis.width)]), "zc": np.array(m.czar.counts),
            "ac": np.array(m.abf.counts), "kbt": m.kbt, "width": m.axis.width}


def compare(est, exact, region):
    e = est[:, region]
    e = e - (e.mean(axis=1, keepdims=True) - exact[region].mean())
    mean, se = e.mean(axis=0), e.std(axis=0, ddof=1) / np.sqrt(len(e))
    z = (mean - exact[region]) / se
    edges = EDGES[region]
    return {"points": int(region.sum()), "rmse_kJmol": float(np.sqrt(np.mean((mean - exact[region]) ** 2))),
            "max_abs_dev_kJmol": float(np.abs(mean - exact[region]).max()), "median_se_kJmol": float(np.median(se)),
            "rms_z": float(np.sqrt(np.mean(z ** 2))), "max_abs_z": float(np.abs(z).max()),
            "x_of_max_abs_z": float(edges[np.argmax(np.abs(z))]),
            "x_of_max_abs_dev": float(edges[np.argmax(np.abs(mean - exact[region]))]),
            "x": edges.tolist(), "mean_minus_exact": (mean - exact[region]).tolist(), "se": se.tolist()}


EDGES = np.linspace(GRID[0], GRID[1], GRID[2] + 1)


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    seg = int(os.environ.get("AV4_SEG", 50))
    dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs)
                   if d.startswith("r") and os.path.isdir(os.path.join(runs, d))), key=lambda p: int(p.split("r")[-1]))
    reps = [replica(d, seg) for d in dirs]
    model = DoubleWell2D(barrier=BARRIER)
    exact = model.exact_fes_x(EDGES)
    zc = np.array([r["zc"] for r in reps])
    sampled_bins = np.all(zc > 0, axis=0)
    sampled_edges = np.zeros(len(EDGES), bool)
    sampled_edges[1:-1] = sampled_bins[:-1] & sampled_bins[1:]
    region = (exact <= UMAX) & sampled_edges
    out = {"replicas": len(reps), "steps": [r["step"] for r in reps],
           "czar_counts_per_replica_min_in_region_bins": int(zc[:, (exact[:-1] <= UMAX) & (exact[1:] <= UMAX)].min()),
           "region": [float(EDGES[region].min()), float(EDGES[region].max())] if region.any() else None,
           "UMAX_kJmol": UMAX}
    if len(reps) > 1 and region.sum() > 2:
        out["CZAR"] = compare(np.array([r["czar_pmf"] for r in reps]), exact, region)
        out["naive_ABF_over_lambda"] = compare(np.array([r["abf_pmf"] for r in reps]), exact, region)
        wrong = DoubleWell2D(barrier=BARRIER - 1.0).exact_fes_x(EDGES)[region] - exact[region]
        out["power_barrier_19_vs_20_max_abs_kJmol"] = float(np.abs(wrong - wrong.mean()).max())
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(runs)), "analysis.json"), "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k}: points {v['points']}, RMSE {v['rmse_kJmol']:.3f}, max |dev| {v['max_abs_dev_kJmol']:.3f} "
                  f"kJ/mol (x {v['x_of_max_abs_dev']:+.3f}), median SE {v['median_se_kJmol']:.3f}, rms z "
                  f"{v['rms_z']:.2f}, max |z| {v['max_abs_z']:.2f} (x {v['x_of_max_abs_z']:+.3f})")
        elif isinstance(v, list) and len(v) > 4:
            print(f"{k}: {min(v)}..{max(v)}")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
