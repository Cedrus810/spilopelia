"""V6 analysis (PLAN.md): WT-MetaD FES of each replica vs the exact F(x) = U_x(x) + C of DoubleWell2D(barrier=20).

E1 (bias): F1(s, t) = -gamma/(gamma-1) V(s, t), V = the exact sum of the deposited (stretched, truncated) kernels.
   Known systematic: a finite sigma smooths F, ~ sigma^2/2 F'' (0.8 kJ/mol at the well bottoms here); reported.
E2 (reweighting, main check): colvar samples (every 250 steps) after DISCARD_PS, weight exp(beta (V(x_t, t) - c(t)))
   with Tiwary-Parrinello c(t) = kT ln[ int e^{gamma beta V/(gamma-1)} ds / int e^{beta V/(gamma-1)} ds ];
   F2 = -kT ln(weighted histogram). V(x_t, t) uses the hills active at R_t (deposited at steps < t, contract §5 D1),
   linearly interpolated from a 0.0025 nm grid (error <= dx^2/8 |V''| ~ 5e-4 kJ/mol, negligible against kT).
A histogram estimates the bin average -kT ln <e^{-beta F}>_bin, not F at the bin centre; on the steep sides of the
region the two differ by ~ kT (dx^2/24) (beta F')^2 ~ 0.4 kJ/mol (dx 0.02, |F'| ~ 260 kJ/mol/nm). E2 is therefore
compared with the bin-averaged exact F (E2_reweight); the comparison with the centre values is kept as
E2_reweight_vs_centre to show the size of that effect.
Comparison region: U_x <= 30 kJ/mol (12 kT; both wells and the 20 kJ/mol barrier, |x| <~ 0.745 nm). The additive
constant of each estimate is removed by matching its mean over the region to the exact one. Across replicas: mean,
standard error SE = std / sqrt(n), z = (mean - exact) / SE per point. Power: the exact F of a 19 kJ/mol barrier
(1 kJ/mol wrong) against the 3 SE resolution. No pass / fail line (global rule §8).
Run: PYTHONPATH=src python experiments/2026-10-19_wtmetad_fes/v6_analyze.py [runs dir]  -> analysis.json
"""
import json
import os
import sys

import numpy as np

from om_sampling.models import DoubleWell2D
from om_sampling.sidecar.methods.metad import DP2CUTOFF, KB_PLUMED, STRETCH_A, STRETCH_B

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMA, GAMMA, TEMP, BARRIER = 0.05, 8.0, 300.0, 20.0
KT = KB_PLUMED * TEMP
BETA = 1.0 / KT
DISCARD_PS = 1000.0
UMAX = 30.0
S = np.linspace(-1.2, 1.2, 961)            # 0.0025 nm
BINS = np.arange(-0.80, 0.80 + 1e-9, 0.02)
CENTERS = 0.5 * (BINS[1:] + BINS[:-1])
E1_TIMES_PS = (2000.0, 4000.0, 8000.0)


def kernel(s, c, h):
    dp2 = 0.5 * ((s - c) / SIGMA) ** 2
    return np.where(dp2 < DP2CUTOFF, h * (STRETCH_A * np.exp(-dp2) + STRETCH_B), 0.0)


def c_of_t(v):
    a = BETA * v / (GAMMA - 1.0)
    m1, m2 = (GAMMA * a).max(), a.max()
    return KT * ((m1 + np.log(np.trapezoid(np.exp(GAMMA * a - m1), S))) - (m2 + np.log(np.trapezoid(np.exp(a - m2), S))))


def replica(d):
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#", ndmin=2)
    hills = [json.loads(l) for l in open(os.path.join(d, "sidecar", "hills.jsonl"))]
    hills = [h for h in hills if not h.get("missing")]
    steps, t_ps, x = rows[:, 0], rows[:, 1], rows[:, -1]
    v = np.zeros_like(S)
    k, c = 0, 0.0
    vx, ct = np.empty(len(x)), np.empty(len(x))
    e1 = {}
    for i in range(len(x)):
        while k < len(hills) and hills[k]["step"] < steps[i]:   # hill b acts from R_{b+1}
            v += kernel(S, hills[k]["center"][0], hills[k]["height"])
            k += 1
            c = None
        if c is None:
            c = c_of_t(v)
        vx[i] = np.interp(x[i], S, v)
        ct[i] = c
        for tt in E1_TIMES_PS:
            if tt not in e1 and t_ps[i] >= tt:
                e1[tt] = -GAMMA / (GAMMA - 1.0) * v.copy()
    keep = t_ps >= DISCARD_PS
    w = np.exp(BETA * (vx[keep] - ct[keep]) - np.max(BETA * (vx[keep] - ct[keep])))
    hist, _ = np.histogram(x[keep], bins=BINS, weights=w)
    with np.errstate(divide="ignore"):
        f2 = -KT * np.log(hist)
    return {"e1": {tt: np.interp(CENTERS, S, f) for tt, f in e1.items()}, "e2": f2, "t_end_ps": float(t_ps[-1]),
            "n_hills": len(hills), "x_range": (float(x.min()), float(x.max()))}


def compare(est, exact, region):
    """est: (n_rep, n_pts). Remove each replica's constant over the region, then mean / SE / z vs exact."""
    e = est[:, region]
    ok = np.all(np.isfinite(e), axis=0)
    e, ex = e[:, ok], exact[region][ok]
    e = e - (e.mean(axis=1, keepdims=True) - ex.mean())
    mean, se = e.mean(axis=0), e.std(axis=0, ddof=1) / np.sqrt(len(e))
    z = (mean - ex) / se
    return {"points": int(ok.sum()), "rmse_kJmol": float(np.sqrt(np.mean((mean - ex) ** 2))),
            "max_abs_dev_kJmol": float(np.max(np.abs(mean - ex))), "median_se_kJmol": float(np.median(se)),
            "max_se_kJmol": float(se.max()), "max_abs_z": float(np.max(np.abs(z))), "rms_z": float(np.sqrt(np.mean(z ** 2))),
            "x_of_max_abs_z": float(CENTERS[region][ok][np.argmax(np.abs(z))]),
            "x_of_max_abs_dev": float(CENTERS[region][ok][np.argmax(np.abs(mean - ex))]),
            "x": CENTERS[region][ok].tolist(), "mean_minus_exact": (mean - ex).tolist(), "se": se.tolist()}


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    dirs = sorted(os.path.join(runs, d) for d in os.listdir(runs) if d.startswith("r") and os.path.isdir(os.path.join(runs, d)))
    reps = [replica(d) for d in dirs]
    model = DoubleWell2D(barrier=BARRIER)
    exact = model.exact_fes_x(CENTERS)
    region = exact <= UMAX
    out = {"replicas": len(reps), "t_end_ps": [r["t_end_ps"] for r in reps], "n_hills": [r["n_hills"] for r in reps],
           "region": [float(CENTERS[region].min()), float(CENTERS[region].max())], "UMAX_kJmol": UMAX}
    fine = np.linspace(0, 1, 201)                                   # 201 points per bin
    exact_bin = np.array([-KT * np.log(np.mean(np.exp(-BETA * model.exact_fes_x(a + fine * (b - a)))))
                          for a, b in zip(BINS[:-1], BINS[1:])])
    e2 = np.array([r["e2"] for r in reps])
    out["E2_reweight"] = compare(e2, exact_bin, region)
    out["E2_reweight_vs_centre"] = compare(e2, exact, region)
    for tt in E1_TIMES_PS:
        if all(tt in r["e1"] for r in reps):
            out[f"E1_bias_{int(tt)}ps"] = compare(np.array([r["e1"][tt] for r in reps]), exact, region)
    wrong = DoubleWell2D(barrier=BARRIER - 1.0).exact_fes_x(CENTERS)
    d = (wrong - exact)[region]
    out["power_barrier_19_vs_20_max_abs_kJmol"] = float(np.max(np.abs(d - d.mean())))
    sm = 0.5 * SIGMA ** 2 * 8 * BARRIER / 0.5 ** 2
    out["E1_expected_smoothing_at_wells_kJmol"] = sm
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k}: points {v['points']}, RMSE {v['rmse_kJmol']:.3f}, max |dev| {v['max_abs_dev_kJmol']:.3f} kJ/mol, "
                  f"median SE {v['median_se_kJmol']:.3f}, max |z| {v['max_abs_z']:.2f} (x {v['x_of_max_abs_z']:+.2f}), "
                  f"rms z {v['rms_z']:.2f}; max |dev| at x {v['x_of_max_abs_dev']:+.2f}")
        elif k not in ("t_end_ps", "n_hills"):
            print(f"{k}: {v}")
    print(f"t_end_ps {sorted(set(out['t_end_ps']))}, hills per replica {min(out['n_hills'])}..{max(out['n_hills'])}")


if __name__ == "__main__":
    main()
