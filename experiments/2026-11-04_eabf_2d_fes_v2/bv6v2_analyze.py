"""B-V6 v2 analysis (2026-11-04): two-CV CZAR of each eABF replica vs the exact F = U + C of surface.py.
As ../2026-11-04_eabf_2d_fes/bv6_analyze.py, plus the stencil's own limit:
  1. CZAR gradient per bin vs (a) grad U at the bin centre and (b) the limit of PLUMED's CZAR stencil for the unbiased
     distribution with infinite sampling (the discretisation part alone; with the ABF bias active the actual limit
     differs, so (b) is a reference for the size of the discretisation error, not an exact expectation);
  2. FES (czar_fes_2d over one mask common to all replicas, bins with >= FES_MIN_COUNT = 5 samples in each;
     changed 2026-11-04 from per-replica masks with >= 1, see RESULTS) vs U at the nodes, constants aligned;
  3. naive ABF over lambda: reported only.
Region: U <= Umin + UMAX (12 kJ/mol), sampled by every replica. Statistics across replicas: mean, SE, z, RMSE, rms z.
Power: the exact surface with the barrier raised by exactly 1 kJ/mol (B 10 -> 11). No pass / fail line (§8).
Run: PYTHONPATH=src python experiments/2026-11-04_eabf_2d_fes_v2/bv6v2_analyze.py [runs dir] [seg]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import surface  # noqa: E402
from bv6v2_run import GX, GY, TEMP, config  # noqa: E402
from om_sampling.sidecar.methods.eabf import EABFMethod, czar_fes_2d  # noqa: E402

UMAX, MIN_COUNT, KT = 12.0, 1, 0.0083144621 * 300.0
FES_MIN_COUNT = 5   # FES over one mask common to all replicas (czar_fes_2d with a list); 5 picked after trying 1 and 5
W = (GX[1] - GX[0]) / GX[2]
CX, CY = GX[0] + W * (np.arange(GX[2]) + 0.5), GY[0] + W * (np.arange(GY[2]) + 0.5)
EX, EY = np.linspace(GX[0], GX[1], GX[2] + 1), np.linspace(GY[0], GY[1], GY[2] + 1)


def _ij(flat, comps=None):
    a = np.asarray(flat, dtype=np.float64)
    return a.reshape(GY[2], GX[2]).T if comps is None else a.reshape(GY[2], GX[2], comps).transpose(1, 0, 2)


def replica(d, seg):
    st = json.load(open(os.path.join(d, "state.json")))
    m = EABFMethod(config(seg), {})
    m.load(st["sidecar"]["state"]["lanes"]["method"]["method"])
    fes, _ = czar_fes_2d(m, MIN_COUNT)   # per-replica mask (the original analysis; diagnosis scripts use it)
    return {"method": m, "fes": fes, "step": st["step"], "czar": _ij(np.array(m.czar_gradient()).ravel(), 2),
            "abf": _ij(np.array(m.abf_gradient()).ravel(), 2), "zc": _ij(m.czar.counts),
            "samples": m.n_samples}


def stencil_limit(q=16):
    xs = GX[0] + (np.arange(GX[2] * q) + 0.5) * W / q
    ys = GY[0] + (np.arange(GY[2] * q) + 0.5) * W / q
    U = surface.energy_xy(*np.meshgrid(xs, ys, indexing="ij"))
    lc = np.log(np.exp(-(U - U.min()) / KT).reshape(GX[2], q, GY[2], q).sum(axis=(1, 3)))
    out = np.zeros((GX[2], GY[2], 2))
    for ax in (0, 1):
        L = np.moveaxis(lc, ax, 0)
        D = np.zeros_like(L)
        D[1:-1] = (L[2:] - L[:-2]) / (2 * W)
        D[0] = (-L[2] + 4 * L[1] - 3 * L[0]) / (2 * W)
        D[-1] = (3 * L[-1] - 4 * L[-2] + L[-3]) / (2 * W)
        out[..., ax] = -KT * np.moveaxis(D, 0, ax)
    return out


def stats(est, ref):
    mean = est.mean(axis=0)
    se = est.std(axis=0, ddof=1) / np.sqrt(len(est))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (mean - ref) / se, np.nan)
    return {"points": int(ref.size), "rmse": float(np.sqrt(np.mean((mean - ref) ** 2))),
            "max_abs_dev": float(np.abs(mean - ref).max()), "median_se": float(np.median(se)),
            "rms_z": float(np.sqrt(np.nanmean(z ** 2))), "max_abs_z": float(np.nanmax(np.abs(z))),
            "points_without_z": int(np.isnan(z).sum())}


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    seg = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs)
                   if d.startswith("r") and os.path.exists(os.path.join(runs, d, "state.json"))),
                  key=lambda p: int(os.path.basename(p)[1:]))
    reps = [replica(d, seg) for d in dirs]
    fes_all, _ = czar_fes_2d([r["method"] for r in reps], FES_MIN_COUNT)
    for r, f in zip(reps, fes_all):
        r["fes"] = f                       # the main FES comparison uses the common mask
    out = {"replicas": len(reps), "fes_min_count_common_mask": FES_MIN_COUNT, "steps": sorted({r["step"] for r in reps}), "umax_kJmol": UMAX,
           "min_count": MIN_COUNT, "grid": [GX, GY]}
    BX, BY = np.meshgrid(CX, CY, indexing="ij")
    fine = np.linspace(-2, 2, 2001)
    umin = float(surface.energy_xy(*np.meshgrid(fine, fine, indexing="ij")).min())
    ucen = surface.energy_xy(BX, BY) - umin
    gx, gy = surface.gradient_xy(BX, BY)
    lim = stencil_limit()
    zc = np.stack([r["zc"] for r in reps])
    reg = (ucen <= UMAX) & np.all(zc >= MIN_COUNT, axis=0)
    out["gradient_region_bins"], out["region_bins_without_sampling_mask"] = int(reg.sum()), int((ucen <= UMAX).sum())
    out["region_counts_min_over_replicas_median"] = int(np.median(zc.min(axis=0)[ucen <= UMAX]))
    if len(reps) >= 2 and reg.any():
        exact = np.concatenate([gx[reg], gy[reg]])
        limv = np.concatenate([lim[..., 0][reg], lim[..., 1][reg]])
        for name, key in (("czar", "czar"), ("naive_abf", "abf")):
            est = np.stack([np.concatenate([r[key][..., 0][reg], r[key][..., 1][reg]]) for r in reps])
            out[f"gradient_{name}_vs_exact"] = stats(est, exact)
            if name == "czar":
                out["gradient_czar_vs_unbiased_stencil_limit"] = stats(est, limv)
        out["unbiased_stencil_limit_vs_exact_rmse"] = float(np.sqrt(np.mean((limv - exact) ** 2)))
    NX, NY = np.meshgrid(EX, EY, indexing="ij")
    unode = surface.energy_xy(NX, NY) - umin
    finite = np.all(np.stack([np.isfinite(r["fes"]) for r in reps]), axis=0)
    nreg = (unode <= UMAX) & finite
    out["fes_region_nodes"] = int(nreg.sum())
    if len(reps) >= 2 and nreg.any():
        exact = unode[nreg]
        est = np.stack([r["fes"][nreg] - (r["fes"][nreg].mean() - exact.mean()) for r in reps])
        out["fes_czar_vs_exact"] = stats(est, exact)
        b0 = surface.B
        surface.B = b0 + 1.0                       # control: barrier raised by exactly 1 kJ/mol
        ctrl = surface.energy_xy(NX, NY)[nreg] - umin
        surface.B = b0
        est_c = np.stack([e - (e.mean() - ctrl.mean()) for e in est])
        out["fes_czar_vs_control_barrier_plus_1"] = stats(est_c, ctrl)
    path = os.path.join(os.path.abspath(runs), "..", "analysis.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
