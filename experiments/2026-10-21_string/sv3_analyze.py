"""S-V3 analysis (SV3_PLAN.md, docs/STATUS.md T2): polar-CV string vs the MFEP of W_kappa with the correct metric M~
and with M = I/m (both in sv3_reference.json, exact quadrature on the run's 3D model). Distances are measured in the xy
plane (nm), so the two references' separation is physical.
  1. per iteration: rms / max distance of the string (as xy points) to each reference polyline (plateau, no threshold);
  2. string averaged (in (r, phi)) over iterations >= --first: per image the distance to both reference polylines; the
     fixed-normal offset (z_i - ref_i) . n_i from its own reference (--own: correct for the readout-metric run,
     identity for the --wrong-metric run) with block SE. T1 found the block SE of S-V2 ~2x too small (soft modes);
     it is only used here next to a separation of order 0.06 nm;
  3. mean-force residual at the logged centres: kappa (z - <theta>) vs the exact gradient by 3D quadrature;
  4. free energy along the string vs the same trapezoid rule on the exact gradient at the averaged string.
No pass line. Writes <run>/analysis.json.
Run: PYTHONPATH=src python experiments/2026-10-21_string/sv3_analyze.py --run DIR --first K [--own correct|identity]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sv2_analyze as A  # noqa: E402  (_tangents, _blocks)
import sv3_reference as R  # noqa: E402
from om_sampling.sidecar.methods import string_method as S  # noqa: E402

PER = [0.0, 2 * np.pi]


def _poly_dist(p, path):
    best = np.inf
    for k in range(len(path) - 1):
        a, b = path[k], path[k + 1]
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * (b - a) - p)))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--own", choices=("correct", "identity"), default="correct")
    ap.add_argument("--ref", default=os.path.join(HERE, "sv3_reference.json"))
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    P, a0, kappa, kz = np.array(ref["P"]), ref["alpha0"], np.array(ref["kappa"]), ref["kz"]
    xy_ref = {m: np.array(ref[m]["xy"]) for m in ("correct", "identity")}
    recs = [json.loads(l) for l in open(os.path.join(a.run, "sidecar", "string.jsonl"))]
    n = len(xy_ref["correct"])
    fixed = "metric_readout" in recs[0]
    print(f"run {a.run}: {len(recs)} iterations, {n} images; metric used: {'fixed ' + str(recs[0]['metric'][0]) if fixed else 'readout'}; "
          f"own reference: {a.own}")

    def xy(z):
        return R.to_xy(np.asarray(z), P, a0)

    print("\n1. per iteration: distance of the string (xy) to the reference polylines, nm")
    print(f"  {'it':>4} {'displ':>8} {'rms to correct':>15} {'max':>8} {'rms to M=I':>11} {'max':>8}")
    trace = []
    for r in recs:
        q = xy(r["z"])
        dc = np.array([_poly_dist(p, xy_ref["correct"]) for p in q])
        di = np.array([_poly_dist(p, xy_ref["identity"]) for p in q])
        trace.append((r["iteration"], r["displacement"], float(np.sqrt((dc ** 2).mean())), float(dc.max()),
                      float(np.sqrt((di ** 2).mean())), float(di.max())))
    for t in trace:
        if t[0] % a.every == 0 or t[0] == trace[-1][0]:
            print(f"  {t[0]:4d} {t[1]:8.5f} {t[2]:15.5f} {t[3]:8.5f} {t[4]:11.5f} {t[5]:8.5f}")

    sel = [r for r in recs if r["iteration"] >= a.first]
    if len(sel) < a.blocks:
        raise SystemExit(f"only {len(sel)} iterations >= {a.first}")
    zs = np.array([S.unwrap_path(np.array(r["z"]), PER) for r in sel])
    zbar, _, zb = A._blocks(zs, a.blocks)
    q = xy(zbar)
    own = xy_ref[a.own]
    tan = A._tangents(own)
    nor = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
    fn = ((q - own) * nor).sum(1)
    fn_b = np.array([((xy(b) - own) * nor).sum(1) for b in zb])
    fn_se = fn_b.std(0, ddof=1) / np.sqrt(a.blocks)
    dc = np.array([_poly_dist(p, xy_ref["correct"]) for p in q])
    di = np.array([_poly_dist(p, xy_ref["identity"]) for p in q])
    sep = np.array([_poly_dist(p, xy_ref["correct"]) for p in xy_ref["identity"]])
    print(f"\n2. string averaged over iterations {sel[0]['iteration']}-{sel[-1]['iteration']} ({len(sel)}), "
          f"{a.blocks} blocks; xy distances in nm")
    print(f"  {'img':>3} {'r':>7} {'phi':>7} {'to correct':>11} {'to M=I':>8} {'refs apart':>11} "
          f"{'fixed-normal (own)':>19} {'SE':>8} {'z':>6}")
    for i in range(n):
        print(f"  {i:3d} {zbar[i, 0]:7.4f} {zbar[i, 1]:7.4f} {dc[i]:11.5f} {di[i]:8.5f} {sep[i]:11.5f} {fn[i]:19.5f} "
              f"{fn_se[i]:8.5f} {fn[i] / fn_se[i]:6.2f}")
    inner = slice(1, n - 1)
    print(f"  to correct: max {dc.max():.5f}, rms {np.sqrt((dc ** 2).mean()):.5f}; to M=I: max {di.max():.5f}, rms "
          f"{np.sqrt((di ** 2).mean()):.5f}; references apart: max {sep.max():.5f} nm")
    print(f"  fixed-normal offset from own reference, interior images: rms {np.sqrt((fn[inner] ** 2).mean()):.5f} nm, "
          f"rms z (block SE) {np.sqrt(((fn / fn_se)[inner] ** 2).mean()):.2f}")

    print("\n3. mean-force residual b = kappa (z - <theta>) - grad W_k(z) at the logged centres (3D quadrature)")
    res = []
    for r in sel:
        z = np.array(r["z"])
        mean, _, _ = R.restrained3d(z, kappa, P, a0, kz)
        res.append(np.array(r["grad"]) - kappa * S.wrap(z - mean, PER))
    res = np.array(res)
    b, b_se, _ = A._blocks(res, a.blocks)
    zb_ = (b / b_se).ravel()
    print(f"  per component (r: kJ/mol/nm, phi: kJ/mol/rad), {a.blocks}-block SE: rms z {np.sqrt((zb_ ** 2).mean()):.2f}, "
          f"max |z| {np.abs(zb_).max():.2f} over {zb_.size} components; |b| max r {np.abs(b[:, 0]).max():.3f}, phi "
          f"{np.abs(b[:, 1]).max():.3f}")

    fs = np.array([r["free_energy"] for r in sel])
    fbar, fse, _ = A._blocks(fs, a.blocks)
    mean_q, _, _ = R.restrained3d(zbar, kappa, P, a0, kz)
    trap = S.profile(zbar, kappa * S.wrap(zbar - mean_q, PER))
    zt = (fbar - trap)[1:] / fse[1:]
    print(f"\n4. profile vs trapezoid of the exact gradient on the averaged string: rms z {np.sqrt((zt ** 2).mean()):.2f}, "
          f"max |z| {np.abs(zt).max():.2f}; barrier {fbar.max():.3f} +- {fse[int(np.argmax(fbar))]:.3f} vs {trap.max():.3f}; "
          f"references (trapezoid): correct {max(ref['correct']['profile']):.3f}, M=I {max(ref['identity']['profile']):.3f}")
    json.dump({"run": a.run, "first": a.first, "own": a.own, "trace": trace, "z_mean": zbar.tolist(),
               "xy_mean": q.tolist(), "dist_correct": dc.tolist(), "dist_identity": di.tolist(), "refs_apart": sep.tolist(),
               "fixed_normal": fn.tolist(), "fixed_normal_se": fn_se.tolist(), "force_residual": b.tolist(),
               "force_residual_se": b_se.tolist(), "free_energy": fbar.tolist(), "free_energy_se": fse.tolist(),
               "trapezoid_exact": trap.tolist()}, open(os.path.join(a.run, "analysis.json"), "w"), indent=1)
    print(f"\nwrote {os.path.join(a.run, 'analysis.json')}")


if __name__ == "__main__":
    main()
