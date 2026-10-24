"""S-V2 offset, step T1 offline (docs/STATUS.md todo T1, user 2026-10-22): separate the mean-force estimate from the
string update using the existing log only.
  1. per plateau iteration k and image i: residual b = g_meas(z_k,i) - grad W_kappa(z_k,i), g_meas = kappa (z - <theta>)
     as logged, the exact gradient by quadrature at the same z (sv2_reference.grad_wk); mean over the plateau, SE from
     the integrated autocorrelation time; components along the reference normal / tangent; as a <theta> shift -b/kappa;
  2. quadrature accuracy: grad W_kappa with 61 vs 121 points per axis at the averaged images;
  3. does the force bias explain the path offset? zero-temperature reference string (same N, h, reparametrization) on
     grad W_kappa + b_i (b_i the measured mean residual of image i, held constant): its offset from the unbiased
     reference vs the run's averaged offset.
Run: PYTHONPATH=src python experiments/2026-10-21_string/sv2_force_residual.py [FIRST]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sv2_analyze as A  # noqa: E402
import sv2_reference as R  # noqa: E402
from om_sampling.sidecar.methods import string_method as S  # noqa: E402


def tau_int(x):
    """integrated autocorrelation time (Sokal window c = 5), as sv2_autocorr.py."""
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    acf = np.fft.irfft(f * np.conj(f))[:len(x)]
    acf /= acf[0]
    t = 0.5
    for m in range(1, len(x)):
        t += acf[m]
        if m >= 5 * t:
            break
    return t


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 75
    recs = [json.loads(l) for l in open(os.path.join(HERE, "sv2_run", "sidecar", "string.jsonl"))]
    ref = json.load(open(os.path.join(HERE, "sv2_reference_k2000_n16.json")))
    kappa, zr = ref["kappa"], np.array(ref["string"])
    n = len(zr)
    sel = [r for r in recs if r["iteration"] >= first]
    res = []
    for r in sel:
        z = np.array(r["z"])
        res.append(np.array(r["grad"]) - R.grad_wk(z, kappa))
    res = np.array(res)                                             # (iters, images, 2)
    tan = A._tangents(zr)
    nor = np.stack([-tan[:, 1], tan[:, 0]], axis=1)                 # left normal (sign as A._signed_normal)
    bn, bt = (res * nor[None]).sum(2), (res * tan[None]).sum(2)
    m = len(sel)
    print(f"1. mean-force residual b = g_meas - grad W_k at the same centre, iterations {first}-{sel[-1]['iteration']} "
          f"(n = {m}); kJ/mol/nm; <theta> shift = -b / kappa")
    print(f"  {'img':>3} {'b_normal':>9} {'SE':>7} {'z':>6} {'tau':>5} {'b_tang':>9} {'SE':>7} {'z':>6} "
          f"{'dtheta_n nm':>12} {'sd(b_n)/it':>10}")
    stats = []
    for i in range(n):
        row = []
        for x in (bn[:, i], bt[:, i]):
            t = tau_int(x)
            se = x.std(ddof=1) * np.sqrt(2 * t / m)
            row += [x.mean(), se, x.mean() / se, t]
        stats.append(row)
        print(f"  {i:3d} {row[0]:9.3f} {row[1]:7.3f} {row[2]:6.2f} {row[3]:5.1f} {row[4]:9.3f} {row[5]:7.3f} "
              f"{row[6]:6.2f} {-row[0] / kappa:12.6f} {bn[:, i].std(ddof=1):10.2f}")
    stats = np.array(stats)
    print(f"  normal: rms z {np.sqrt((stats[:, 2] ** 2).mean()):.2f}, max |z| {np.abs(stats[:, 2]).max():.2f}; "
          f"tangential: rms z {np.sqrt((stats[:, 6] ** 2).mean()):.2f}, max |z| {np.abs(stats[:, 6]).max():.2f}")
    allz = np.concatenate([stats[:, 2], stats[:, 6]])
    print(f"  all 32 components: rms z {np.sqrt((allz ** 2).mean()):.2f} (1 expected for no bias)")

    zbar = np.array([r["z"] for r in sel]).mean(0)
    g61 = R.grad_wk(zbar, kappa, 61)
    g121 = R.grad_wk(zbar, kappa, 121)
    print(f"\n2. quadrature: max |grad W_k(61) - grad W_k(121)| at the averaged images {np.abs(g61 - g121).max():.2e} "
          f"kJ/mol/nm (vs the residual SEs above)")

    b = res.mean(0)
    z = zr.copy()
    h = 0.3 / kappa
    mI = np.array([np.eye(2)] * n)
    for _ in range(4000):
        zn = S.iterate(z, R.grad_wk(z, kappa) + b, mI, h, [1, 1], [0, 0])
        disp = float(np.abs(zn - z).max())
        z = zn
    pred_n, _ = A._offsets(z, zr)
    run_n, _ = A._offsets(zbar, zr)
    an = json.load(open(os.path.join(HERE, "sv2_run", "analysis.json")))
    run_se = np.array(an["normal_se"]) if an.get("first") == first else np.full(n, np.nan)
    print(f"\n3. reference string on grad W_k + b (4000 iterations from the reference, last displacement {disp:.1e} nm): "
          f"predicted vs observed normal offset, nm")
    print(f"  {'img':>3} {'predicted':>10} {'observed':>10} {'obs SE':>8} {'(obs-pred)/SE':>14}")
    for i in range(n):
        print(f"  {i:3d} {pred_n[i]:10.5f} {run_n[i]:10.5f} {run_se[i]:8.5f} {(run_n[i] - pred_n[i]) / run_se[i]:14.2f}")
    dz = (run_n - pred_n) / run_se
    print(f"  observed vs unbiased reference: rms z {np.sqrt(((run_n / run_se) ** 2).mean()):.2f}; observed vs force-bias "
          f"prediction: rms z {np.sqrt((dz ** 2).mean()):.2f} (the prediction's own error from b's SE is not included)")
    json.dump({"first": first, "b_mean": b.tolist(), "b_normal": stats[:, :4].tolist(), "b_tangential": stats[:, 4:].tolist(),
               "predicted_normal": pred_n.tolist(), "observed_normal": run_n.tolist(), "observed_se": run_se.tolist()},
              open(os.path.join(HERE, "sv2_run", "force_residual.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
