"""S-V2 offset, step T1 offline, part 2: the standard error of the string offset propagated from the mean-force
statistics. The plateau-mean residual b (sv2_force_residual.py, consistent with zero) reproduces the observed offset
when added to the reference string; if the offset is sampling noise, its SE is J SE_b, J = d(normal offset of the
fixed point)/d(constant force bias), by finite differences on the zero-temperature reference string (same N, h,
reparametrization). Offsets are fixed-normal projections (z_i - zr_i) . n_i (n_i the reference normal at image
i): the signed distance to the polyline is not differentiable at its vertices, where the interior images sit (a first
version with it failed the linearity check, 3.3e-3 nm). End images excluded from the summary. Assumes the 32 components of b independent (per-iteration residuals have tau ~ 0.5 iterations;
cross-correlations not estimated). Linearity checked: J b vs the nonlinear prediction of sv2_force_residual.py.
Run: PYTHONPATH=src python experiments/2026-10-21_string/sv2_offset_se.py   (after sv2_force_residual.py)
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

ITERS = 800     # from the reference; slowest mode e-folds in ~20 iterations (S-V2 transient)
EPS = 1.0       # kJ/mol/nm per bias component (offsets stay ~1e-3 nm: linear regime)


def fixed_normal(z, zr, nor):
    return ((z - zr) * nor).sum(1)


def fixed_point(zr, kappa, b):
    z = zr.copy()
    h, m = 0.3 / kappa, np.array([np.eye(2)] * len(zr))
    for _ in range(ITERS):
        zn = S.iterate(z, R.grad_wk(z, kappa) + b, m, h, [1, 1], [0, 0])
        disp = float(np.abs(zn - z).max())
        z = zn
    return z, disp


def main():
    ref = json.load(open(os.path.join(HERE, "sv2_reference_k2000_n16.json")))
    kappa, zr = ref["kappa"], np.array(ref["string"])
    n = len(zr)
    fr = json.load(open(os.path.join(HERE, "sv2_run", "force_residual.json")))
    tan = A._tangents(zr)
    nor = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
    se_b = np.concatenate([np.array(fr["b_normal"])[:, 1], np.array(fr["b_tangential"])[:, 1]])   # (32,)
    base, _ = fixed_point(zr, kappa, np.zeros((n, 2)))
    base_n = fixed_normal(base, zr, nor)
    J = np.empty((n, 2 * n))
    worst = 0.0
    for c in range(2 * n):
        b = np.zeros((n, 2))
        i, comp = c % n, c // n
        b[i] = EPS * (nor[i] if comp == 0 else tan[i])
        z, disp = fixed_point(zr, kappa, b)
        worst = max(worst, disp)
        J[:, c] = (fixed_normal(z, zr, nor) - base_n) / EPS
    b_meas = np.concatenate([np.array(fr["b_normal"])[:, 0], np.array(fr["b_tangential"])[:, 0]])
    lin = base_n + J @ b_meas
    zb, _ = fixed_point(zr, kappa, np.array(fr["b_mean"]))
    pred = fixed_normal(zb, zr, nor)
    recs = [json.loads(l) for l in open(os.path.join(HERE, "sv2_run", "sidecar", "string.jsonl"))]
    zs = np.array([r["z"] for r in recs if r["iteration"] >= fr["first"]])
    obs = fixed_normal(zs.mean(0), zr, nor)
    _, _, bm = A._blocks(np.array([fixed_normal(z, zr, nor) for z in zs]), 4)
    blk = bm.std(0, ddof=1) / 2.0
    se_off = np.sqrt((J ** 2 * se_b[None] ** 2).sum(1))
    print(f"J by finite differences ({2 * n} components, eps {EPS} kJ/mol/nm, {ITERS} iterations, worst last displacement "
          f"{worst:.1e} nm); unbiased fixed point vs reference max |d| {np.abs(base_n).max():.1e} nm")
    print(f"linearity: max |J b - nonlinear prediction| {np.abs(lin - pred).max():.1e} nm (prediction max |d| "
          f"{np.abs(pred).max():.1e})")
    print(f"diagonal response d(offset_i)/d(b_normal_i): {np.round(np.diag(J[:, :n]), 5).tolist()} nm per kJ/mol/nm")
    print(f"\n  fixed-normal offsets, nm (prediction = reference string on grad W_k + b_mean)")
    print(f"  {'img':>3} {'observed':>9} {'predicted':>10} {'SE(force)':>10} {'z(force)':>9} {'SE(4 blk)':>10} {'ratio':>6}")
    for i in range(n):
        print(f"  {i:3d} {obs[i]:9.5f} {pred[i]:10.5f} {se_off[i]:10.5f} {obs[i] / se_off[i]:9.2f} {blk[i]:10.5f} "
              f"{se_off[i] / blk[i]:6.1f}")
    zf = obs / se_off
    inner = slice(1, n - 1)
    print(f"  interior images 1..{n - 2}: rms z with the force-propagated SE {np.sqrt((zf[inner] ** 2).mean()):.2f} (max |z| "
          f"{np.abs(zf[inner]).max():.2f}); with the 4-block SE {np.sqrt(((obs / blk)[inner] ** 2).mean()):.2f}; "
          f"observed vs prediction rms |d| {np.sqrt(((obs - pred)[inner] ** 2).mean()):.5f} nm, observed rms "
          f"{np.sqrt((obs[inner] ** 2).mean()):.5f} nm")
    print("  note: neighbouring images' offsets are correlated through J (shared slow modes), so the 16 z are not "
          "independent")
    cov = (J @ np.diag(se_b ** 2) @ J.T)[inner, inner]
    w, v = np.linalg.eigh(cov)
    keep = w > w.max() * 1e-10
    chi2 = float(((v[:, keep].T @ obs[inner]) ** 2 / w[keep]).sum())
    print(f"  chi^2 of the interior offset vector under the propagated covariance: {chi2:.1f} with {int(keep.sum())} dof")
    json.dump({"J": J.tolist(), "se_force_propagated": se_off.tolist(), "z": zf.tolist(), "chi2": chi2,
               "dof": int(keep.sum())}, open(os.path.join(HERE, "sv2_run", "offset_se.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
