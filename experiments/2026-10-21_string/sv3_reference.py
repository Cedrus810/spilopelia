"""S-V3 reference (docs/design_string.md §3, metric check): Mueller-Brown particle with polar CVs about an anchor point P
in the plane, r = |xy - P| (nm), phi = angle from the direction alpha0, counter-clockwise (rad). Then
  F(r, phi) = U - kT ln r  (exact, z separable and r the in-plane radius),  M(r) = diag(1/m, 1/(m r^2)).
The restrained string converges to the MFEP of the kappa-smoothed W_kappa in (r, phi) ([MRV14] Eq. 25) with the
restrained-average metric M~(z) = <M>_z. Here, by quadrature in (r, phi) (±6 sigma per CV, phi differences wrapped):
  grad W_kappa(z) = kappa (z - <theta>_z),  M~(z) = diag(1/m, <1/r^2>_z / m),
a zero-temperature string with the correct M~ (the reference), and the same string with M = I / m (the negative
control, decision S3: the path must move away). Writes sv3_reference_<tag>.json.
Run: PYTHONPATH=src python experiments/2026-10-21_string/sv3_reference.py [--px .. --py .. --alpha0 ..]
"""
import argparse
import json
import os

import numpy as np

from om_sampling.models import MullerBrown2D
from om_sampling.sidecar.methods import string_method as S

HERE = os.path.dirname(os.path.abspath(__file__))
KT = 0.0083144621 * 300.0
MB = MullerBrown2D()
MASS = 12.0
A_XY, B_XY = (-0.279, 0.721), (0.3115, 0.014)       # near the two deep minima, as S-V2


def to_polar(xy, p, alpha0):
    d = np.asarray(xy, dtype=np.float64) - p
    return np.stack([np.hypot(d[..., 0], d[..., 1]),
                     np.angle(np.exp(1j * (np.arctan2(d[..., 1], d[..., 0]) - alpha0)))], axis=-1)


def to_xy(rp, p, alpha0):
    rp = np.asarray(rp, dtype=np.float64)
    return p + np.stack([rp[..., 0] * np.cos(rp[..., 1] + alpha0), rp[..., 0] * np.sin(rp[..., 1] + alpha0)], axis=-1)


def restrained(z, kappa, p, alpha0, npts=81):
    """<theta>_z (phi as z_phi + <wrapped difference>), <1/r^2>_z, W_kappa(z) up to one constant."""
    sig = np.sqrt(KT / np.asarray(kappa))
    u = np.linspace(-6, 6, npts)
    mean, inv_r2, wk = np.empty_like(z), np.empty(len(z)), np.empty(len(z))
    for i, (zr, zp) in enumerate(z):
        dr, dp = np.meshgrid(u * sig[0], u * sig[1], indexing="ij")
        r = zr + dr
        ok = r > 0
        xy = to_xy(np.stack([np.where(ok, r, 1.0), zp + dp], axis=-1), p, alpha0)
        lw = np.where(ok, -MB.energy_xy(xy[..., 0], xy[..., 1]) / KT + np.log(np.where(ok, r, 1.0)), -np.inf) \
            - 0.5 * (dr ** 2 / sig[0] ** 2 + dp ** 2 / sig[1] ** 2)
        c = lw.max()
        w = np.exp(lw - c)
        s = w.sum()
        mean[i] = [zr + (w * dr).sum() / s, zp + (w * dp).sum() / s]
        inv_r2[i] = (w / np.where(ok, r, 1.0) ** 2).sum() / s
        wk[i] = -KT * (c + np.log(s))
    return mean, inv_r2, wk


def restrained3d(z, kappa, p, alpha0, kz, npts=81, nz=12):
    """The same averages on the actual 3D model of the run (sv3_case): r = 3D distance to P0 (z = 0), phi = azimuth,
    U = U_MB(x, y) + kz z^2 / 2. In (r, phi, z) the volume element is r dr dphi dz (rho = sqrt(r^2 - z^2)); z by
    Gauss-Hermite on exp(-kz z^2 / 2kT); M_phiphi = <1 / rho^2> / m, M_rr = 1 / m, M_rphi = 0 (grad r is normal to the
    azimuthal direction)."""
    sig = np.sqrt(KT / np.asarray(kappa))
    u = np.linspace(-6, 6, npts)
    t, wt = np.polynomial.hermite.hermgauss(nz)
    zz = np.sqrt(2 * KT / kz) * t                                   # nodes for exp(-kz z^2 / 2kT)
    mean, inv_r2, wk = np.empty_like(z), np.empty(len(z)), np.empty(len(z))
    for i, (zr, zp) in enumerate(z):
        dr, dp, zq = np.meshgrid(u * sig[0], u * sig[1], zz, indexing="ij")
        wq = np.broadcast_to(wt, zq.shape)
        r = zr + dr
        rho2 = r * r - zq * zq
        ok = (r > 0) & (rho2 > 0)
        rho = np.sqrt(np.where(ok, rho2, 1.0))
        xy = to_xy(np.stack([rho, zp + dp], axis=-1), p, alpha0)
        lw = np.where(ok, -MB.energy_xy(xy[..., 0], xy[..., 1]) / KT + np.log(np.where(ok, r, 1.0)) + np.log(wq),
                      -np.inf) - 0.5 * (dr ** 2 / sig[0] ** 2 + dp ** 2 / sig[1] ** 2)
        c = lw.max()
        w = np.exp(lw - c)
        s = w.sum()
        mean[i] = [zr + (w * dr).sum() / s, zp + (w * dp).sum() / s]
        inv_r2[i] = (w / np.where(ok, rho2, 1.0)).sum() / s
        wk[i] = -KT * (c + np.log(s))
    return mean, inv_r2, wk


def zero_t(kappa, p, alpha0, n, h, scales, metric, iters, rfun=restrained, z_init=None):
    restrained = rfun
    za, zb = to_polar(np.array(A_XY), p, alpha0), to_polar(np.array(B_XY), p, alpha0)
    z = S.linear_string([za, zb], n, scales, [0.0, 2 * np.pi]) if z_init is None else np.array(z_init, dtype=np.float64)
    kap = np.asarray(kappa)
    for it in range(iters):
        mean, inv_r2, _ = restrained(z, kappa, p, alpha0)
        g = kap * S.wrap(z - mean, [0.0, 2 * np.pi])
        if metric == "correct":
            m = np.array([np.diag([1.0, ir]) / MASS for ir in inv_r2])
        else:
            m = np.array([np.eye(2) / MASS] * n)
        zn = S.iterate(z, g, m, h, scales, [0.0, 2 * np.pi])
        disp = float(np.abs(S.wrap(zn - z, [0.0, 2 * np.pi])).max())
        z = zn
    mean, inv_r2, wk = restrained(z, kappa, p, alpha0)
    g = kap * S.wrap(z - mean, [0.0, 2 * np.pi])
    return z, S.profile(z, g), wk - wk[0], inv_r2, disp


def _dist_to_polyline(q, path):
    best = np.inf
    for k in range(len(path) - 1):
        a, b = path[k], path[k + 1]
        t = np.clip(np.dot(q - a, b - a) / np.dot(b - a, b - a), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * (b - a) - q)))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--px", type=float, default=0.0)
    ap.add_argument("--py", type=float, default=0.6)
    ap.add_argument("--alpha0", type=float, default=np.deg2rad(235.0), help="direction of phi = 0 (rad)")
    ap.add_argument("--kr", type=float, default=2000.0, help="kappa_r, kJ/mol/nm^2")
    ap.add_argument("--kphi", type=float, default=320.0, help="kappa_phi, kJ/mol/rad^2")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--scale-r", type=float, default=1.0, help="arc-length scale of r (nm)")
    ap.add_argument("--scale-phi", type=float, default=0.4, help="arc-length scale of phi (rad)")
    ap.add_argument("--fraction", type=float, default=0.3, help="max step fraction over the string")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--h", type=float, help="evolution step (S6); default: from --fraction at the straight string")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--model", choices=("3d", "2d"), default="3d",
                    help="3d: the run's actual model (r = 3D distance, z confined with --kz); 2d: r = in-plane radius")
    ap.add_argument("--kz", type=float, default=60000.0, help="z confinement of the 3d model (sv3_case.KZ)")
    ap.add_argument("--init", help="start each string from this reference file's converged one (same P, kappa, h, "
                                   "scales), e.g. the 2d reference for the 3d model")
    a = ap.parse_args()
    p = np.array([a.px, a.py])
    kappa = [a.kr, a.kphi]
    scales = [a.scale_r, a.scale_phi]
    za, zb = to_polar(np.array(A_XY), p, a.alpha0), to_polar(np.array(B_XY), p, a.alpha0)
    # h from the step fraction at the smallest r of the straight polar string (lambda = h max(k_r, k_phi <1/r^2>) / m)
    z0 = S.linear_string([za, zb], a.n, scales, [0.0, 2 * np.pi])
    rfun = restrained if a.model == "2d" else (lambda zz, kk, pp, aa: restrained3d(zz, kk, pp, aa, a.kz))
    _, ir0, _ = rfun(z0, kappa, p, a.alpha0)
    h = a.h if a.h is not None else a.fraction * MASS / max(a.kr, a.kphi * ir0.max())
    print(f"P = ({a.px}, {a.py}) nm, alpha0 {np.rad2deg(a.alpha0):.0f} deg; ends (r, phi): A {za.round(4)}, B "
          f"{zb.round(4)}; kappa {kappa}, sigma_r {np.sqrt(KT / a.kr):.4f} nm, sigma_phi {np.sqrt(KT / a.kphi):.4f} rad; "
          f"scales {scales}; N {a.n}; h {h:.4g}; model {a.model}" + (f" (kz {a.kz})" if a.model == "3d" else ""))
    init = json.load(open(a.init)) if a.init else None
    if init is not None and (init["P"] != p.tolist() or init["kappa"] != kappa or init["scales"] != scales
                             or abs(init["h"] - h) > 1e-15 * h):
        raise SystemExit(f"--init {a.init}: different P / kappa / scales / h")
    res = {}
    for metric in ("correct", "identity"):
        z, prof, wk, ir, disp = zero_t(kappa, p, a.alpha0, a.n, h, scales, metric, a.iters, rfun,
                                     None if init is None else init[metric]["z"])
        lam = S.step_fraction(h, kappa, np.array([np.diag([1.0, x]) / MASS for x in ir]) if metric == "correct"
                              else np.array([np.eye(2) / MASS] * a.n))
        res[metric] = {"z": z, "xy": to_xy(z, p, a.alpha0), "profile": prof, "wk": wk, "disp": disp, "lam": lam,
                       "r": z[:, 0]}
        print(f"  M {metric:8s}: last displacement {disp:.1e}; r along the string {z[:, 0].min():.3f}-{z[:, 0].max():.3f} "
              f"nm; step fraction {lam.min():.2f}-{lam.max():.2f}; W_k barrier (profile) {prof.max():.3f}, "
              f"(quadrature) {wk.max():.3f} kJ/mol")
    c, i_ = res["correct"], res["identity"]
    d_xy = np.array([_dist_to_polyline(q, c["xy"]) for q in i_["xy"]])
    print(f"  M = I vs correct M: distance of the M = I images to the reference polyline (in the plane): max "
          f"{d_xy.max():.4f} nm (image {int(np.argmax(d_xy))}), rms {np.sqrt((d_xy ** 2).mean()):.4f} nm")
    print(f"  barrier difference (profiles): {i_['profile'].max() - c['profile'].max():.3f} kJ/mol")
    out = {"init": a.init, "iters": a.iters, "model": a.model, "kz": a.kz if a.model == "3d" else None, "P": p.tolist(), "alpha0": a.alpha0, "kappa": kappa, "scales": scales, "n": a.n, "h": h, "mass": MASS,
           "ends_polar": [za.tolist(), zb.tolist()],
           **{m: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for m, r in res.items()},
           "identity_dist_to_reference_nm": d_xy.tolist()}
    path = os.path.join(HERE, "sv3_reference.json" if a.tag == "default" else f"sv3_reference_{a.tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
