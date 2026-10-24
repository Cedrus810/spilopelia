"""S-V2 analysis (SV2_PLAN.md "分析"): finite-temperature string vs the MEP of W_kappa.
  1. per iteration: string displacement and the distance of the string to the W_kappa reference (plateau, no threshold);
  2. string averaged over iterations >= --first, block standard errors (--blocks): per image the normal (signed, to
     the reference polyline) and tangential (image i vs reference image i) offsets and their z;
  3. free energy along the string vs (a) the same trapezoid rule on the exact grad W_kappa (quadrature) at the averaged
     string (the mean-force estimate alone; the trapezoid error with N images cancels), (b) W_kappa itself on the
     averaged string (shows the trapezoid error), (c) the reference profile (estimate + path);
  4. detection power: the MEP of U (zero-temperature string, same N, h, reparametrization) vs the W_kappa MEP, and U on
     the averaged string, next to the standard errors.
No pass line (SV2_PLAN.md item 5). Writes <run>/analysis.json.
Run: PYTHONPATH=src python experiments/2026-10-21_string/sv2_analyze.py --run DIR --first K [--blocks 4]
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


def _quad(z, kappa, npts=61):
    """<x>_z and W_kappa(z) (up to one constant) by 2D quadrature on +-6 sigma, as sv2_reference.py."""
    sig = np.sqrt(KT / kappa)
    u = np.linspace(-6 * sig, 6 * sig, npts)
    gx, gy = np.meshgrid(u, u, indexing="ij")
    mean, w_k = np.empty_like(z), np.empty(len(z))
    for i, (zx, zy) in enumerate(z):
        x, y = zx + gx, zy + gy
        lw = -MB.energy_xy(x, y) / KT - (gx ** 2 + gy ** 2) / (2 * sig ** 2)
        c = lw.max()
        w = np.exp(lw - c)
        mean[i] = [(w * x).sum() / w.sum(), (w * y).sum() / w.sum()]
        w_k[i] = -KT * (c + np.log(w.sum()))
    return mean, w_k


def _tangents(z):
    t = np.empty_like(z)
    t[1:-1] = z[2:] - z[:-2]
    t[0], t[-1] = z[1] - z[0], z[-1] - z[-2]
    return t / np.linalg.norm(t, axis=1)[:, None]


def _signed_normal(p, ref):
    """Signed distance of p to the polyline ref (positive to the left of the direction of travel)."""
    best, sgn = np.inf, 1.0
    for k in range(len(ref) - 1):
        a, b = ref[k], ref[k + 1]
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        d = p - (a + t * ab)
        n = float(np.linalg.norm(d))
        if n < best:
            best, sgn = n, np.sign(ab[0] * d[1] - ab[1] * d[0]) or 1.0
    return sgn * best


def _offsets(z, ref):
    """normal (signed, to the polyline) and tangential (vs image i, along the reference tangent) offsets per image."""
    tan = _tangents(ref)
    return (np.array([_signed_normal(p, ref) for p in z]), ((z - ref) * tan).sum(1))


def _blocks(series, nb):
    """mean over axis 0 and the standard error from nb contiguous blocks (n - 1 = nb - 1 dof)."""
    a = np.asarray(series)
    edges = np.linspace(0, len(a), nb + 1).astype(int)
    bm = np.array([a[edges[j]:edges[j + 1]].mean(0) for j in range(nb)])
    return a.mean(0), bm.std(0, ddof=1) / np.sqrt(nb), bm


def _u_mep(n, h, iters):
    z = S.linear_string([[-0.279, 0.721], [0.3115, 0.014]], n, [1, 1], [0, 0])
    m = np.array([np.eye(2)] * n)
    last = np.nan
    for _ in range(iters):
        gx, gy = MB.gradient_xy(z[:, 0], z[:, 1])
        zn = S.iterate(z, np.stack([gx, gy], axis=1), m, h, [1, 1], [0, 0])
        last = float(np.abs(zn - z).max())
        z = zn
    gx, gy = MB.gradient_xy(z[:, 0], z[:, 1])
    return z, S.profile(z, np.stack([gx, gy], axis=1)), last


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--first", type=int, required=True, help="first iteration of the average (after the plateau)")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--ref", default=os.path.join(HERE, "sv2_reference_k2000_n16.json"))
    ap.add_argument("--every", type=int, default=5, help="print every k-th iteration in part 1")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(os.path.join(a.run, "sidecar", "string.jsonl"))]
    ref = json.load(open(a.ref))
    kappa, zr, fr = ref["kappa"], np.array(ref["string"]), np.array(ref["free_energy"])
    n = len(zr)
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    h_eff = float(np.mean(recs[0]["step_fraction"])) / kappa       # h M with M = I / m: lambda / kappa (= reference)
    print(f"run {a.run}: {len(recs)} iterations, {n} images, kappa {kappa}, steps/iteration "
          f"{recs[0]['end'] - recs[0]['start']}, samples/image/iteration {recs[0]['samples'][0]}, "
          f"step fraction {np.mean(recs[0]['step_fraction']):.3f}")
    assert len(recs[0]["z"]) == n

    # 1. plateau
    print("\n1. per iteration (displacement = max |z_new - z| over images; distance to the W_kappa reference polyline)")
    print(f"  {'it':>4} {'displ nm':>9} {'rms normal nm':>14} {'max |normal| nm':>16}")
    trace = []
    for r in recs:
        dn, _ = _offsets(np.array(r["z"]), zr)
        trace.append((r["iteration"], r["displacement"], float(np.sqrt((dn ** 2).mean())), float(np.abs(dn).max())))
    for t in trace:
        if t[0] % a.every == 0 or t[0] == trace[-1][0]:
            print(f"  {t[0]:4d} {t[1]:9.5f} {t[2]:14.5f} {t[3]:16.5f}")

    sel = [r for r in recs if r["iteration"] >= a.first]
    if len(sel) < a.blocks:
        raise SystemExit(f"only {len(sel)} iterations >= {a.first}, need >= {a.blocks} blocks")
    zs = np.array([r["z"] for r in sel])
    fs = np.array([r["free_energy"] for r in sel])
    zbar, zse, zb = _blocks(zs, a.blocks)

    # 2. averaged string vs reference
    dn, dt = _offsets(zbar, zr)
    bo = np.array([_offsets(b, zr) for b in zb])                    # (blocks, 2, n)
    dn_se = bo[:, 0].std(0, ddof=1) / np.sqrt(a.blocks)
    dt_se = bo[:, 1].std(0, ddof=1) / np.sqrt(a.blocks)
    print(f"\n2. string averaged over iterations {sel[0]['iteration']}-{sel[-1]['iteration']} ({len(sel)}), "
          f"{a.blocks} blocks (SE with {a.blocks - 1} dof)")
    print(f"  {'img':>3} {'x':>8} {'y':>8} {'normal nm':>10} {'SE':>8} {'z':>6} {'tangential nm':>14} {'SE':>8} {'z':>6}")
    for i in range(n):
        print(f"  {i:3d} {zbar[i, 0]:8.4f} {zbar[i, 1]:8.4f} {dn[i]:10.5f} {dn_se[i]:8.5f} {dn[i] / dn_se[i]:6.2f} "
              f"{dt[i]:14.5f} {dt_se[i]:8.5f} {dt[i] / dt_se[i]:6.2f}")
    zn_all = dn / dn_se
    print(f"  normal: max |d| {np.abs(dn).max():.5f} nm, rms z {np.sqrt((zn_all ** 2).mean()):.2f}, max |z| "
          f"{np.abs(zn_all).max():.2f}")

    # 3. free energy profile
    fbar, fse, _ = _blocks(fs, a.blocks)
    mean_q, wk_on_run = _quad(zbar, kappa)
    wk_on_run -= wk_on_run[0]
    trap_exact = S.profile(zbar, kappa * (zbar - mean_q))
    u_on_run = MB.energy_xy(zbar[:, 0], zbar[:, 1])
    u_on_run = u_on_run - u_on_run[0]
    print("\n3. free energy along the string, kJ/mol, relative to image 0")
    print(f"  {'img':>3} {'string':>8} {'SE':>6} {'trap exact':>10} {'z':>6} {'W_k on it':>10} {'ref W_k':>8} {'z':>6} "
          f"{'U on it':>8}")
    zt = []
    for i in range(n):
        za = (fbar[i] - trap_exact[i]) / fse[i] if fse[i] > 0 else np.nan
        zb_ = (fbar[i] - fr[i]) / fse[i] if fse[i] > 0 else np.nan
        zt.append(za)
        print(f"  {i:3d} {fbar[i]:8.3f} {fse[i]:6.3f} {trap_exact[i]:10.3f} {za:6.2f} {wk_on_run[i]:10.3f} {fr[i]:8.3f} "
              f"{zb_:6.2f} {u_on_run[i]:8.3f}")
    zt = np.array(zt[1:])
    print(f"  string vs trapezoid of exact grad: rms z {np.sqrt((zt ** 2).mean()):.2f}, max |z| {np.abs(zt).max():.2f} "
          f"(images 1..{n - 1}; the profile is a cumulative sum, so neighbouring z are correlated)")
    bmax = int(np.argmax(fbar))
    print(f"  barrier (max over images): string {fbar.max():.3f} +- {fse[bmax]:.3f} (image {bmax}); trapezoid of exact grad "
          f"{trap_exact.max():.3f}; W_k on the averaged string {wk_on_run.max():.3f}; reference (trapezoid) {fr.max():.3f}; "
          f"U on the averaged string {u_on_run.max():.3f}")

    # 4. detection power
    zu, fu, last = _u_mep(n, h_eff, 6000)
    du_n, du_t = _offsets(zu, zr)
    print(f"\n4. detection power: MEP of U (zero-T string, N {n}, h {h_eff:.3g}, 6000 iterations, last displacement "
          f"{last:.1e} nm) vs the W_kappa MEP")
    print(f"  normal offset of the U-MEP images from the W_kappa reference: max |d| {np.abs(du_n).max():.5f} nm "
          f"(image {int(np.argmax(np.abs(du_n)))}); tangential max |d| {np.abs(du_t).max():.5f} nm")
    print(f"  in units of the run's normal SE per image: max |d_U / SE| {np.abs(du_n / dn_se).max():.1f}, rms "
          f"{np.sqrt(((du_n / dn_se) ** 2).mean()):.1f}")
    print(f"  barrier: U along the U-MEP {fu.max():.3f} vs W_k reference {fr.max():.3f} kJ/mol (difference "
          f"{fu.max() - fr.max():.3f}; string barrier SE {fse[bmax]:.3f})")

    out = {"run": a.run, "first": a.first, "blocks": a.blocks, "n_iterations": len(recs), "trace": trace,
           "z_mean": zbar.tolist(), "z_se": zse.tolist(), "normal": dn.tolist(), "normal_se": dn_se.tolist(),
           "tangential": dt.tolist(), "tangential_se": dt_se.tolist(), "free_energy": fbar.tolist(),
           "free_energy_se": fse.tolist(), "trapezoid_exact": trap_exact.tolist(), "wk_on_string": wk_on_run.tolist(), "ref_free_energy": fr.tolist(),
           "u_on_string": u_on_run.tolist(), "u_mep": zu.tolist(), "u_mep_profile": fu.tolist(),
           "u_mep_normal": du_n.tolist(), "config": {"images": n, "kappa": kappa, "h_eff": h_eff,
                                                     "steps_per_iteration": recs[0]["end"] - recs[0]["start"]},
           "config_json_keys": sorted(cfg)}
    json.dump(out, open(os.path.join(a.run, "analysis.json"), "w"), indent=1)
    print(f"\nwrote {os.path.join(a.run, 'analysis.json')}")


if __name__ == "__main__":
    main()
