"""Maximum-entropy reweighting of an ensemble to experimental averages (2026-12-23, TODOLIST 25; Hummer and Koefinger 2015, Bottaro et al.
2020). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.maxent OBS.npz [--theta 0.1,1,10,100] [--weights w0.npy | --logweights lw0.npy]
        [--folds 5] [--seed 1] [--save-weights THETA w.npy] [--out maxent.json]

OBS.npz: analysis.observables --matrix (g per frame and observable, targets and sigmas in units of g, prior weights); observables without
a target are only predicted. The new weights minimise

    chi2 / 2 + theta * KL(w || w0),   chi2 = sum_i ((<g_i>_w - exp_i) / sigma_i)^2,

so w_t ~ w0_t exp(-sum_i l_i z_ti), z_ti = (g_ti - exp_i) / sigma_i, with l the minimum of the convex function
ln sum_t w0_t exp(-l . z_t) + theta |l|^2 / 2 (Newton; at the minimum <z_i> = theta l_i). theta says how far the prior is trusted; small theta
fits the data, large theta keeps the prior. It is scanned, not chosen.

Per theta: chi2 / n before and after, KL, phi = exp(-KL) (the share of the ensemble kept), n_eff = Kish size of the weights, and with
--folds the chi2 / n on observables left out of the fit (observables are dealt into folds at random, --seed; an average over the folds): a
theta below which the held-out error rises fits noise. "outside": targets that no frame of the prior reaches from one side (all calculated values lie above, or
all below), which reweighting cannot repair; they are also printed as a warning. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .observables import read_weights


def _lse(a):
    m = a.max()
    return m + np.log(np.exp(a - m).sum())


def fit(z, lw0, theta, l0=None, tol=1e-10, max_iter=200):
    """(l, log weights) for standardised observables z (frames, n) and normalised prior log weights"""
    n = z.shape[1]
    lam = np.zeros(n) if l0 is None else np.array(l0, dtype=np.float64)

    def value(v):
        a = lw0 - z @ v
        s = _lse(a)
        return s + 0.5 * theta * v @ v, a - s
    f, lw = value(lam)
    for _ in range(max_iter):
        w = np.exp(lw)
        m = w @ z
        g = theta * lam - m
        if np.abs(g).max() <= tol * max(1.0, np.abs(m).max(), theta * np.abs(lam).max()):
            return lam, lw
        y = (z - m) * np.sqrt(w)[:, None]
        step = np.linalg.solve(y.T @ y + theta * np.eye(n), g)
        h, slope = 1.0, float(g @ step)
        while True:
            fn, lwn = value(lam - h * step)
            if fn <= f - 1e-4 * h * slope + 1e-13 * max(1.0, abs(f)) or h < 1e-12:
                break
            h *= 0.5
        lam, f, lw = lam - h * step, fn, lwn
    raise RuntimeError(f"maxent: no convergence in {max_iter} Newton steps at theta {theta} (gradient {np.abs(g).max():.2e})")


def prior(w0, n) -> np.ndarray:
    w0 = np.full(n, 1.0) if w0 is None else np.asarray(w0, dtype=np.float64)
    if w0.shape != (n,) or not np.isfinite(w0).all() or (w0 < 0).any() or w0.sum() <= 0:
        raise ValueError(f"prior weights: need {n} finite values >= 0 with a positive sum, got shape {w0.shape}")
    with np.errstate(divide="ignore"):
        return np.log(w0 / w0.sum())


def analyse(g, exp, sigma, w0=None, thetas=(1.0,), folds=0, seed=1, names=None) -> dict:
    """scan; the log weights of every theta come back under "logweights" (removed from the JSON by main)"""
    g, exp, sigma = (np.asarray(v, dtype=np.float64) for v in (g, exp, sigma))
    names = [str(i) for i in range(g.shape[1])] if names is None else [str(v) for v in names]
    lw0 = prior(w0, len(g))
    use = np.isfinite(exp)
    if not use.any():
        raise ValueError("no observable has a target")
    live = np.isfinite(lw0)                                   # frames without prior weight stay at zero
    z, lw = (g[np.ix_(live, use)] - exp[use]) / sigma[use], lw0[live]
    p0 = np.exp(lw)
    outside = [{"name": n, "exp": float(e), "min": float(c.min()), "max": float(c.max())}
               for n, e, c in zip(np.array(names)[use], exp[use], g[np.ix_(live, use)].T) if not c.min() <= e <= c.max()]
    nu = int(use.sum())
    out = {"frames": len(g), "observables": np.array(names)[use].tolist(), "chi2_prior": float(((p0 @ z) ** 2).mean()),
           "n_eff_prior": float(1.0 / (p0 @ p0)), "outside": outside, "scan": [], "logweights": {}}
    order = np.random.default_rng(seed).permutation(nu)
    parts = [np.sort(p) for p in np.array_split(order, folds)] if folds > 1 else []
    if parts and folds > nu:
        raise ValueError(f"--folds {folds}: only {nu} observables have a target")
    lam = None
    for th in sorted((float(t) for t in thetas), reverse=True):       # from the prior outwards: each fit starts from the last
        if not th > 0:
            raise ValueError("theta must be > 0")
        lam, lwn = fit(z, lw, th, lam)
        w = np.exp(lwn)
        kl = float(w @ (lwn - lw))
        r = {"theta": th, "chi2": float(((w @ z) ** 2).mean()), "KL": kl, "phi": float(np.exp(-kl)), "n_eff": float(1.0 / (w @ w)),
             "lambda": lam.tolist(), "calc": (w @ g[live]).tolist()}
        if parts:
            e = []
            for p in parts:
                rest = np.setdiff1d(np.arange(nu), p)
                _, lv = fit(z[:, rest], lw, th)
                e.append(float(((np.exp(lv) @ z[:, p]) ** 2).sum()))
            r["chi2_held_out"] = float(sum(e) / nu)
        full = np.full(len(g), -np.inf)
        full[live] = lwn
        out["scan"].append(r)
        out["logweights"][th] = full
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("obs")
    ap.add_argument("--theta", default="0.1,1,10,100")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--logweights", default=None)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-weights", nargs=2, default=None, metavar=("THETA", "FILE"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = np.load(a.obs)
    if a.weights and a.logweights:
        raise SystemExit("--weights or --logweights, not both")
    w0 = read_weights(a.weights) if a.weights else read_weights(a.logweights, True) if a.logweights else d["weights"]
    th = [float(v) for v in a.theta.split(",")]
    if a.save_weights and float(a.save_weights[0]) not in th:
        th.append(float(a.save_weights[0]))
    r = analyse(d["g"], d["exp"], d["sigma"], w0, th, a.folds, a.seed, d["names"])
    lw = r.pop("logweights")
    for o in r["outside"]:
        print(f"warning: {o['name']}: the target {o['exp']:.4g} lies outside everything the prior ensemble reaches "
              f"({o['min']:.4g} to {o['max']:.4g}); reweighting cannot reach it", file=sys.stderr)
    if a.save_weights:
        np.save(a.save_weights[1], np.exp(lw[float(a.save_weights[0])]))
    txt = json.dumps(r, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
