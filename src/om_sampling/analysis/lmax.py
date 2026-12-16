"""Likelihood maximization of a reaction coordinate from aimless shooting (Peters & Trout, J. Chem. Phys. 125,
054108 (2006)); 2026-12-16, TODOLIST 1215 H28. No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.lmax OUTDIR/aimless.json --cvs x,y,z [--max-terms 2] [--out lm.json]

Data: every shot's shooting-point CVs and its outcome (a shot whose half 1 ended in B counts as "B", in A as "A";
undecided shots dropped - half 1 is the +v half, so its outcome is the committor sample). Model p_B(q) = (1 + erf(r))/2,
r = a_0 + sum_i a_i q_i over a subset of the CVs, standardized over the data; maximum likelihood by L-BFGS
(scipy.optimize.minimize). Every subset of up to --max-terms CVs is fitted and ranked by
BIC = -2 ln L + (k + 1) ln n (smaller is better). Output: per model the CVs, coefficients (in standardized and in raw
units), ln L, BIC; sorted by BIC. No conclusions are written.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys

import numpy as np


def _nll(theta, X, y):
    from scipy.special import erf
    r = theta[0] + X @ theta[1:]
    p = np.clip(0.5 * (1.0 + erf(r)), 1e-12, 1 - 1e-12)
    return -float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit(X, y):
    from scipy.optimize import minimize
    res = minimize(_nll, np.zeros(X.shape[1] + 1), args=(X, y), method="L-BFGS-B")
    return res.x, -float(res.fun)


def run(path, cvs, max_terms=2) -> dict:
    d = json.load(open(path))
    rows = [e for e in d["log"] if e["outcomes"][0] in ("A", "B")]
    if len(rows) < 4:
        raise ValueError(f"only {len(rows)} decided shots")
    Q = np.array([[e["shooting_point"][c] for c in cvs] for e in rows], dtype=np.float64)
    y = np.array([1.0 if e["outcomes"][0] == "B" else 0.0 for e in rows])
    mu, sd = Q.mean(0), Q.std(0) + 1e-12
    Z = (Q - mu) / sd
    n = len(y)
    models = []
    for k in range(1, max_terms + 1):
        for sub in itertools.combinations(range(len(cvs)), k):
            th, ll = fit(Z[:, sub], y)
            raw = th[1:] / sd[list(sub)]
            models.append({"cvs": [cvs[i] for i in sub], "coef_standardized": [float(v) for v in th],
                           "coef_raw": [float(th[0] - float(raw @ mu[list(sub)]))] + [float(v) for v in raw],
                           "lnL": ll, "BIC": -2 * ll + (k + 1) * math.log(n)})
    models.sort(key=lambda m: m["BIC"])
    return {"shots_used": n, "fraction_B": float(y.mean()), "models": models}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("aimless_json")
    ap.add_argument("--cvs", required=True)
    ap.add_argument("--max-terms", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    txt = json.dumps(run(a.aimless_json, [c.strip() for c in a.cvs.split(",")], a.max_terms), indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
