"""TICA on colvar features -> combine CVs for the next run (2026-12-15, TODOLIST 1215 H6, offline form of 2.0 plan
Pillar 4.2: discover slow linear combinations, then bias them). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.tica RUN_DIR [RUN_DIR ...] --features d1,d2,... --lag 20 [--n 2]
        [--discard 0.1] [--weights none|bias] [--out tica.yaml]

colvar.dat of each run (FIELDS header) gives the feature time series (rows = boundary samples, lag in rows). Features
are standardized over all kept rows (mean mu, sd sigma); lagged pairs never cross run boundaries. With --weights bias
each pair is weighted by exp(V_static(x_t)/kT) of the run's static biases (opes_dg.static_energy; time-independent
biases only) - a reweighting heuristic for restrained runs, not an exact estimator; default none. Symmetrized
C(0) = (X0'X0 + Xt'Xt)/2, C(tau) = (X0'Xt + Xt'X0)/2 over pairs; generalized eigenproblem C(tau) v = lambda C(0) v
(C(0) regularized by 1e-10 tr/n). Implied timescales t_i = -lag dt / ln lambda_i (dt = rows' time step from time_ps).
Inputs may also be colvar-style FILES (2026-12-16, TODOLIST 1215 H90; e.g. analysis.driver output): their periodic
check uses --config when given (else every column is taken as non-periodic: embed periodic CVs first), --dt-ps gives
the row spacing when there is no time_ps column.
--lags 1,2,5,... (2026-12-16, TODOLIST 1215 H80): TICA repeated at each lag; output "timescales_vs_lag" {lag: implied
timescales (ps)} (they level off with lag when the dynamics in these features is Markovian enough: the usual lag
choice check). Not with --method pca.
--method pca (2026-12-16, TODOLIST 1215 H30): principal components of the standardized features (C(0) only; lag
unused except for pairing). Output: YAML with `cvs:` = one combine CV per component, tica<i> = sum_j c_j (f_j - mu_j) with c_j = v_j / sigma_j,
scaled to unit variance over the data (paste into the next config; the combine semantics are spec/cv.py's), plus the
eigenvalues and timescales. Periodic features must be embedded first (e.g. trig cos / sin CVs); a feature column that
is a periodic CV of the run's config is refused.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

from .opes_dg import read_colvar, static_energy


def tica(series, lag: int, n: int, weights=None, method: str = "tica"):
    """series: list of (T_r, m) arrays; weights: list of (T_r,) or None. Returns (eigenvalues desc, vectors (m, k) in
    standardized coordinates, mu, sigma)."""
    allx = np.vstack(series)
    mu, sd = allx.mean(0), allx.std(0)
    if np.any(sd <= 0):
        raise ValueError("a feature is constant over the data")
    m = allx.shape[1]
    if method == "pca":                       # principal components of the standardized features over all rows
        Z = (allx - mu) / sd                  # (weighted when weights are given; 2026-12-16)
        w = np.ones(len(Z)) if weights is None else np.concatenate(weights)
        lam, V = np.linalg.eigh((Z * w[:, None]).T @ Z / w.sum())
        order = np.argsort(lam)[::-1][:n]
        return lam[order], V[:, order], mu, sd
    C0, Ct, W = np.zeros((m, m)), np.zeros((m, m)), 0.0
    for r, x in enumerate(series):
        if len(x) <= lag:
            continue
        z = (x - mu) / sd
        a, b = z[:-lag], z[lag:]
        w = np.ones(len(a)) if weights is None else weights[r][:-lag]
        C0 += 0.5 * ((a * w[:, None]).T @ a + (b * w[:, None]).T @ b)
        Ct += 0.5 * ((a * w[:, None]).T @ b + (b * w[:, None]).T @ a)
        W += w.sum()
    if W == 0:
        raise ValueError(f"no lagged pairs at lag {lag}")
    C0, Ct = C0 / W, Ct / W
    C0 += 1e-10 * np.trace(C0) / m * np.eye(m)
    L = np.linalg.cholesky(C0)
    Li = np.linalg.inv(L)
    lam, Y = np.linalg.eigh(Li @ Ct @ Li.T)
    order = np.argsort(lam)[::-1][:n]
    return lam[order], (Li.T @ Y)[:, order], mu, sd


def main(argv=None) -> int:
    import yaml
    from ..spec.config import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--features", required=True, help="comma-separated colvar columns")
    ap.add_argument("--lag", type=int, required=True, help="lag in colvar rows")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--weights", choices=("none", "bias"), default="none")
    ap.add_argument("--prefix", default=None, help="CV name prefix (default: the method name)")
    ap.add_argument("--method", choices=("tica", "pca"), default="tica",
                    help="pca: principal components of the standardized features (eigenvalues = variances; "
                         "no timescales)")
    ap.add_argument("--lags", default=None, help="comma-separated lags (rows): implied timescales vs lag")
    ap.add_argument("--config", default=None, help="config for colvar FILE inputs (periodic check, --weights bias)")
    ap.add_argument("--dt-ps", type=float, default=None, help="row spacing (ps) for inputs without time_ps")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    feats = [f.strip() for f in a.features.split(",") if f.strip()]
    series, weights, dt = [], [], None
    for d in a.run_dirs:
        if os.path.isfile(d):                             # a colvar-style file, e.g. analysis.driver output (H90)
            names, data = read_colvar(d)
            cfg = load_config(a.config) if a.config else None
        else:
            names, data = read_colvar(os.path.join(d, "colvar.dat"))
            cfg = load_config(os.path.join(d, "config.resolved.yaml"))
        period = {} if cfg is None else {c.name: c.period for c in cfg.cvs}
        if cfg is None and a.weights == "bias":
            raise SystemExit(f"{d}: --weights bias needs the run's config (--config)")
        bad = [f for f in feats if f not in names]
        if bad:
            raise SystemExit(f"{d}: features {bad} not in colvar columns {names}")
        per = [f for f in feats if period.get(f, 0.0) > 0]
        if per:
            raise SystemExit(f"{d}: features {per} are periodic CVs; embed them first (trig cos / sin)")
        k0 = int(round(a.discard * len(data)))
        data = data[k0:]
        series.append(data[:, [names.index(f) for f in feats]])
        if "time_ps" in names and len(data) > 1:
            dt = float(np.median(np.diff(data[:, names.index("time_ps")])))
        elif a.dt_ps is not None:
            dt = a.dt_ps
        if a.weights == "bias":
            t = (cfg.extra.get("run") or {}).get("temperature_K")
            u, _ = static_energy(cfg, names, data)
            lw = u / (0.0083144626 * float(t))
            weights.append(np.exp(lw - lw.max()))
    lam, V, mu, sd = tica(series, a.lag, a.n, weights if a.weights == "bias" else None, a.method)
    a.prefix = a.prefix or a.method
    allx = (np.vstack(series) - mu) / sd
    cvs = []
    for i in range(V.shape[1]):
        c = V[:, i] / sd
        scale = float(np.std(np.vstack(series) @ c))
        c = c / scale
        cvs.append({"name": f"{a.prefix}{i}", "kind": "combine", "args": feats,
                    "coefficients": [float(x) for x in c], "offsets": [float(x) for x in mu],
                    "powers": [1.0] * len(feats)})
    its = [None if a.method == "pca" or not (0 < l < 1) or dt is None else float(-a.lag * dt / math.log(l))
           for l in lam]
    out = {"cvs": cvs, a.method: {"eigenvalues": [float(x) for x in lam], "implied_timescales_ps": its, "lag_rows": a.lag,
                                "row_dt_ps": dt, "features": feats, "runs": a.run_dirs, "weights": a.weights,
                                "rows": int(len(allx))}}
    if a.lags and a.method == "tica":
        tvl = {}
        for L in (int(v) for v in a.lags.split(",")):
            lamL = tica(series, L, a.n, weights if a.weights == "bias" else None)[0]
            tvl[str(L)] = [None if not (0 < l < 1) or dt is None else float(-L * dt / math.log(l)) for l in lamL]
        out["timescales_vs_lag"] = tvl
    txt = yaml.safe_dump(out, sort_keys=False)
    if a.out:
        open(a.out, "w").write(txt)
    else:
        sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
