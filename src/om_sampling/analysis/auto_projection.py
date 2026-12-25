"""Projection, number of dimensions and kernel width for opes_kernels from unbiased runs (2026-12-24, TODOLIST C). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.auto_projection RUN_DIR [RUN_DIR ...] --readouts d1,d2,... --lag 20 --plan-ps 2000
        [--event EVENT_DRIVEN_DIR/event.json] [--independent 100] [--sigma 1.0] [--max-dims 4] [--ridge 0.1] [--discard 0.1] [--out bias.yaml]

Only unbiased runs: on a trajectory whose bias keeps changing, slowness and barriers rank directions wrongly (experiments/2026-12-15_tica_bus), so a run with any bias
in its config.resolved.yaml is refused. Two kinds of rows, because neither finds the other's:
  modes    TICA at --lag (in rows) on the standardized readouts, C(tau) v = l (C(0) + ridge) v, pooled over the runs. Relaxation time t of a mode from the
           autocorrelation of its own projection at the lag. Kept if t > the lag (shorter ones are not resolved) and if an unbiased run of --plan-ps would hold fewer
           than --independent independent samples of it, plan / (2 t): the others average out without a bias. These are motions the runs show often.
  event    the direction of a rare event (--event: runtime.event_driven's event.json, same readouts). One short visit carries almost no weight in C(0) and C(tau),
           so TICA does not put it among the slow modes (ala2, 13 runs: experiments/2026-12-24_auto_projection). First row when given.
Units: C(0) - C(tau) is the covariance of the motion faster than the lag. The rows are made orthonormal in it, in the order above (Gram-Schmidt: the span is that
of the kept rows, the first row keeps its direction): every kernel coordinate then has fast fluctuations of sd 1, uncorrelated with the others, and one number --sigma, the
kernel width in that unit, serves every dimension and system (1.0: experiments/2026-12-24_auto_projection). What is left of a mode after the earlier rows must
itself pass the two conditions above, else the row is dropped: an event and a mode are often the same motion, and their difference is noise.

Output: the keys `projection`, `projection_offset` (0 at the mean of the readouts), `sigma` of an opes_kernels bias on --readouts (same order), and per row where it
comes from, its relaxation time and the norm of its coefficients. No slow direction at all: no rows, and exit code 3. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def covariances(series, lag: int):
    """(mean, C(0), C(lag)) pooled over the runs, pairs inside a run only, both symmetrized over the pair"""
    X = np.vstack(series)
    mu, n = X.mean(0), X.shape[1]
    c0, ct, m = np.zeros((n, n)), np.zeros((n, n)), 0
    for x in series:
        if len(x) <= lag:
            continue
        a, b = x[:-lag] - mu, x[lag:] - mu
        c0 += a.T @ a + b.T @ b
        ct += a.T @ b + b.T @ a
        m += 2 * len(a)
    if not m:
        raise ValueError(f"auto_projection: no run is longer than the lag of {lag} rows")
    return mu, c0 / m, ct / m


def build(series, dt_ps: float, lag: int, plan_ps: float, independent: float = 100.0, event=None, sigma: float = 1.0, max_dims: int = 4, ridge: float = 0.1) -> dict:
    """series: [(rows, readouts)]; event: a direction (coefficients on the readouts) or None"""
    series = [np.asarray(x, dtype=np.float64) for x in series]
    if lag < 1 or min(plan_ps, independent, sigma, ridge, dt_ps) <= 0 or not 1 <= max_dims <= 8:
        raise ValueError("auto_projection: lag >= 1, 1 <= max_dims <= 8, everything else > 0")
    mu, c0, ct = covariances(series, lag)
    sd = np.sqrt(np.diag(c0))
    live = sd > 1e-12 * np.maximum(1.0, np.abs(mu))                    # a constant readout carries nothing
    s = np.where(live, sd, np.inf)
    z0, zt = c0 / s / s[:, None], ct / s / s[:, None]
    w, u = np.linalg.eigh(z0 + ridge * np.eye(len(s)))
    u = u / np.sqrt(w)
    lam, v = np.linalg.eigh(u.T @ zt @ u)
    V = ((u @ v[:, ::-1]) / s[:, None]).T                              # rows on the raw readouts, slowest first
    tau, rows, found = lag * dt_ps, [], []

    def relaxation(a):
        r = float(a @ ct @ a) / float(a @ c0 @ a)
        return float(-tau / np.log(r)) if 0 < r < 1 else 0.0
    if event is not None:
        e = np.asarray(event, dtype=np.float64)
        if e.shape != mu.shape or not np.isfinite(e).all() or not (e * live).any():
            raise ValueError(f"auto_projection: the event direction needs {len(mu)} finite coefficients, not all zero")
        rows.append(("event", e * live, relaxation(e * live)))
    for k, a in enumerate(V):
        t = relaxation(a)
        found.append(t)
        if t > tau and plan_ps / (2 * t) < independent:
            rows.append((f"mode{k}", a, t))
    F = c0 - ct                                                        # the motion faster than the lag
    A, info = [], []
    for source, a, t in rows:
        if len(A) == max_dims:
            break
        size = float(a @ F @ a)
        if size <= 0:
            continue
        b = a / np.sqrt(size)
        for q in A:
            b = b - float(b @ F @ q) * q
        left = float(b @ F @ b)
        if left < 1e-12:
            continue
        b = b / np.sqrt(left)
        rest = relaxation(b)
        if A and not (rest > tau and plan_ps / (2 * rest) < independent):
            continue
        b = b if float(b @ F @ a) >= 0 else -b
        A.append(b)
        info.append({"source": source, "relaxation_ps": t, "independent_in_plan": None if t <= 0 else plan_ps / (2 * t), "coefficient_norm": float(np.linalg.norm(b))})
    A = np.array(A).reshape(-1, len(mu))
    return {"projection": A.tolist(), "projection_offset": (-A @ mu).tolist(), "sigma": [float(sigma)] * len(A), "rows": info,
            "slow_enough": len(rows), "relaxation_ps": sorted(found, reverse=True)[:10], "lag_ps": tau}


def load(run, readouts, discard):
    """(rows of the readouts, dt_ps) of a run directory or a colvar file"""
    from .opes_dg import read_colvar
    path = os.path.join(run, "colvar.dat") if os.path.isdir(run) else run
    cfg = os.path.join(run, "config.resolved.yaml")
    if os.path.isdir(run) and os.path.exists(cfg):
        from ..spec.config import load_config
        c = load_config(cfg)
        if c.biases:
            raise ValueError(f"{run}: has biases {[b.name for b in c.biases]}; only unbiased runs")
        per = [q.name for q in c.cvs if q.name in readouts and q.period > 0]
        if per:
            raise ValueError(f"{run}: {per} are periodic; use trig cos / sin CVs of them as readouts")
    names, data = read_colvar(path)
    missing = [r for r in readouts if r not in names]
    if missing or "time_ps" not in names:
        raise ValueError(f"{path}: no column {missing or 'time_ps'}")
    data = data[int(discard * len(data)):]
    t = data[:, names.index("time_ps")]
    return data[:, [names.index(r) for r in readouts]], float(t[1] - t[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--readouts", required=True)
    ap.add_argument("--lag", type=int, required=True)
    ap.add_argument("--plan-ps", type=float, required=True)
    ap.add_argument("--independent", type=float, default=100.0)
    ap.add_argument("--event", default=None)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--max-dims", type=int, default=4)
    ap.add_argument("--ridge", type=float, default=0.1)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    names = [q.strip() for q in a.readouts.split(",") if q.strip()]
    got = [load(r, names, a.discard) for r in a.runs]
    dts = [d for _, d in got]
    if max(dts) - min(dts) > 1e-6 * max(dts):
        raise ValueError(f"auto_projection: the runs have different row spacings {sorted(set(dts))} ps")
    event = None
    if a.event:
        with open(a.event) as fh:
            event = json.load(fh)["direction"]
    r = build([x for x, _ in got], dts[0], a.lag, a.plan_ps, a.independent, event, a.sigma, a.max_dims, a.ridge)
    if a.out and r["projection"]:
        import yaml
        with open(a.out, "w") as fh:
            yaml.safe_dump({"cvs": names, **{k: r[k] for k in ("projection", "projection_offset", "sigma")}}, fh, sort_keys=False)
    print(json.dumps({k: r[k] for k in ("rows", "slow_enough", "relaxation_ps", "lag_ps")}))
    return 0 if r["projection"] else 3


if __name__ == "__main__":
    sys.exit(main())
