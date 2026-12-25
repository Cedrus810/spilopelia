"""Steered-MD work and Jarzynski free energies from colvar files (2026-12-16, TODOLIST 1215 H12; no OpenMM, no torch).

    PYTHONPATH=src python -m om_sampling.analysis.smd_work RUN_DIR [RUN_DIR ...] [--bootstrap 200] [--out w.json]

Each RUN_DIR is a run with static biases whose update_schedule moves them (spec/bias.py: the value at boundary step b
governs steps (b, b + n], n = run.segment_steps). The configuration x_b of the boundary sample at step b was generated
under the parameters lambda(b - n); switching to lambda(b) there costs
    dW_b = U(x_b; lambda(b)) - U(x_b; lambda(b - n))      (U = all static biases, om_sampling.bias.reference.energy)
which is the exact protocol work of this piecewise-constant switching (no time-step approximation). colvar.dat must
hold every boundary (consecutive steps n apart, from step 0); the cumulative work W(b) = sum of dW up to b.
Over the runs (same config and schedule, independent seeds), per boundary:
    Jarzynski  dF = -kT ln <exp(-W/kT)>;   cumulant  dF2 = <W> - var(W) / (2 kT);   and <W>, sd(W)
with a bootstrap standard error of the Jarzynski estimate (resampling runs). dF is the free-energy difference between
the biased ensembles lambda(0) and lambda(b) (to get a PMF along the pulled CV, unbias with the stiff-spring argument
or Hummer-Szabo; not done here). kJ/mol, kT from run.temperature_K. No conclusions are written.

--reverse RUN_DIR ... (2026-12-16, TODOLIST 1215 H45): runs of the time-reversed protocol (lambda(end) -> lambda(0)).
With the forward final works W_F and the reverse final works W_R, the Crooks / Bennett acceptance-ratio estimate
(Shirts et al., PRL 91, 140601 (2003)) solves sum_F f(M + (W_F - dF)/kT) = sum_R f(-M + (W_R + dF)/kT), f(x) =
1 / (1 + e^x), M = ln(n_F / n_R), for dF (forward direction; bisection on the monotone difference) with a bootstrap
standard error (runs resampled in both directions). Output "bar": {dF, dF_se, dF_ci95, n_F, n_R, ...}.
Checks (2026-12-22, plan 12-16 ticket T140), errors: a run listed twice; a run that stops before the end of its schedule
(its last work is not W(end)); a reverse protocol that is not the forward one backwards at every boundary (values,
segment_steps, the other static biases, temperature). Without --reverse unfinished runs are still analysed up to the
common length, with "complete": false.
Diagnostics in "bar": overlap = N sum_n w_F(n) w_R(n) over the pooled works (the off-diagonal of the two-state MBAR
overlap matrix, scaled: 1 = the distributions p_F(W) and p_R(-W) coincide, 0 = no work value is likely in both);
ranges_overlap (do [min, max] of W_F and -W_R intersect); second_law_bounds [-<W_R>, <W_F>], between which dF lies on
average; dissipation_mean (<W_F> + <W_R>) / 2, >= 0 on average (negative beyond noise = a sign or protocol error). With
an overlap near 0 the BAR value rests on the tails and dF_se is too small: more replicas or a slower pull.

--pmf CV --bins N [--range=lo,hi] (2026-12-16, TODOLIST 1215 H46): the unbiased free energy along CV by Hummer & Szabo
(PNAS 98, 3658 (2001), eq. 7 with the histogram estimator): over boundaries t with Z_t = <exp(-W_t/kT)> (runs),
    G(z) = -kT ln [ sum_t <delta(z - z_t) exp(-W_t/kT)> / Z_t ] / [ sum_t exp(-u(z, t)/kT) / Z_t ]
u(z, t) = the static biases at boundary t's parameters evaluated with CV = bin centre z (biases on other CVs are
refused); delta -> the bin's indicator / width. Shifted to min 0, kJ/mol; bootstrap se over runs (each bootstrap curve
offset-aligned to G by its mean difference, so the se is that of the shape, not of the min-0 shift). Output "pmf".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .opes_dg import read_colvar


def work_series(cfg, names, data):
    """(steps, W cumulative) for one run."""
    from ..bias.reference import energy
    from ..spec.bias import STATIC_KINDS
    run = cfg.extra.get("run") or {}
    n = int(run["segment_steps"])
    steps = data[:, names.index("step")].astype(np.int64)
    if len(steps) == 0 or steps[0] != 0 or np.any(np.diff(steps) != n):
        raise ValueError(f"colvar must hold every boundary from step 0, {n} steps apart")
    biases = [b for b in cfg.biases if b.kind in STATIC_KINDS]
    if any(b.kind == "abmd" for b in biases):
        raise ValueError("abmd biases depend on the Sidecar's rhomin history: not supported by smd_work")
    if not any(b.update_schedule for b in biases):
        raise ValueError("no static bias with an update_schedule: nothing is pulled")
    periods = {c.name: c.period for c in cfg.cvs}
    cvs = [c.name for c in cfg.cvs if c.name in names]

    def params(step):
        out = {}
        for b in biases:
            out.update(b.scheduled_values(int(step)))
        return out

    W = np.zeros(len(steps))
    for i in range(1, len(steps)):
        vals = {c: float(data[i, names.index(c)]) for c in cvs}
        dw = energy(biases, vals, periods, params(steps[i])) - energy(biases, vals, periods, params(steps[i] - n))
        W[i] = W[i - 1] + dw
    return steps, W


def protocol(cfg) -> dict:
    """the pulling protocol of a run: segment_steps, last schedule step, and every static bias's parameters at each
    boundary 0, n, ..., end."""
    from ..spec.bias import STATIC_KINDS
    n = int((cfg.extra.get("run") or {})["segment_steps"])
    biases = [b for b in cfg.biases if b.kind in STATIC_KINDS]
    end = max(int(b.update_schedule[-1]["step"]) for b in biases if b.update_schedule)
    names = sorted({k for b in biases for k in b.global_parameters()})
    rows = []
    for step in range(0, end + 1, n):
        p = {}
        for b in biases:
            p.update(b.global_parameters())
            p.update(b.scheduled_values(step))
        rows.append([p[k] for k in names])
    return {"n": n, "end": end, "names": names, "values": np.array(rows),
            "static": [{k: v for k, v in b.to_dict().items() if k not in ("update_schedule", "at", "kappa")} for b in biases]}


def check_reverse(pf: dict, pr: dict, where: str) -> None:
    """pr is pf run backwards, boundary by boundary (rounding of the linear interpolation allowed)."""
    bad = [k for k in ("n", "end", "names", "static") if pf[k] != pr[k]]
    if bad:
        what = {"n": "segment_steps", "end": "length", "names": "bias parameters", "static": "static biases"}
        raise ValueError(f"{where}: the reverse protocol differs from the forward one in {[what[k] for k in bad]}")
    a, b = pf["values"], pr["values"][::-1]
    if np.any(np.abs(a - b) > 1e-12 * np.maximum(1.0, np.abs(a))):
        i, j = np.unravel_index(int(np.argmax(np.abs(a - b))), a.shape)
        raise ValueError(f"{where}: not the forward protocol backwards: {pf['names'][j]} is {a[i, j]!r} at forward step "
                         f"{i * pf['n']} and {b[i, j]!r} at the matching reverse step")


def overlap(wf, wr, df: float, kt: float) -> float:
    """the module docstring's overlap (0-1) at the BAR estimate df."""
    w = np.concatenate([np.asarray(wf, dtype=np.float64), -np.asarray(wr, dtype=np.float64)])
    nf, nr = len(wf), len(wr)
    x = np.clip(-(w - df) / kt, -700, 700)
    pf = 1.0 / (nf + nr * np.exp(x))
    return float(len(w) * np.sum(pf * pf * np.exp(x)))


def jarzynski(W: np.ndarray, kt: float) -> float:
    a = -W / kt
    return float(-kt * (np.log(np.mean(np.exp(a - a.max()))) + a.max()))


def bar(wf, wr, kt: float, tol: float = 1e-10) -> float:
    """Crooks-BAR free energy (forward direction) from forward / reverse final works (kJ/mol)."""
    wf, wr = np.asarray(wf, dtype=np.float64), np.asarray(wr, dtype=np.float64)
    M = math.log(len(wf) / len(wr))

    def g(df):
        a = M + (wf - df) / kt
        b = -M + (wr + df) / kt
        return float(np.sum(0.5 * (1 - np.tanh(a / 2))) - np.sum(0.5 * (1 - np.tanh(b / 2))))
    lo, hi = float(min(wf.min(), -wr.max())) - 50 * kt, float(max(wf.max(), -wr.min())) + 50 * kt
    for _ in range(200):                                # g increases with df
        mid = 0.5 * (lo + hi)
        if g(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def final_works(run_dirs, forward: dict | None = None):
    """final works of complete runs; forward: the protocol they must run backwards."""
    from ..spec.config import load_config
    W, kts = [], set()
    for d in run_dirs:
        cfg = load_config(os.path.join(d, "config.resolved.yaml"))
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        pr = protocol(cfg)
        if forward is not None:
            check_reverse(forward, pr, d)
        steps, w = work_series(cfg, names, data)
        if steps[-1] < pr["end"]:
            raise ValueError(f"{d}: stops at step {steps[-1]} of {pr['end']}; its final work is missing")
        W.append(w[-1])
        kts.add(0.0083144626 * float((cfg.extra.get("run") or {})["temperature_K"]))
    return np.array(W), kts


def hummer_szabo(Z, W, kt, edges, u_tz):
    """Z (runs, boundaries) CV values, W (runs, boundaries) works, u_tz (boundaries, bins) bias at bin centres."""
    a = -W / kt
    m = a.max()
    ew = np.exp(a - m)                                       # common shift m cancels between numerator / denominator
    zt = ew.mean(axis=0)                                     # Z_t * exp(-m)
    idx = np.digitize(Z, edges) - 1
    nb = len(edges) - 1
    num = np.zeros(nb)
    for t in range(W.shape[1]):
        h = np.zeros(nb)
        ok = (idx[:, t] >= 0) & (idx[:, t] < nb)
        np.add.at(h, idx[ok, t], ew[ok, t])
        num += h / len(W) / zt[t]
    num /= np.diff(edges)
    den = (np.exp(-u_tz / kt) / zt[:, None]).sum(axis=0)
    with np.errstate(divide="ignore"):
        G = -kt * np.log(num / den)
    G[~np.isfinite(G)] = np.nan
    return G - np.nanmin(G)


def run(run_dirs, bootstrap: int = 200, seed: int = 1, reverse=None, pmf_cv=None, bins=30, rng_z=None) -> dict:
    from ..spec.config import load_config
    series, kts, steps0, zs = [], set(), None, []
    where = [os.path.realpath(d) for d in list(run_dirs) + list(reverse or [])]
    if len(set(where)) != len(where):
        raise ValueError(f"a run is listed twice: {sorted({d for d in where if where.count(d) > 1})}")
    pf, short = None, []
    for d in run_dirs:
        cfg = load_config(os.path.join(d, "config.resolved.yaml"))
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        steps, W = work_series(cfg, names, data)
        p = protocol(cfg)
        pf = pf or p
        if p["n"] != pf["n"] or p["end"] != pf["end"] or p["names"] != pf["names"] or p["static"] != pf["static"] \
                or not np.array_equal(p["values"], pf["values"]):
            raise ValueError(f"{d}: another protocol than {run_dirs[0]}")
        if steps[-1] < p["end"]:
            short.append((d, int(steps[-1])))
        if pmf_cv is not None:
            if pmf_cv not in names:
                raise ValueError(f"--pmf {pmf_cv!r} not in colvar columns {names}")
            zs.append(data[:, names.index(pmf_cv)])
        kts.add(0.0083144626 * float((cfg.extra.get("run") or {})["temperature_K"]))
        series.append(W)
        steps0 = steps if steps0 is None or len(steps) < len(steps0) else steps0
    if len(kts) != 1:
        raise ValueError(f"runs at different temperatures {sorted(kts)}")
    kt = kts.pop()
    m = min(len(w) for w in series)
    Wm = np.array([w[:m] for w in series])              # (runs, boundaries), the common prefix
    rng = np.random.default_rng(seed)
    out_rows = []
    boot = rng.integers(0, len(Wm), size=(bootstrap, len(Wm))) if bootstrap and len(Wm) > 1 else None
    for i in range(m):
        w = Wm[:, i]
        row = {"step": int(steps0[i]), "W_mean": float(w.mean()), "W_sd": float(w.std(ddof=1)) if len(w) > 1 else None,
               "dF_jarzynski": jarzynski(w, kt),
               "dF_cumulant2": float(w.mean() - (w.var(ddof=1) if len(w) > 1 else 0.0) / (2 * kt))}
        if boot is not None:
            row["dF_jarzynski_se"] = float(np.std([jarzynski(w[b], kt) for b in boot], ddof=1))
        out_rows.append(row)
    out = {"runs": list(run_dirs), "kT": kt, "boundaries": m, "work_final": [float(x) for x in Wm[:, -1]],
           "complete": not short, "protocol_end": pf["end"], "series": out_rows}
    if pmf_cv is not None:
        from ..bias.reference import energy
        from ..spec.bias import STATIC_KINDS
        biases = [b for b in cfg.biases if b.kind in STATIC_KINDS]
        other = sorted({c for b in biases for c in b.cvs} - {pmf_cv})
        if other:
            raise ValueError(f"--pmf {pmf_cv}: the static biases also act on {other}")
        Z = np.array([z[:m] for z in zs])
        lo, hi = (float(Z.min()), float(Z.max())) if rng_z is None else rng_z
        edges = np.linspace(lo, hi, bins + 1)
        edges[-1] = np.nextafter(edges[-1], np.inf)
        mid = 0.5 * (edges[1:] + edges[:-1])
        periods = {c.name: c.period for c in cfg.cvs}

        def par(step):
            o = {}
            for b in biases:
                o.update(b.scheduled_values(int(step)))
            return o
        u_tz = np.array([[energy(biases, {pmf_cv: float(z)}, periods, par(st)) for z in mid] for st in steps0[:m]])
        G = hummer_szabo(Z, Wm, kt, edges, u_tz)
        p = {"cv": pmf_cv, "bins": mid.tolist(), "G": [None if not np.isfinite(v) else float(v) for v in G]}
        if boot is not None:
            Gb = np.array([hummer_szabo(Z[b], Wm[b], kt, edges, u_tz) for b in boot])
            Gb -= np.nanmean(Gb - G[None, :], axis=1, keepdims=True)   # align the arbitrary offset to G's
            se = np.nanstd(Gb, axis=0, ddof=1)
            p["G_se"] = [None if not np.isfinite(v) else float(v) for v in se]
        out["pmf"] = p
    if reverse:
        if short:
            raise ValueError(f"forward runs stop before step {pf['end']}: {short}; their final work is missing")
        wr, kr = final_works(reverse, pf)
        if kr != {kt}:
            raise ValueError(f"reverse runs at a different temperature {sorted(kr)}")
        wf = Wm[:, -1]
        df = bar(wf, wr, kt)
        b = {"dF": df, "overlap": overlap(wf, wr, df, kt),
             "ranges_overlap": bool(wf.min() <= (-wr).max() and (-wr).min() <= wf.max()),
             "second_law_bounds": [float(-wr.mean()), float(wf.mean())],
             "dissipation_mean": float(0.5 * (wf.mean() + wr.mean())), "n_F": int(len(wf)), "n_R": int(len(wr)), "work_reverse": wr.tolist()}
        if bootstrap and len(wf) > 1 and len(wr) > 1:
            bs = [bar(wf[rng.integers(0, len(wf), len(wf))], wr[rng.integers(0, len(wr), len(wr))], kt)
                  for _ in range(bootstrap)]
            b["dF_se"] = float(np.std(bs, ddof=1))
            b["dF_ci95"] = [float(v) for v in np.percentile(bs, [2.5, 97.5])]
        out["bar"] = b
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--reverse", nargs="+", default=None, help="runs of the reversed protocol (Crooks-BAR)")
    ap.add_argument("--pmf", default=None, help="CV for the Hummer-Szabo PMF")
    ap.add_argument("--bins", type=int, default=30)
    ap.add_argument("--range", default=None, help="lo,hi for --pmf (use --range=lo,hi for negative lo)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rz = None if a.range is None else tuple(float(v) for v in a.range.split(","))
    res = run(a.run_dirs, a.bootstrap, reverse=a.reverse, pmf_cv=a.pmf, bins=a.bins, rng_z=rz)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
