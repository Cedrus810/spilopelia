"""Markov state model from colvar files (2026-12-16, TODOLIST 1215 H23; no OpenMM, no torch).

    PYTHONPATH=src python -m om_sampling.analysis.msm RUN_DIR [RUN_DIR ...] --cvs x[,y] --states 50 --lag 10
        [--lags 1,2,5,10,20] [--discard 0.1] [--grid] [--seed 1] [--macro n [--ck K]] [--out msm.json]

Discretization: k-means (--states centres, k-means++ then Lloyd, on the CVs standardized over all kept rows; periodic
CVs are embedded as cos / sin first) or, with --grid and one CV, equal-width bins over its range. Counts at lag tau
(rows) from every run (pairs never cross runs); the largest strongly connected set is kept (Tarjan on counts > 0).
Reversible maximum-likelihood transition matrix (the classic fixed-point iteration x_ij <- (c_ij + c_ji) /
(c_i/x_i + c_j/x_j), x_i = sum_j x_ij, to max relative change < 1e-12), stationary distribution pi = x_i / sum x,
eigenvalues -> implied timescales t_k = -tau dt / ln lambda_k (dt from time_ps). --lags gives the timescales vs lag
(the usual Markovianity check). For --grid, F(bin) = -kT ln pi (min 0; states outside the connected set null).
kT from the first run's run.temperature_K (if present). Unbiased dynamics only: biased runs give the MSM of the
biased dynamics. No conclusions are written.

--A / --B "NAME:cv=lo,hi[&cv2=lo,hi]" (2026-12-16, TODOLIST 1215 H41): mean first passage times between two sets of
microstates, those whose centre lies in the box (connected set only). For target set B, m_i = 0 on B and
m_i = tau dt + sum_j T_ij m_j elsewhere (one linear solve); MFPT(A -> B) = sum_{i in A} pi_i m_i / sum_{i in A} pi_i
(start in A distributed as pi restricted to A), and the same for B -> A; rates 1 / MFPT. Output "mfpt_ps".

Inputs may also be colvar-style FILES (2026-12-16, TODOLIST 1215 H90; e.g. analysis.driver output; no config: no
periodic embedding, no kT); --dt-ps gives the row spacing when there is no time_ps column.

--macro n (2026-12-16, TODOLIST 1215 H54): PCCA+ (Deuflhard & Weber, Linear Algebra Appl. 398, 161 (2005)) on the
connected set: the n leading right eigenvectors of T (pi-orthonormal, reversible T), the inner-simplex initial guess
for the vertices, memberships chi = X A (A = inverse of the vertex rows); no further optimisation of A (the initial
guess, as e.g. Roeblitz & Weber 2013 start from), memberships clipped to [0, 1] and renormalised. Each microstate goes
to its largest membership (crisp). Output "macro": per microstate its macrostate and memberships, macrostate
probabilities (sum of pi), and the coarse transition matrix (chi^T diag(pi) T chi)(chi^T diag(pi) chi)^-1 at the lag.

--ck K with --macro (2026-12-16, TODOLIST 1215 H105): Chapman-Kolmogorov test on the crisp macrostates S_a. For
k = 1..K: predicted P_ab(k tau) = p0_a T^k 1_{S_b} with p0_a = pi restricted to S_a (normalised); estimated from the
counts at lag k tau (restricted to the connected set, rows normalised) with the same start weights (states without
counts at that lag left out and p0 renormalised), plus the number of counted transitions out of S_a (n_ab / n for a
binomial error). Output "ck": {k, predicted (K, n, n), estimated, counts_from (K, n)}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .opes_dg import read_colvar


def kmeans(X, k, rng, iters=50):
    c = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(c)[None]) ** 2).sum(-1), axis=1)
        c.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
    c = np.array(c)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        c = np.array([X[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])
    return np.argmin(((X[:, None, :] - c[None]) ** 2).sum(-1), axis=1), c


def count_matrix(dtrajs, n, lag):
    C = np.zeros((n, n))
    for d in dtrajs:
        if len(d) > lag:
            np.add.at(C, (d[:-lag], d[lag:]), 1.0)
    return C


def largest_connected(C) -> np.ndarray:
    """indices of the largest strongly connected set of the graph with edges C_ij > 0 (Tarjan, iterative)."""
    n = len(C)
    adj = [np.flatnonzero(C[i] > 0) for i in range(n)]
    index, low, on, stack, comps, counter = [-1] * n, [0] * n, [False] * n, [], [], [0]
    for v0 in range(n):
        if index[v0] >= 0:
            continue
        work = [(v0, 0)]
        while work:
            v, i = work.pop()
            if i == 0:
                index[v] = low[v] = counter[0]
                counter[0] += 1
                stack.append(v)
                on[v] = True
            recurse = False
            for j in range(i, len(adj[v])):
                w = int(adj[v][j])
                if index[w] < 0:
                    work.append((v, j + 1))
                    work.append((w, 0))
                    recurse = True
                    break
                if on[w]:
                    low[v] = min(low[v], index[w])
            if recurse:
                continue
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on[w] = False
                    comp.append(w)
                    if w == v:
                        break
                comps.append(comp)
            if work:
                u = work[-1][0]
                low[u] = min(low[u], low[v])
    return np.array(sorted(max(comps, key=len)))


def reversible_mle(C, tol=1e-12, max_iter=100000):
    """(T, pi) reversible MLE of a connected count matrix."""
    Cs = C + C.T
    ci = C.sum(1)
    x = Cs / 2.0
    xi = x.sum(1)
    for _ in range(max_iter):
        denom = ci[:, None] / xi[:, None] + ci[None, :] / xi[None, :]
        xn = np.where(Cs > 0, Cs / np.where(denom > 0, denom, 1.0), 0.0)
        xin = xn.sum(1)
        if np.max(np.abs(xin - xi) / np.maximum(xi, 1e-300)) < tol:
            x, xi = xn, xin
            break
        x, xi = xn, xin
    T = x / xi[:, None]
    return T, xi / xi.sum()


def timescales(T, lag_time):
    ev = np.sort(np.real(np.linalg.eigvals(T)))[::-1]
    ev = ev[1:]
    return [float(-lag_time / math.log(l)) if 0 < l < 1 else None for l in ev]


def mfpt(T, pi, a_mask, b_mask, lag_time) -> float:
    """MFPT from the pi-weighted states of a_mask to the set b_mask (lag_time per step of T)."""
    n = len(T)
    if not a_mask.any() or not b_mask.any() or (a_mask & b_mask).any():
        raise ValueError("MFPT: both state sets must be non-empty and disjoint")
    U = ~b_mask
    m = np.zeros(n)
    m[U] = np.linalg.solve(np.eye(int(U.sum())) - T[np.ix_(U, U)], np.full(int(U.sum()), float(lag_time)))
    return float((pi[a_mask] * m[a_mask]).sum() / pi[a_mask].sum())


def pcca(T, pi, n):
    """PCCA+ memberships chi (states, n) with the inner-simplex vertices; returns (chi, crisp assignment)."""
    T = np.asarray(T, dtype=np.float64)
    if n < 2 or n > len(T):
        raise ValueError(f"PCCA+: need 2 <= n <= {len(T)} macrostates")
    sq = np.sqrt(pi)
    S = sq[:, None] * T / sq[None, :]                       # symmetric for reversible T
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    order = np.argsort(w)[::-1][:n]
    X = V[:, order] / sq[:, None]                           # right eigenvectors, pi-orthonormal
    X[:, 0] = 1.0                                           # the stationary one is the constant vector
    idx = [int(np.argmax(np.linalg.norm(X - X.mean(0), axis=1)))]   # inner simplex (Deuflhard & Weber)
    Y = X.copy()
    for k in range(1, n):
        Y = X - X[idx[0]]
        if k > 1:
            Q, _ = np.linalg.qr(Y[idx[1:]].T)
            Y = Y - (Y @ Q) @ Q.T
        idx.append(int(np.argmax(np.linalg.norm(Y, axis=1))))
    A = np.linalg.inv(X[idx])
    chi = np.clip(X @ A, 0.0, None)
    chi /= chi.sum(axis=1, keepdims=True)
    return chi, np.argmax(chi, axis=1)


def run(run_dirs, cvs, n_states, lag, lags=None, discard=0.1, grid=False, seed=1, a_box=None, b_box=None,
        macro=None, dt_ps=None, ck=None, model=None) -> dict:
    from ..spec.config import load_config
    rows, dt, period, kt, first = [], None, {}, None, []
    for d in run_dirs:
        is_file = os.path.isfile(d)                      # a colvar-style file (analysis.driver output; H90)
        names, data = read_colvar(d if is_file else os.path.join(d, "colvar.dat"))
        try:
            if is_file:
                raise FileNotFoundError
            cfg = load_config(os.path.join(d, "config.resolved.yaml"))
            period.update({c.name: c.period for c in cfg.cvs})
            t = (cfg.extra.get("run") or {}).get("temperature_K")
            kt = kt or (None if t is None else 0.0083144626 * float(t))
        except FileNotFoundError:
            pass
        bad = [c for c in cvs if c not in names]
        if bad:
            raise ValueError(f"{d}: CVs {bad} not in colvar columns {names}")
        k0 = int(math.floor(discard * len(data)))
        first.append(k0)
        data = data[k0:]
        rows.append(data[:, [names.index(c) for c in cvs]])
        if len(data) > 1 and "time_ps" in names:
            dt = float(np.median(np.diff(data[:, names.index("time_ps")])))
        elif dt_ps is not None:
            dt = dt_ps
    allx = np.vstack(rows)
    if grid:
        if len(cvs) != 1:
            raise ValueError("--grid takes one CV")
        edges = np.linspace(allx.min(), np.nextafter(allx.max(), np.inf), n_states + 1)
        dtrajs = [np.clip(np.digitize(r[:, 0], edges) - 1, 0, n_states - 1) for r in rows]
        centres = 0.5 * (edges[1:] + edges[:-1])
    else:
        def embed(X):
            cols = []
            for j, c in enumerate(cvs):
                if period.get(c, 0.0) > 0:
                    a = 2 * math.pi * X[:, j] / period[c]
                    cols += [np.cos(a), np.sin(a)]
                else:
                    cols.append(X[:, j])
            return np.column_stack(cols)
        E = embed(allx)
        mu, sd = E.mean(0), E.std(0) + 1e-12
        lab, _ = kmeans((E - mu) / sd, n_states, np.random.default_rng(seed))
        sizes = np.cumsum([0] + [len(r) for r in rows])
        dtrajs = [lab[a:b] for a, b in zip(sizes[:-1], sizes[1:])]
        centres = np.array([allx[lab == j].mean(0) if np.any(lab == j) else np.full(len(cvs), np.nan)
                            for j in range(n_states)])
        for j, c in enumerate(cvs):                          # circular mean in +-period/2: the plain mean of a state across the boundary lies far outside it (2026-12-23)
            p = period.get(c, 0.0)
            if p > 0:
                z = np.exp(2j * math.pi * allx[:, j] / p)
                s = np.bincount(lab, z.real, n_states) + 1j * np.bincount(lab, z.imag, n_states)
                centres[:, j] = np.where(np.isfinite(centres[:, j]), np.angle(s) * p / (2 * math.pi), np.nan)
    C = count_matrix(dtrajs, n_states, lag)
    keep = largest_connected(C)
    T, pi = reversible_mle(C[np.ix_(keep, keep)])
    if model is not None:                                # filled for analysis.tpt / runtime.ts_shoot (2026-12-23)
        model.update(T=T, pi=pi, keep=keep, counts=C[np.ix_(keep, keep)], dtrajs=dtrajs, rows=rows, dt=dt, kt=kt, period=period,
                     centres=np.asarray(centres, dtype=np.float64).reshape(n_states, -1), lag_time=lag * (dt or 1.0), first=first)
    its = timescales(T, lag * (dt or 1.0))
    out = {"cvs": cvs, "states": n_states, "connected": int(len(keep)), "lag_rows": lag, "row_dt_ps": dt,
           "timescales_ps": its[:10], "pi": {int(k): float(p) for k, p in zip(keep, pi)},
           "centres": np.asarray(centres).tolist()}
    if lags:
        out["timescales_vs_lag"] = {}
        for L in lags:
            CL = count_matrix(dtrajs, n_states, L)
            kL = largest_connected(CL)
            TL, _ = reversible_mle(CL[np.ix_(kL, kL)])
            out["timescales_vs_lag"][str(L)] = timescales(TL, L * (dt or 1.0))[:5]
    if macro:
        chi, crisp = pcca(T, pi, int(macro))
        D = np.diag(pi)
        Tc = (chi.T @ D @ T @ chi) @ np.linalg.inv(chi.T @ D @ chi)
        out["macro"] = {"n": int(macro), "assignment": {int(k): int(a) for k, a in zip(keep, crisp)},
                        "memberships": {int(k): [float(v) for v in row] for k, row in zip(keep, chi)},
                        "pi": [float(pi[crisp == m].sum()) for m in range(int(macro))],
                        "T": Tc.tolist()}
        if ck:
            sets = [crisp == m for m in range(int(macro))]
            pred, est, cnt = [], [], []
            for k in range(1, int(ck) + 1):
                Tk = np.linalg.matrix_power(T, k)
                Ck = count_matrix(dtrajs, n_states, k * lag)[np.ix_(keep, keep)].astype(np.float64)
                rs = Ck.sum(1)
                P, E, N = [], [], []
                for sa in sets:
                    p0 = np.where(sa, pi, 0.0)
                    pk = (p0 / p0.sum()) @ Tk
                    P.append([float(pk[sb].sum()) for sb in sets])
                    w = np.where(sa & (rs > 0), pi, 0.0)
                    row = ((w / w.sum())[:, None] * Ck / np.maximum(rs, 1.0)[:, None]).sum(0) if w.sum() > 0 \
                        else np.full(len(pi), np.nan)
                    E.append([float(row[sb].sum()) for sb in sets])
                    N.append(float(rs[sa].sum()))
                pred.append(P)
                est.append(E)
                cnt.append(N)
            out["ck"] = {"k": list(range(1, int(ck) + 1)), "predicted": pred, "estimated": est, "counts_from": cnt}
    if a_box is not None and b_box is not None:
        cen = np.atleast_2d(np.asarray(centres, dtype=np.float64).reshape(n_states, -1))[keep]

        def inside(box):
            ok = np.ones(len(cen), dtype=bool)
            for cv, lo, hi in box:
                if cv not in cvs:
                    raise ValueError(f"state CV {cv!r} not among --cvs {cvs}")
                v = cen[:, cvs.index(cv)]
                ok &= (v >= lo) & (v <= hi)
            return ok
        am, bm = inside(a_box), inside(b_box)
        tl = lag * (dt or 1.0)
        out["mfpt_ps"] = {"A->B": mfpt(T, pi, am, bm, tl), "B->A": mfpt(T, pi, bm, am, tl),
                          "states_A": int(am.sum()), "states_B": int(bm.sum())}
    if grid and kt is not None:
        F = np.full(n_states, np.nan)
        F[keep] = -kt * np.log(pi)
        out["F"] = [None if not np.isfinite(v) else float(v - np.nanmin(F)) for v in F]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--cvs", required=True)
    ap.add_argument("--states", type=int, default=50)
    ap.add_argument("--lag", type=int, required=True)
    ap.add_argument("--lags", default=None)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--A", dest="a", default=None, help='"A:cv=lo,hi" (with --B: mean first passage times)')
    ap.add_argument("--B", dest="b", default=None)
    ap.add_argument("--macro", type=int, default=None, help="PCCA+ into this many macrostates")
    ap.add_argument("--dt-ps", type=float, default=None, help="row spacing (ps) for colvar files without time_ps")
    ap.add_argument("--ck", type=int, default=None, help="Chapman-Kolmogorov test up to K lags (needs --macro)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from .opes_dg import parse_state
    a_box = None if a.a is None else parse_state(a.a)[1]
    b_box = None if a.b is None else parse_state(a.b)[1]
    lags = None if a.lags is None else [int(v) for v in a.lags.split(",")]
    if a.ck and not a.macro:
        raise SystemExit("--ck needs --macro (the sets of the test)")
    res = run(a.run_dirs, [c.strip() for c in a.cvs.split(",")], a.states, a.lag, lags, a.discard, a.grid, a.seed, a_box, b_box, a.macro,
              a.dt_ps, a.ck)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
