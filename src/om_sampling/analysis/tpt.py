"""Transition path theory on a Markov state model (2026-12-23, TODOLIST 20; Metzner, Schuette and Vanden-Eijnden 2009; Noe et
al. 2009). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.tpt RUN_DIR [...] --cvs x[,y] --states 50 --lag 10 --A "A:x=lo,hi" --B "B:x=lo,hi"
        [--macro n] [--paths 10] [--discard 0.1] [--grid] [--seed 1] [--dt-ps X] [--out tpt.json]

The model is analysis.msm's (same options, same connected set). A and B: the microstates whose centre (circular mean for periodic CVs, in
+-period/2) lies in the box.
Forward committor q+ (reach B before A): sum_j T_ij q_j = q_i off A and B, 0 on A, 1 on B; q- (came last from A) the same
for the time-reversed chain (= 1 - q+ here, the model is reversible). Reactive flux f_ij = pi_i q-_i T_ij q+_j, net flux
max(f_ij - f_ji, 0). Total F = flux out of A = flux into B; outside A and B what flows in flows out ("conservation" = the
largest violation). rate A->B = F / (tau sum_i pi_i q-_i), and "mfpt" its inverse: the mean time from
entering A coming from B to the next arrival in B (msm --A --B starts from the stationary distribution in A instead).

Pathways: the path from A to B whose smallest edge is largest is taken out with that flux, again and again (--paths at most);
"fraction" = its share of F, "bottleneck" = that edge. Edges of the net flux that alone carry most: "top_edges". With --macro n,
the same fluxes summed between PCCA+ sets (A and B kept as sets of their own).

Unbiased dynamics only: the fluxes of a biased run are those of the biased dynamics; "biased_runs" lists the runs whose config
has a bias. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def committors(T, pi, a, b):
    """(q+, q-) for boolean masks a, b"""
    if not a.any() or not b.any() or (a & b).any():
        raise ValueError(f"A and B must be non-empty and disjoint sets of microstates (A {int(a.sum())}, B {int(b.sum())}, both {int((a & b).sum())})")

    def solve(P, one, zero):
        q = np.where(one, 1.0, 0.0)
        u = ~(one | zero)
        if u.any():
            q[u] = np.linalg.solve(np.eye(int(u.sum())) - P[np.ix_(u, u)], P[np.ix_(u, one)].sum(1))
        return q
    back = (pi[:, None] * T).T / pi[:, None]
    back = back / back.sum(1, keepdims=True)
    return solve(T, b, a), solve(back, a, b)


def flux(T, pi, qp, qm):
    f = pi[:, None] * qm[:, None] * T * qp[None, :]
    np.fill_diagonal(f, 0.0)
    return np.maximum(f - f.T, 0.0)


def widest_path(f, a, b):
    """(states, smallest edge) of the A -> B path whose smallest edge is largest (Dijkstra on max-min), or (None, 0)"""
    n = len(f)
    w, prev, done = np.where(a, np.inf, 0.0), np.full(n, -1), np.zeros(n, dtype=bool)
    while True:
        c = int(np.argmax(np.where(done, -1.0, w)))
        if done[c] or w[c] <= 0:
            return None, 0.0
        if b[c]:
            break
        done[c] = True
        v = np.minimum(w[c], f[c])
        better = ~done & (v > w)
        w[better], prev[better] = v[better], c
    path = [c]
    while prev[path[-1]] >= 0:
        path.append(int(prev[path[-1]]))
    return path[::-1], float(w[c])


def pathways(f, a, b, n_paths=10, stop=1e-12):
    f, out = f.copy(), []
    total = float(f[a].sum())
    while len(out) < n_paths:
        p, w = widest_path(f, a, b)
        if p is None or w <= stop * total:
            break
        e = [(i, j) for i, j in zip(p, p[1:])]
        k = int(np.argmin([f[i, j] for i, j in e]))
        out.append({"states": p, "flux": w, "fraction": w / total, "bottleneck": list(e[k])})
        for i, j in e:
            f[i, j] -= w
    return out


def analyse(T, pi, a, b, lag_time=1.0, n_paths=10, sets=None) -> dict:
    """everything on states 0..n-1 of the connected set; sets = optional label per state for the summed fluxes"""
    qp, qm = committors(T, pi, a, b)
    f = flux(T, pi, qp, qm)
    F = float(f[a].sum())
    mid = ~(a | b)
    out = {"q_plus": qp.tolist(), "q_minus": qm.tolist(), "flux_total": F / lag_time, "flux_into_B": float(f[:, b].sum()) / lag_time,
           "conservation": float(np.abs(f.sum(1) - f.sum(0))[mid].max() / F) if mid.any() and F > 0 else 0.0,
           "rate": F / (lag_time * float(pi @ qm)), "mfpt": lag_time * float(pi @ qm) / F if F > 0 else None,
           "reactive_density": (pi * qp * qm).tolist(), "paths": pathways(f, a, b, n_paths)}
    ij = np.dstack(np.unravel_index(np.argsort(f, axis=None)[::-1][:n_paths], f.shape))[0]
    out["top_edges"] = [{"from": int(i), "to": int(j), "fraction": float(f[i, j] / F), "q": [float(qp[i]), float(qp[j])]} for i, j in ij if f[i, j] > 0]
    for p in out["paths"]:
        p["flux"] /= lag_time
    if sets is not None:
        names = sorted(set(sets))
        ix = np.array([names.index(s) for s in sets])
        S = np.zeros((len(names), len(names)))
        np.add.at(S, (ix[:, None].repeat(len(ix), 1), ix[None].repeat(len(ix), 0)), f)
        S = np.maximum(S - S.T, 0.0)
        np.fill_diagonal(S, 0.0)
        out["sets"] = {"names": names, "net_fraction": (S / F).tolist(),
                       "paths": [dict(p, states=[names[i] for i in p["states"]], bottleneck=[names[i] for i in p["bottleneck"]], flux=p["flux"] / lag_time)
                                 for p in pathways(S, np.array(names) == "A", np.array(names) == "B", n_paths)]}
    return out


def in_box(centres, cvs, box):
    ok = np.ones(len(centres), dtype=bool)
    for cv, lo, hi in box:
        if cv not in cvs:
            raise ValueError(f"state CV {cv!r} not among --cvs {cvs}")
        ok &= (centres[:, cvs.index(cv)] >= lo) & (centres[:, cvs.index(cv)] <= hi)
    return ok


def biased(run_dirs) -> list:
    from ..spec.config import load_config
    out = []
    for d in run_dirs:
        c = os.path.join(d, "config.resolved.yaml")
        if os.path.exists(c):
            cfg = load_config(c)
            if cfg.biases or cfg.extra.get("sidecar"):
                out.append(str(d))
    return out


def model(run_dirs, cvs, states, lag, a_box, b_box, discard=0.1, grid=False, seed=1, dt_ps=None) -> dict:
    """msm.run's model plus the masks A and B over the connected states"""
    from .msm import run as msm_run
    m = {}
    msm_run(run_dirs, cvs, states, lag, None, discard, grid, seed, dt_ps=dt_ps, model=m)
    cen = m["centres"][m["keep"]]
    m["a"], m["b"] = in_box(cen, cvs, a_box), in_box(cen, cvs, b_box)
    return m


def run(run_dirs, cvs, states, lag, a_box, b_box, discard=0.1, grid=False, seed=1, dt_ps=None, macro=None, n_paths=10) -> dict:
    m = model(run_dirs, cvs, states, lag, a_box, b_box, discard, grid, seed, dt_ps)
    sets = None
    if macro:
        from .msm import pcca
        sets = np.array([f"m{k}" for k in pcca(m["T"], m["pi"], int(macro))[1]], dtype=object)
        sets[m["a"]], sets[m["b"]] = "A", "B"
    r = analyse(m["T"], m["pi"], m["a"], m["b"], m["lag_time"], n_paths, None if sets is None else sets.tolist())
    keep = [int(k) for k in m["keep"]]
    for p in r["paths"]:
        p["states"], p["bottleneck"] = [keep[i] for i in p["states"]], [keep[i] for i in p["bottleneck"]]
    for e in r["top_edges"]:
        e["from"], e["to"] = keep[e["from"]], keep[e["to"]]
    return {"cvs": cvs, "lag_rows": lag, "lag_time": m["lag_time"], "time_unit": "ps" if m["dt"] else "rows", "state_ids": keep,
            "centres": m["centres"][m["keep"]].tolist(), "pi": m["pi"].tolist(), "states_A": [keep[i] for i in np.flatnonzero(m["a"])],
            "states_B": [keep[i] for i in np.flatnonzero(m["b"])], "biased_runs": biased(run_dirs), **r}


def main(argv=None) -> int:
    from .opes_dg import parse_state
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--cvs", required=True)
    ap.add_argument("--states", type=int, default=50)
    ap.add_argument("--lag", type=int, required=True)
    ap.add_argument("--A", dest="a", required=True)
    ap.add_argument("--B", dest="b", required=True)
    ap.add_argument("--macro", type=int, default=None)
    ap.add_argument("--paths", type=int, default=10)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dt-ps", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = run(a.run_dirs, [c.strip() for c in a.cvs.split(",")], a.states, a.lag, parse_state(a.a)[1], parse_state(a.b)[1], a.discard, a.grid,
            a.seed, a.dt_ps, a.macro, a.paths)
    if r["biased_runs"]:
        print(f"note: biased dynamics in {r['biased_runs']}", file=sys.stderr)
    txt = json.dumps(r, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
