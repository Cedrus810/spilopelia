"""Replica-exchange mixing diagnostics (2026-12-16, TODOLIST 1215 H93). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.rex_mixing OUTDIR [--out mixing.json]

OUTDIR: a runtime.reus / remd / rest2 / hrex / alchemy output directory (replica_windows.dat or replica_temps.dat:
`step w_0 w_1 ... w_{K-1}` = the window / slot of every replica after each exchange round). Per replica: the number of
round trips (visits to window 0, then K-1, then 0 again count one; a "trip" = one end-to-end passage, so a round trip
is two), the fraction of rounds spent in each window; overall: the mean round-trip time in steps (total steps x
replicas / round trips, inf if none), the per-pair swap counts between neighbouring windows w <-> w+1 (from the changes
between consecutive rounds), and the window-occupancy flatness (min / max of the visit counts per window, 1 = flat).
A runtime.st directory (no replica file; colvar.dat with a `slot` column) is read as one replica walking the
temperature slots (2026-12-16, TODOLIST 1215 H94). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def mixing(steps, W) -> dict:
    """steps (rounds,), W (rounds, replicas) window index per replica."""
    W = np.asarray(W, dtype=int)
    R, K = W.shape[1], int(W.max()) + 1
    trips, last_end = np.zeros(R, dtype=int), np.full(R, -1)
    for t in range(W.shape[0]):
        for r in range(R):
            w = W[t, r]
            end = 0 if w == 0 else (1 if w == K - 1 else -1)
            if end >= 0 and end != last_end[r]:
                if last_end[r] >= 0:
                    trips[r] += 1
                last_end[r] = end
    occ = np.array([[np.mean(W[:, r] == k) for k in range(K)] for r in range(R)])
    visits = np.array([(W == k).sum() for k in range(K)])
    swaps = np.zeros(K - 1, dtype=int)
    for t in range(1, W.shape[0]):
        for r in range(R):
            a, b = W[t - 1, r], W[t, r]
            if abs(a - b) == 1:
                swaps[min(a, b)] += 1
    swaps //= 2                                          # each swap moves two replicas
    total = float(steps[-1] - steps[0]) if len(steps) > 1 else 0.0
    rt = trips.sum() / 2.0
    return {"replicas": R, "windows": K, "rounds": int(W.shape[0]), "end_to_end_trips": trips.tolist(),
            "round_trips_total": rt, "mean_round_trip_steps": (total * R / rt) if rt > 0 else None,
            "occupancy": occ.tolist(), "swaps_per_pair": swaps.tolist(),
            "flatness": float(visits.min() / visits.max()) if visits.max() > 0 else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    for name in ("replica_windows.dat", "replica_temps.dat"):
        p = os.path.join(a.outdir, name)
        if os.path.exists(p):
            break
    else:
        p = os.path.join(a.outdir, "colvar.dat")
        if not os.path.exists(p):
            raise SystemExit(f"{a.outdir}: no replica_windows.dat / replica_temps.dat / colvar.dat")
    if p.endswith("colvar.dat"):                         # runtime.st: one replica, its slot per row
        from .opes_dg import read_colvar
        names, data = read_colvar(p)
        if "slot" not in names:
            raise SystemExit(f"{p}: no slot column (not a runtime.st run)")
        res = mixing(data[:, names.index("step")], data[:, [names.index("slot")]])
    else:
        d = np.loadtxt(p, ndmin=2)
        res = mixing(d[:, 0], d[:, 1:])
    res["file"] = p
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
