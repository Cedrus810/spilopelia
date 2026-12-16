"""Transitions between two states in unbiased trajectories: counts, dwell times, rates (2026-12-16, TODOLIST 1215
H74). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.transitions RUN_DIR [RUN_DIR ...] --A "A:x=-2,-0.3" \
        --B "B:x=0.3,2" [--out transitions.json]

Per run (colvar.dat rows, time_ps column): every row is assigned to A, B or neither (opes_dg.parse_state boxes);
the trajectory's state is the last state visited (core-set / milestoning convention: crossing the gap without reaching
the other core is not a transition). A transition A -> B is counted when the last-visited state changes from A to B;
dwell times are the times between consecutive transitions (the first and last, censored, segments are dropped).
Rates k_AB = n_AB / (total time with last-visited state A), k_BA likewise (maximum likelihood for a two-state Markov
jump process), with Poisson standard errors k / sqrt(n); mean dwell times and their standard errors. Pooled over runs.
Unbiased dynamics only. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .opes_dg import parse_state, read_colvar


def last_visited(names, data, a_box, b_box) -> np.ndarray:
    """0 = A, 1 = B, -1 = before the first visit of either."""
    def inside(box):
        m = np.ones(len(data), dtype=bool)
        for cv, lo, hi in box:
            if cv not in names:
                raise ValueError(f"state CV {cv!r} not in colvar columns {names}")
            v = data[:, names.index(cv)]
            m &= (v >= lo) & (v <= hi)
        return m
    ia, ib = inside(a_box), inside(b_box)
    if (ia & ib).any():
        raise ValueError("the A and B boxes overlap")
    lab = np.full(len(data), -1)
    cur = -1
    for i in range(len(data)):
        if ia[i]:
            cur = 0
        elif ib[i]:
            cur = 1
        lab[i] = cur
    return lab


def analyse(series, a_box, b_box) -> dict:
    """series: list of (names, data) with a time_ps column."""
    n = {0: 0, 1: 0}
    tin = {0: 0.0, 1: 0.0}
    dwell = {0: [], 1: []}
    for names, data in series:
        t = data[:, names.index("time_ps")]
        lab = last_visited(names, data, a_box, b_box)
        dt = np.diff(t)
        for i in range(len(dt)):
            if lab[i] >= 0:
                tin[int(lab[i])] += float(dt[i])
        changes = [i for i in range(1, len(lab)) if lab[i] >= 0 and lab[i - 1] >= 0 and lab[i] != lab[i - 1]]
        for i in changes:
            n[int(lab[i - 1])] += 1
        for c0, c1 in zip(changes, changes[1:]):
            dwell[int(lab[c0])].append(float(t[c1] - t[c0]))
    out = {"n_AB": n[0], "n_BA": n[1], "time_A_ps": tin[0], "time_B_ps": tin[1]}
    for s, key in ((0, "AB"), (1, "BA")):
        k = n[s] / tin[s] if tin[s] > 0 else None
        out[f"k_{key}_per_ps"] = k
        out[f"k_{key}_se"] = None if not n[s] else k / math.sqrt(n[s])
        d = dwell[s]
        nm = "A" if s == 0 else "B"
        out[f"dwell_{nm}_mean_ps"] = float(np.mean(d)) if d else None
        out[f"dwell_{nm}_se_ps"] = float(np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None
        out[f"dwell_{nm}_count"] = len(d)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--A", dest="a", required=True)
    ap.add_argument("--B", dest="b", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    series = [read_colvar(os.path.join(d, "colvar.dat")) for d in a.run_dirs]
    res = analyse(series, parse_state(a.a)[1], parse_state(a.b)[1])
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
