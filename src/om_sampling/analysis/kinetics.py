"""State kinetics from colvar files (2026-12-16, TODOLIST 1215 H10; no OpenMM, no torch).

    PYTHONPATH=src python -m om_sampling.analysis.kinetics RUN_DIR [RUN_DIR ...] --state "A:x=-2,-0.3" \
        --state "B:x=0.3,2" [--state ...] [--discard 0] [--out kin.json]

States are boxes in colvar columns (opes_dg.parse_state syntax; two or more, must not overlap). Core-to-core
assignment: a frame inside a box is in that state; a frame in no box keeps the last state visited (transition-based
assignment, so recrossings of the barrier region are not counted); frames before the first visit are unassigned.
Per run: the state sequence's transitions (i -> j counts), round trips (A -> ... -> B -> ... -> A for the first two
states), dwell times per state (time from entering a state until entering another one; the last, unfinished dwell
excluded), first-passage times i -> j (from entering i to first entering j, j != i), and the fraction of time per state.
Several runs: counts summed, times pooled; MFPT = mean of the pooled first-passage times with its standard error.
Times in ps from the colvar time_ps column. These are times of the simulated (possibly biased) dynamics: for a biased
run they are not physical rates (see analysis.imetad for infrequent MetaD). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .opes_dg import in_state, parse_state, read_colvar


def assign(names, data, states) -> np.ndarray:
    """core-to-core state index per frame (-1 before the first visit)."""
    masks = [in_state(names, data, box) for _, box in states]
    over = np.sum(masks, axis=0) > 1
    if over.any():
        raise ValueError(f"states overlap on {int(over.sum())} frames")
    s = np.full(len(data), -1, dtype=int)
    cur = -1
    for t in range(len(data)):
        for k, m in enumerate(masks):
            if m[t]:
                cur = k
                break
        s[t] = cur
    return s


def analyse_run(s: np.ndarray, t: np.ndarray, n: int) -> dict:
    trans = np.zeros((n, n), dtype=int)
    entries = []                                  # (state, time of entry)
    for i in range(len(s)):
        if s[i] < 0:
            continue
        if not entries or entries[-1][0] != s[i]:
            if entries:
                trans[entries[-1][0], s[i]] += 1
            entries.append((int(s[i]), float(t[i])))
    dwell = {k: [] for k in range(n)}
    for (a, ta), (_, tb) in zip(entries[:-1], entries[1:]):
        dwell[a].append(tb - ta)
    fpt = {f"{i}->{j}": [] for i in range(n) for j in range(n) if i != j}
    for e, (a, ta) in enumerate(entries):         # first passage from each entry into a to the first later entry of j
        seen = set()
        for b, tb in entries[e + 1:]:
            if b != a and b not in seen:
                fpt[f"{a}->{b}"].append(tb - ta)
                seen.add(b)
    rt, phase = 0, None                           # round trips between states 0 and 1
    for a, _ in entries:
        if a == 0 and phase == "back":
            rt += 1
            phase = None
        if a == 0 and phase is None:
            phase = "out"
        elif a == 1 and phase == "out":
            phase = "back"
    dt = np.diff(t, append=t[-1])
    frac = [float(dt[s == k].sum() / max(dt[s >= 0].sum(), 1e-300)) for k in range(n)]
    return {"transitions": trans.tolist(), "round_trips_01": rt, "dwell_ps": dwell, "fpt_ps": fpt,
            "time_fraction": frac, "assigned_frames": int((s >= 0).sum()), "frames": int(len(s))}


def _mean_se(v):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return None, None
    return float(v.mean()), (float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None)


def run(run_dirs, states, discard: float = 0.0) -> dict:
    if len(states) < 2:
        raise ValueError("give at least two --state boxes")
    n = len(states)
    per = []
    for d in run_dirs:
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        k0 = int(math.floor(discard * len(data)))
        data = data[k0:]
        s = assign(names, data, states)
        r = analyse_run(s, data[:, names.index("time_ps")], n)
        r["run_dir"] = d
        per.append(r)
    trans = np.sum([r["transitions"] for r in per], axis=0)
    dwell = {states[k][0]: _mean_se([x for r in per for x in r["dwell_ps"][k]]) for k in range(n)}
    mfpt = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                v = [x for r in per for x in r["fpt_ps"][f"{i}->{j}"]]
                m, se = _mean_se(v)
                mfpt[f"{states[i][0]}->{states[j][0]}"] = {"mean_ps": m, "se_ps": se, "n": len(v)}
    return {"states": [s[0] for s in states], "transitions": trans.tolist(),
            "round_trips_01": int(sum(r["round_trips_01"] for r in per)),
            "dwell_ps_mean_se": dwell, "mfpt": mfpt, "runs": per}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--state", action="append", required=True)
    ap.add_argument("--discard", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.run_dirs, [parse_state(s) for s in a.state], a.discard)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
