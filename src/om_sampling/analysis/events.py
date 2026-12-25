"""Rare events in recorded readouts, offline (2026-12-22, plan 12-16 ticket T150; idea: docs/IDEAS_2026-12-12.md 1).

A readout vector that leaves the region a trajectory has covered so far gives an alarm; consecutive alarms are one event; an event
gives a direction (candidate for lowrank_opes subspace_W). No state labels are used for any of that. Labels, when there are any,
only score the result.

Per trajectory, with X (frames, readouts):
  reference   frames ref = (a, b): mean, sd, covariance C of the standardized readouts, H = (C + ridge I)^-1
  score       q_t = z^T H z of the mean z of the last `width` standardized frames (causal; the first width - 1 are nan)
  limit       factor x the largest score in the calibration frames cal = (b, c)
  events      frames >= c with q > limit; runs with at most `gap` quiet frames between them are one event (first, last, peak)
  direction   H (mean z of the event - mean z of the `background` frames before its first window) / sd: coefficients on the
              raw readouts, scaled to unit sd over the reference
Every trajectory has its own reference, so a new system or a new start needs no old data.

Against labels (one bool per frame; runs with at most `gap` frames between them are one visit), per trajectory:
  detected    visits with an event that overlaps them (or their first width - 1 frames after: the window still sees them), and
              the latency: first event frame - first visit frame (negative: the event began before the visit)
  missed      visits without one; visits that began before frame c are not counted at all
  false       events that touch no visit; "repeat" = further events in an already detected visit
Overlapping windows are not independent, hence events and visits are counted, never frames.

Rule (ridge, width, factor, gap) and test data are separate: choose_rule looks at development trajectories only (fewest missed +
false, then the smallest median latency, then the first in the grid), evaluate applies it to other trajectories. A trajectory
given on both sides is refused.

    PYTHONPATH=src python -m om_sampling.analysis.events --develop A/colvar.dat B/colvar.dat --evaluate C/colvar.dat ...
        --readouts d0,d1,... --reference 0,1000 --calibrate 2000 --label "phi=0.3,1.8" [--ridge 0.1] [--width 1,3,5]
        [--factor 1,1.5,2] [--gap 10] [--background 100] [--out events.json] [--cvs events.yaml]
--label may be left out when there is one rule: then nothing is scored, the events and directions are the result.
--cvs: the strongest event of each evaluated trajectory as a `combine` CV event0, event1, ... (0 at the reference mean, unit sd over the
reference): paste into the next config, for any bias or runner. lowrank_opes takes directions as subspace_W (analysis.subspace_export).
Without --develop the grid must be one rule. --label as opes_dg.parse_state boxes ("cv=lo,hi;cv2=lo,hi"). Frames, not ps, everywhere.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

RULE = {"ridge": 0.1, "width": 3, "factor": 1.0, "gap": 10}


def reference(X, ridge: float) -> dict:
    X = np.asarray(X, dtype=np.float64)
    mean, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-12 * np.maximum(1.0, np.abs(mean)), sd, np.inf)      # a constant readout carries nothing
    Z = (X - mean) / sd
    return {"mean": mean, "sd": sd, "H": np.linalg.inv(Z.T @ Z / len(Z) + ridge * np.eye(Z.shape[1]))}


def scores(X, ref: dict, width: int) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float64) - ref["mean"]) / ref["sd"]
    c = np.vstack([np.zeros(Z.shape[1]), np.cumsum(Z, axis=0)])
    Y = (c[width:] - c[:-width]) / width
    return np.r_[np.full(width - 1, np.nan), np.einsum("ni,ij,nj->n", Y, ref["H"], Y)]


def runs(on, gap: int) -> list:
    """[(first, last)] of the True frames, runs separated by <= gap False frames merged"""
    i = np.flatnonzero(on)
    if not len(i):
        return []
    cut = np.flatnonzero(np.diff(i) > gap + 1)
    return [(int(a), int(b)) for a, b in zip(np.r_[i[0], i[cut + 1]], np.r_[i[cut], i[-1]])]


def find(X, ref_frames, cal_end: int, ridge=0.1, width=3, factor=1.0, gap=10) -> dict:
    """{"events": [{"first", "last", "peak", "peak_frame"}], "limit", "q", "reference"}"""
    a, b = ref_frames
    if not (0 <= a < b and b + width <= cal_end < len(X)):
        raise ValueError(f"events: need 0 <= {a} < {b}, {b} + width <= calibration end {cal_end} < {len(X)} frames")
    ref = reference(X[a:b], ridge)
    q = scores(X, ref, width)
    limit = factor * float(q[b + width - 1:cal_end].max())
    on = q > limit
    on[:cal_end] = False
    ev = [{"first": s, "last": e, "peak": float(np.nanmax(q[s:e + 1])), "peak_frame": s + int(np.nanargmax(q[s:e + 1]))} for s, e in runs(on, gap)]
    return {"events": ev, "limit": limit, "q": q, "reference": ref}


def direction(X, ref: dict, first: int, last: int, width: int = 1, background: int = 100) -> np.ndarray:
    """coefficients w on the raw readouts; w . X has unit sd over the reference"""
    X = np.asarray(X, dtype=np.float64)
    end = first - width + 1                                     # the first window of the event starts here
    lo = max(0, end - background)
    if end <= lo:
        raise ValueError("events.direction: no frames before the event to compare with")
    d = (X[first:last + 1].mean(0) - X[lo:end].mean(0)) / ref["sd"]
    w = ref["H"] @ d
    C = np.linalg.inv(ref["H"])
    s = float(np.sqrt(max(w @ C @ w, 0.0)))                      # sd over the reference (with the ridge)
    if s == 0.0:
        raise ValueError("events.direction: the event does not differ from its background")
    return w / s / ref["sd"]


def match(events: list, label, cal_end: int, width: int, gap: int) -> dict:
    """events against the visits of the labelled state (module docstring)"""
    vis = [v for v in runs(label, gap)]
    use = [v for v in vis if v[0] >= cal_end]
    seen = [v for v in vis if v[0] < cal_end]
    det, used, repeat = [], set(), 0
    for a, b in use:
        hit = [k for k, e in enumerate(events) if e["first"] <= b + width - 1 and e["last"] >= a]
        if hit:
            det.append({"visit": [a, b], "event": hit[0], "latency": events[hit[0]]["first"] - a})
            repeat += len(set(hit[1:]) - used)
        used |= set(hit)
    old = {k for k, e in enumerate(events) for a, b in seen if e["first"] <= b + width - 1 and e["last"] >= a}
    return {"visits": len(use), "detected": det, "missed": len(use) - len(det), "false": len(events) - len(used | old),
            "repeat": repeat, "events": len(events), "visits_before_calibration_end": len(seen)}


def evaluate(trajs: list, rule: dict, ref_frames, cal_end: int) -> dict:
    """trajs: [(name, X, label)]; one row per trajectory and the totals"""
    rows = []
    for name, X, label in trajs:
        r = find(X, ref_frames, cal_end, **rule)
        rows.append(dict(match(r["events"], label, cal_end, rule["width"], rule["gap"]), trajectory=name, limit=r["limit"],
                         frames_searched=len(X) - cal_end))
    lat = [d["latency"] for r in rows for d in r["detected"]]
    return {"rule": rule, "trajectories": rows, "visits": sum(r["visits"] for r in rows), "detected": len(lat),
            "missed": sum(r["missed"] for r in rows), "false": sum(r["false"] for r in rows),
            "trajectories_with_false": sum(r["false"] > 0 for r in rows), "trajectories_without_visit": sum(r["visits"] == 0 for r in rows),
            "latency_median": float(np.median(lat)) if lat else None, "latency_max": max(lat) if lat else None}


def choose_rule(trajs: list, grid: dict, ref_frames, cal_end: int) -> tuple:
    """(rule, table): every combination of the grid on the development trajectories"""
    table = []
    for vals in itertools.product(*(grid[k] for k in RULE)):
        r = evaluate(trajs, dict(zip(RULE, vals)), ref_frames, cal_end)
        table.append({"rule": r["rule"], **{k: r[k] for k in ("visits", "detected", "missed", "false", "latency_median")}})
    best = min(range(len(table)), key=lambda i: (table[i]["missed"] + table[i]["false"],
                                                np.inf if table[i]["latency_median"] is None else table[i]["latency_median"], i))
    return table[best]["rule"], table


def main(argv=None) -> int:
    from .opes_dg import parse_state, read_colvar
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--develop", nargs="*", default=[])
    ap.add_argument("--evaluate", nargs="+", required=True)
    ap.add_argument("--readouts", required=True, help="column names, comma separated; a trailing * matches a prefix")
    ap.add_argument("--reference", required=True, metavar="A,B")
    ap.add_argument("--calibrate", type=int, required=True, metavar="C")
    ap.add_argument("--label", default=None)
    ap.add_argument("--cvs", default=None, metavar="YAML")
    for k, v in RULE.items():
        ap.add_argument(f"--{k}", default=str(v))
    ap.add_argument("--background", type=int, default=100)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    both = {os.path.realpath(p) for p in a.develop} & {os.path.realpath(p) for p in a.evaluate}
    if both:
        ap.error(f"in --develop and in --evaluate: {sorted(both)}")
    if a.develop and a.label is None:
        ap.error("--develop needs --label")
    box = [] if a.label is None else parse_state(a.label if ":" in a.label else "label:" + a.label)[1]
    columns = {}

    def load(p):
        fields, data = read_colvar(p)
        col = [i for r in a.readouts.split(",") for i, f in enumerate(fields) if f == r or (r.endswith("*") and f.startswith(r[:-1]))]
        if not col:
            ap.error(f"{p}: no column of {a.readouts}")
        columns[p] = [fields[i] for i in col]
        lab = np.all([(data[:, fields.index(cv)] >= lo) & (data[:, fields.index(cv)] <= hi) for cv, lo, hi in box], axis=0) if box \
            else np.zeros(len(data), dtype=bool)
        return p, data[:, col], lab
    grid = {k: [type(v)(x) for x in str(getattr(a, k)).split(",")] for k, v in RULE.items()}
    ref = tuple(int(x) for x in a.reference.split(","))
    if a.develop:
        rule, table = choose_rule([load(p) for p in a.develop], grid, ref, a.calibrate)
    else:
        if any(len(v) > 1 for v in grid.values()):
            ap.error("several rules but no --develop trajectories to choose on")
        rule, table = {k: v[0] for k, v in grid.items()}, None
    trajs = [load(p) for p in a.evaluate]
    out = {"reference": ref, "calibrate": a.calibrate, "develop": a.develop, "development_table": table,
           "evaluation": evaluate(trajs, rule, ref, a.calibrate) if box else {"rule": rule}, "events": {}}
    cvs = []
    for p, X, _ in trajs:
        r = find(X, ref, a.calibrate, **rule)
        out["events"][p] = [dict(e, direction=direction(X, r["reference"], e["first"], e["last"], rule["width"], a.background).tolist())
                            for e in r["events"]]
        if r["events"]:
            w = max(out["events"][p], key=lambda e: e["peak"])["direction"]
            cvs.append({"name": f"event{len(cvs)}", "kind": "combine", "args": columns[p], "coefficients": w, "offsets": r["reference"]["mean"].tolist()})
    if a.cvs:
        import yaml
        with open(a.cvs, "w") as fh:
            yaml.safe_dump({"cvs": cvs}, fh, default_flow_style=None, sort_keys=False)
    txt = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
        print(json.dumps({k: v for k, v in out["evaluation"].items() if k != "trajectories"}))
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
