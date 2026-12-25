"""Milestoning: short unbiased runs from each milestone to the next, for mean first passage times (2026-12-23, TODOLIST 23).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.milestoning CONFIG OUTDIR --cv s --milestones a,b,c,... --shots 100 --kappa K
        --every 500 --check 10 [--equil 5000] [--max-steps 100000]
    PYTHONPATH=src python -m om_sampling.analysis.milestoning --shots OUTDIR

CONFIG: an api config; its biases are ignored. Milestone by milestone, in the order given, one trajectory is held at M_i by a harmonic restraint on the CV
(--kappa, kJ/mol/unit^2; moved there from the previous milestone in --equil steps, then --equil steps at rest) and gives a phase-space point every
--every steps. What counts are arrivals at M_i from another milestone, so each point (x, v) is tested without the restraint: from (x, -v), i.e. backwards in
time, the run must reach a neighbouring milestone before it comes back to the CV value it started from. If it comes back first the point is no arrival ("returned"). An accepted
point runs on from (x, v) until it reaches a neighbour: that is the passage, its end j and duration t (crossing times interpolated). Points on a surface are met
with a rate proportional to the speed across it, so each passage carries the weight |ds/dt| (from the first backward step).

The CV is read after the first step and then every --check steps: a return between two reads is not seen, so --check must be short compared with the time the CV
keeps its direction. The surface of a point is its own CV value, not exactly M_i: --kappa must keep that spread, sqrt(kT / kappa), small against the
distance of the milestones ("spread" in the output). "missed": runs that reached nothing within --max-steps, forward or backward; they are left out, which shortens the times if
there are many. Most points are
no arrivals: the share accepted is about the distance the CV moves before friction turns it, over the distance of the milestones.

OUTDIR/m<i>.json per finished milestone (a rerun goes on after them; the last held structure is in m<i>.npz), OUTDIR/passages.json for analysis.milestoning.
No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SLIDES = 50            # restraint moves on the way to the next milestone


def fly(s, k, lower, upper, own, check, max_steps, first=1):
    """run until the CV passes `lower` or `upper` (None: no such milestone); own = value whose crossing ends the run too (None: ignored).
    Returns ("lower" | "upper" | "own" | None, time in ps, CV after the first read)"""
    t0 = s0 = None
    t, n, val, one, side = 0.0, 0, float(s.cvs()[k]), None, 0
    while n < max_steps:
        m = first if n == 0 else check
        t0, s0 = t, val
        s.step(m)
        n += m
        t, val = n * s.dt, float(s.cvs()[k])
        one = val if one is None else one
        if own is not None:
            if side == 0:
                side = int(np.sign(val - own))
            elif (val - own) * side <= 0:
                return "own", t, one
        for name, z, sign in (("lower", lower, -1), ("upper", upper, 1)):
            if z is not None and (val - z) * sign >= 0:
                return name, t if val == s0 else t0 + (t - t0) * min(max((z - s0) / (val - s0), 0.0), 1.0), one
    return None, t, one


def run(config_path, outdir, cv, milestones, shots, kappa, every, check=10, equil=5000, max_steps=100000) -> dict:
    from ..spec.config import bias_from_dict, load_config
    from .shots import Shots
    M = [float(v) for v in milestones]
    if len(M) < 2 or any(b <= a for a, b in zip(M, M[1:])):
        raise ValueError("milestones: at least two values, rising")
    cfg = load_config(config_path)
    c = next((c for c in cfg.cvs if c.name == cv), None)
    if c is None or c.period > 0:
        raise ValueError(f"CV {cv!r} must be a non-periodic CV of the config")
    b = bias_from_dict({"name": "hold", "kind": "harmonic", "cvs": [cv], "kappa": [float(kappa)], "at": [M[0]]})
    os.makedirs(outdir, exist_ok=True)
    s = Shots(cfg, outdir, bias=b)
    k = s.names.index(cv)
    p_at = b.global_name("at", cv)
    x, box = s.initial()
    here, out, ev, w = None, [], [], []
    for i, z in enumerate(M):
        f, h = os.path.join(outdir, f"m{i}.json"), os.path.join(outdir, f"m{i}.npz")
        if not os.path.exists(f):
            s.new(s.seed + i)
            s.set(x, box, velocity_seed=s.seed + 1000000 + i)
            here = float(s.cvs()[k]) if here is None else here
            for q in range(1, SLIDES + 1):
                s.pa.set_parameters(s.context, {p_at: here + (z - here) * q / SLIDES})
                s.step(max(1, equil // SLIDES))
            s.step(equil)
            r = {"milestone": i, "at": z, "returned": 0, "missed_back": 0, "missed": 0, "passages": [], "weights": [], "start": []}
            lo, hi = M[i - 1] if i else None, M[i + 1] if i + 1 < len(M) else None
            for _ in range(shots):
                s.step(every)
                x, v, bx = s.get()
                s0 = float(s.cvs()[k])
                r["start"].append(s0)
                s.bias(False)
                s.set(x, bx, v=-v)
                end, _, one = fly(s, k, lo, hi, s0, check, max_steps)
                speed = abs(one - s0) / s.dt
                if end in ("lower", "upper"):
                    s.set(x, bx, v=v)
                    to, t, _ = fly(s, k, lo, hi, None, check, max_steps)
                    if to is None:
                        r["missed"] += 1
                    else:
                        r["passages"].append([i, i + (1 if to == "upper" else -1), t, i + (1 if end == "upper" else -1)])
                        r["weights"].append(speed)
                else:
                    r["returned" if end == "own" else "missed_back"] += 1
                s.set(x, bx, v=v)
                s.bias(True)
            r["spread"], r["offset"] = float(np.std(r["start"])), float(np.mean(r["start"]) - z)
            del r["start"]
            np.savez(h, x=x, **({} if bx is None else {"box": bx}))
            with open(f, "w") as fh:
                json.dump(r, fh)
        r, last = json.load(open(f)), np.load(h)
        x, box, here = last["x"], last["box"] if "box" in last else None, z
        out.append({q: r[q] for q in ("milestone", "at", "returned", "missed_back", "missed", "spread", "offset")} | {"passages": len(r["passages"])})
        ev += r["passages"]
        w += r["weights"]
    d = {"cv": cv, "milestones": M, "shots": out, "passages": ev, "weights": w, "time_unit": "ps"}
    with open(os.path.join(outdir, "passages.json"), "w") as fh:
        json.dump(d, fh)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--cv", required=True)
    ap.add_argument("--milestones", required=True, help="a,b,... (use --milestones=-1,0,1)")
    ap.add_argument("--shots", type=int, required=True, help="points tested per milestone")
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--check", type=int, required=True)
    ap.add_argument("--equil", type=int, default=5000)
    ap.add_argument("--max-steps", type=int, default=100000)
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir, a.cv, [float(v) for v in a.milestones.split(",")], a.shots, a.kappa, a.every, a.check, a.equil, a.max_steps)
    print(json.dumps(r["shots"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
