"""Unbiased search for a rare event, a bias along its direction, a test on new trajectories: one command (2026-12-24, TODOLIST A).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.event_driven CONFIG OUTDIR

CONFIG is an api config with one lowrank_opes bias in subspace mode (`subspace: d`, without subspace_W / subspace_estimator / subspace_events; its cvs are
the readouts) and
    event_driven:
      trajectories: 4            # unbiased trajectories at most, one after the other (seed run.seed + i)
      steps: 5000000             # each at most
      events: {reference: [0, 1000], calibrate: 2000, ridge: 0.1, width: 5, factor: 2.0, gap: 20, background: 100}
                                 # as lowrank_opes subspace_events (sidecar.event_direction; analysis.events); in frames, see sample_every
      sample_every: 500          # steps per frame (default run.segment_steps; a multiple of it)
      hold: 100                  # an event that does not end is taken after this many frames (default: background)
      look_back: true            # a second reference one calibration later (default)
      chunk_steps: 50000         # MD between two looks at the rows (default)
      verify: {runs: 4, steps: 1000000, control: true}      # biased runs per arm; seeds run.seed + 500000 + j, the same in both arms
      states: {A: "phi=-3.1,-0.3", B: "phi=0.3,1.8"}        # optional: only scores the result, never used to find anything

Or, for a grid-free OPES whose projection, dimensions and kernel widths are chosen from the search (analysis.auto_projection), no bias in CONFIG, sidecar method
opes_kernels, and two more keys in the block:
      readouts: [r1, r2, ...]
      kernels: {barrier: 30, temperature: 300, pace: 500, capacity: 4096, lag: 20, sigma: 1.0, independent: 100, max_dims: 4, ridge: 0.1}
                                 # the first four (and other opes_kernels options) go to the bias, the rest to auto_projection; lag in frames

1. explore   the config without its bias. Every frame of the readouts goes through EventDirection; the search ends at the first event that is over (`gap`
             quiet frames) or `hold` frames old. A trajectory that ends without one is kept and counted, the next one starts. No event at all: the
             result says so and nothing is biased (a direction from a false alarm is worth no more than one from a random segment,
             experiments/2026-12-24_event_holdout).
             look_back: a visit inside the reference or calibration frames is never tested by the first pass, and it hides later ones, because its direction counts as
             ordinary motion. So a second detector starts at frame `calibrate` with the same rule; when its own calibration ends (frame 2 x calibrate) it also scores the frames
             before it. Whichever of the two sees an event first ends the search (36 ala2 runs: experiments/2026-12-24_event_driven/detector).
2. bias      subspace_W = the first d - 1 rows of the bus estimator (slow_subspace cdiff) on that trajectory's frames so far + the event's direction, scaled so
             that the event lies EVENT_AT = 2 units from the frames before it (the density basis reaches +-2.5). Written to OUTDIR/biased.yaml, a normal config.
             With `kernels`: rows = the event + the slow modes of all search trajectories.
3. verify    new runs from the config's own start with that fixed W. Control: the same with all d rows from cdiff
             (`kernels`: the slow modes alone; none without a slow mode). Counts are split at freeze_after (`kernels` never freezes: at half the run).
   passages  along the event's direction p, changes between p <= its reference mean and p >= the event's mean, counted before and after freeze_after. The bias
             acts on p, so passages alone do not show that the event's state was reached again: that needs `states` (transitions A <-> B).

OUTDIR: explore<i>/ (run directories), event.json, biased.yaml, control.yaml, verify/event<j>/, verify/control<j>/, event_driven.json (the event, scores and the cost: MD
steps and wall seconds of every stage, trajectories without an event included). The same command goes on where it stopped. A biased run that dies (NaN) stays in the
list with "error" and the others go on; the same command takes it up again from its last checkpoint. `row_norm` (coefficients of the event row per unit of the
readouts, and of the control's last row): a direction from too few frames, or from a false alarm, can have much larger coefficients than a real one, and the same bias is
then that much steeper in the readouts. No conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

EVENT_AT = 2.0
KEYS = {"trajectories", "steps", "events", "sample_every", "hold", "chunk_steps", "verify", "states", "readouts", "kernels", "look_back"}
PROJECTION = {"lag", "sigma", "independent", "max_dims", "ridge"}          # of `kernels`: analysis.auto_projection.build's; the rest is the bias's


def options(cfg) -> dict:
    from ..analysis.opes_dg import parse_state
    from ..sidecar.event_direction import check_parameters
    a = dict(cfg.extra.get("event_driven") or {})
    if set(a) - KEYS or {"trajectories", "steps", "events", "verify"} - set(a):
        raise ValueError(f"event_driven: needs trajectories, steps, events, verify; known keys {sorted(KEYS)}, got {sorted(a)}")
    kern = a.get("kernels")
    if (kern is None) != (a.get("readouts") is None):
        raise ValueError("event_driven: kernels and readouts go together")
    if kern is not None:
        if cfg.biases:
            raise ValueError("event_driven: with kernels the config has no bias of its own (its projection comes from the search)")
        if "lag" not in kern or "pace" not in kern:
            raise ValueError("event_driven.kernels needs lag, and the opes_kernels parameters barrier, temperature, pace, capacity")
        names = {c.name: c for c in cfg.cvs}
        bad = [r for r in a["readouts"] if r not in names or names[r].period > 0]
        if bad:
            raise ValueError(f"event_driven.readouts: {bad} are not CVs of the config, or periodic (use trig cos / sin CVs)")
        _kernel_bias(a["readouts"], kern, np.eye(1, len(a["readouts"])), [0.0], [1.0])           # wrong parameters fail here, not after the search
    elif len(cfg.biases) != 1 or cfg.biases[0].kind != "lowrank_opes" or not cfg.biases[0].parameters.get("subspace"):
        raise ValueError("event_driven: the config needs exactly one bias, lowrank_opes with subspace (or `kernels` and no bias)")
    else:
        given = [k for k in ("subspace_W", "subspace_estimator", "subspace_events") if cfg.biases[0].parameters.get(k) is not None]
        if given:
            raise ValueError(f"event_driven sets the subspace itself; remove {given} from the bias")
    run = cfg.extra.get("run") or {}
    if "seed" not in run or "segment_steps" not in run:
        raise ValueError("event_driven: the config needs run.seed and run.segment_steps")
    seg = int(run["segment_steps"])
    stride, pace = int((cfg.extra.get("sidecar") or {}).get("update_stride") or 1), int(kern["pace"] if kern else cfg.biases[0].parameters["pace"])
    if pace != seg * stride:                                  # the runner's rule, here before the search instead of after it
        raise ValueError(f"event_driven: the bias's pace {pace} must be run.segment_steps {seg} * sidecar.update_stride {stride}")
    v = {"runs": 1, "control": True, **a["verify"]}
    if set(v) != {"runs", "steps", "control"}:
        raise ValueError(f"event_driven.verify: needs steps, may have runs and control, got {sorted(a['verify'])}")
    ev = check_parameters(a["events"])
    ev["reference"] = list(ev["reference"])                   # as it reads back from the result file
    out = {"trajectories": int(a["trajectories"]), "steps": int(a["steps"]), "events": ev, "sample_every": int(a.get("sample_every", seg)), "hold": int(a.get("hold", ev["background"])),
           "look_back": bool(a.get("look_back", True)),
           "chunk_steps": int(a.get("chunk_steps", 50000)), "verify": {"runs": int(v["runs"]), "steps": int(v["steps"]), "control": bool(v["control"])},
           "states": {k: str(s) for k, s in (a.get("states") or {}).items()}, **({} if kern is None else {"readouts": list(a["readouts"]), "kernels": dict(kern)})}
    if min(out["trajectories"], out["steps"], out["hold"], out["chunk_steps"], out["verify"]["steps"]) < 1 or out["verify"]["runs"] < 0:
        raise ValueError("event_driven: numbers must be >= 1 (verify.runs >= 0)")
    if out["sample_every"] < 1 or out["sample_every"] % seg:
        raise ValueError(f"event_driven.sample_every {out['sample_every']} must be a multiple of run.segment_steps {seg}")
    if out["steps"] // out["sample_every"] < ev["calibrate"]:
        raise ValueError(f"event_driven.steps gives {out['steps'] // out['sample_every']} frames, fewer than events.calibrate {ev['calibrate']}")
    if out["states"]:
        if set(out["states"]) != {"A", "B"}:
            raise ValueError("event_driven.states: exactly A and B")
        names = [c.name for c in cfg.cvs]
        bad = [cv for k, s in out["states"].items() for cv, _, _ in parse_state(f"{k}:{s}")[1] if cv not in names]
        if bad:
            raise ValueError(f"event_driven.states: {bad} are not CVs of the config {names}")
    return out


def _kernel_bias(readouts, kern, rows, offset, sigma):
    from ..spec.bias import BiasSpec
    p = {k: v for k, v in kern.items() if k not in PROJECTION}
    return BiasSpec("auto", "opes_kernels", tuple(readouts), dict(p, projection=np.asarray(rows).tolist(), projection_offset=list(offset), sigma=list(sigma)))


def _write(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)


def _read(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _done(outdir) -> int:
    return int((_read(os.path.join(outdir, "state.json")) or {}).get("step", 0))


def _advance(cfg, outdir, target) -> None:
    """MD up to step `target` (resumes); wall seconds add up in OUTDIR/seconds.json"""
    from .api import Job
    if _done(outdir) >= target:
        return
    t = time.time()
    try:
        rc = Job.from_config(cfg, outdir=outdir).run(target)
    finally:                                                  # the time of a run that dies counts too
        p = os.path.join(outdir, "seconds.json")
        os.makedirs(outdir, exist_ok=True)
        _write(p, (_read(p) or 0.0) + time.time() - t)
    if rc not in (0, None) or _done(outdir) < target:
        raise RuntimeError(f"event_driven: {outdir} stopped at step {_done(outdir)} of {target} (rc {rc})")


def _colvar(outdir):
    from ..analysis.opes_dg import read_colvar
    return read_colvar(os.path.join(outdir, "colvar.dat"))


def _earlier(X, p, limit):
    """the strongest event in the first `calibrate` frames of X, judged with the reference of the second detector, or None"""
    from ..analysis import events as E
    c, (a, b), w = p["calibrate"], p["reference"], p["width"]
    ref = E.reference(X[c + a:c + b], p["ridge"])
    q = E.scores(X[:c], ref, w)
    best = None
    for first, last in E.runs(np.nan_to_num(q) > limit, p["gap"]):
        lo = first - w + 1
        if lo < 1:                                            # nothing before it to compare with
            continue
        peak = float(q[first:last + 1].max())
        if best is None or peak > best["peak"]:
            d = E.direction(X[:c], ref, first, last, w, p["background"])
            before = X[max(0, lo - p["background"]):lo].mean(0)
            best = {"first": first, "last": last, "peak": peak, "direction": d, "shift": float((X[first:last + 1].mean(0) - before) @ d)}
    return best


def search(outdir_cfg, outdir, readouts, a) -> dict:
    """one unbiased trajectory up to its first event: {"steps", "frames" (rows used), "event" or None, "limit", "ended", "reference" (frames), "found_by"}"""
    from ..sidecar.event_direction import EventDirection
    p, nmax = a["events"], a["steps"] // a["sample_every"] + 1
    c, seen = p["calibrate"], 0
    passes = [("first reference", 0, EventDirection(len(readouts), p))] + ([("second reference", c, EventDirection(len(readouts), p))] if a["look_back"] else [])

    def result(done, event, limit, ended, by, off):
        if event is not None and off:
            event = dict(event, first=event["first"] + off, last=event["last"] + off)
        return {"steps": done, "frames": seen, "event": event, "limit": limit, "ended": ended, "reference": [q + (c if by != "first reference" else 0) for q in p["reference"]], "found_by": by}
    while True:
        done = _done(outdir)
        if done:
            names, data = _colvar(outdir)
            step = data[:, names.index("step")].astype(int)
            X = data[step % a["sample_every"] == 0][:nmax, [names.index(q) for q in readouts]]
            while seen < len(X):
                for _, off, ed in passes:
                    if seen >= off:
                        ed.add(X[seen])
                seen += 1
                for by, off, ed in passes:
                    e = ed.cur
                    if ed.top is not None or (e is not None and e["last"] - e["first"] + 1 >= a["hold"]):
                        return result(done, ed.best(), ed.limit, ed.top is not None, by, off)
                if a["look_back"] and seen == 2 * c:
                    e = _earlier(X, p, passes[1][2].limit)
                    if e is not None:
                        return result(done, e, passes[1][2].limit, True, "second reference, looking back", 0)
        if done >= a["steps"]:                                # an event still open at the end is one too
            for by, off, ed in passes:
                if ed.best() is not None:
                    return result(done, ed.best(), ed.limit, False, by, off)
            return result(done, None, passes[0][2].limit, False, "first reference", 0)
        _advance(outdir_cfg, outdir, min(done + a["chunk_steps"], a["steps"]))


def subspaces(X, event, scale, d) -> dict:
    """X: the readouts of the frames up to the event's end; rows act on readouts / scale, as lowrank_opes takes subspace_W"""
    from ..sidecar.slow_subspace import slow_subspace
    U = X / scale
    W = slow_subspace(U, np.ones(len(U)), d, np.random.default_rng(1))
    w = np.asarray(event["direction"]) * scale * EVENT_AT / event["shift"]
    return {"event": np.vstack([W[:d - 1], w]), "control": W}


def passages(p, lo, hi) -> int:
    """changes between p <= lo and p >= hi (what lies between belongs to neither)"""
    s = np.where(p >= hi, 1, np.where(p <= lo, -1, 0))
    s = s[s != 0]
    return int((np.diff(s) != 0).sum())


def score(outdir, readouts, direction, lo, hi, freeze_step, states, parts=("before_freeze", "frozen")) -> dict:
    from ..analysis.opes_dg import parse_state
    names, data = _colvar(outdir)
    step = data[:, names.index("step")]
    p = data[:, [names.index(c) for c in readouts]] @ direction
    parts = {parts[0]: step < freeze_step, parts[1]: step >= freeze_step}
    out = {"passages": {k: passages(p[m], lo, hi) for k, m in parts.items()}}
    if states:
        ins = {}
        for k, s in states.items():
            ins[k] = np.ones(len(data), dtype=bool)
            for cv, a, b in parse_state(f"{k}:{s}")[1]:
                v = data[:, names.index(cv)]
                ins[k] &= (v >= a) & (v <= b)
        q = np.where(ins["B"], 1.0, np.where(ins["A"], -1.0, 0.0))
        out["transitions"] = {k: passages(q[m], -1.0, 1.0) for k, m in parts.items()}
        out["fraction_B"] = {k: float(ins["B"][m].mean()) if m.any() else None for k, m in parts.items()}
        first = np.flatnonzero(ins["B"])
        out["first_B_step"] = int(step[first[0]]) if len(first) else None
    return out


def _with(cfg, biases, seed, sidecar=True):
    extra = {k: v for k, v in cfg.extra.items() if k != "event_driven" and (sidecar or k != "sidecar")}
    extra["run"] = dict(extra["run"], seed=seed)
    return dataclasses.replace(cfg, biases=tuple(biases), extra=extra)


def run(config_path, outdir) -> dict:
    import openmm as mm

    from ..spec.config import dump_config, load_config
    cfg = load_config(config_path)
    a = options(cfg)
    kern = a.get("kernels")
    bias = None if kern else cfg.biases[0]
    readouts, seed = list(a["readouts"] if kern else bias.cvs), int(cfg.extra["run"]["seed"])
    os.makedirs(outdir, exist_ok=True)
    out = {"options": a, "readouts": readouts, "explore": [], "event": None, "verify": []}

    def save():
        ex, ve = out["explore"], out["verify"]
        out["cost"] = {"explore_steps": sum(r["steps"] for r in ex), "explore_seconds": sum(r["seconds"] for r in ex),
                       "without_event": sum(r["event"] is None for r in ex), **{f"{arm}_{k}": sum(r[k] for r in ve if r["arm"] == arm) for arm in ("event", "control") for k in ("steps", "seconds")}}
        _write(os.path.join(outdir, "event_driven.json"), out)

    for i in range(a["trajectories"]):
        od = os.path.join(outdir, f"explore{i}")
        r = search(_with(cfg, (), seed + i, sidecar=False), od, readouts, a)
        e = r["event"]
        out["explore"].append({"trajectory": i, "seed": seed + i, **{k: v for k, v in r.items() if k not in ("event", "reference")}, "seconds": _read(os.path.join(od, "seconds.json")) or 0.0,
                               "event": None if e is None else {k: e[k] for k in ("first", "last", "peak", "shift")}})
        save()
        if e is not None:
            break
    if e is None:
        return out
    names, data = _colvar(od)
    X = data[data[:, names.index("step")].astype(int) % a["sample_every"] == 0][:r["frames"], [names.index(c) for c in readouts]]
    if kern:
        from ..analysis.auto_projection import build
        series = []
        for q in out["explore"]:                              # every trajectory of the search, without its first tenth of the reference
            nm, dat = _colvar(os.path.join(outdir, f"explore{q['trajectory']}"))
            series.append(dat[dat[:, nm.index("step")].astype(int) % a["sample_every"] == 0][a["events"]["reference"][1] // 10:q["frames"], [nm.index(c) for c in readouts]])
        ps = float(cfg.extra["run"]["timestep_ps"])
        kw = {k: kern[k] for k in PROJECTION & set(kern)}
        made = {arm: build(series, a["sample_every"] * ps, plan_ps=a["verify"]["steps"] * ps, event=e["direction"] if arm == "event" else None, **kw) for arm in ("event", "control")}
        W = {arm: np.array(m["projection"]) for arm, m in made.items() if m["projection"]}
        scale = 1.0
    else:
        scale = np.asarray(bias.parameters["scale"], dtype=np.float64) * np.ones(len(readouts))
        W = subspaces(X, e, scale, int(bias.parameters["subspace"]))
    arms = [arm for arm in ("event", "control") if arm in W and (arm == "event" or a["verify"]["control"])]
    direction, ref = np.asarray(e["direction"]), r["reference"]
    lo, hi = float((X[ref[0]:ref[1]] @ direction).mean()), float((X[e["first"]:e["last"] + 1] @ direction).mean())
    sign = 1.0 if hi >= lo else -1.0
    out["event"] = {"trajectory": i, "found_by": r["found_by"], "first": e["first"], "last": e["last"], "peak_over_limit": e["peak"] / r["limit"], "shift_sd": e["shift"], "direction": direction.tolist(),
                    "row_norm": {k: float(np.linalg.norm(w[0 if kern and k == "event" else -1] / scale)) for k, w in W.items()}, "projection": {"reference": lo, "event": hi},
                    **({"rows": {arm: m["rows"] for arm, m in made.items()}} if kern else {}), "subspace_W": W["event"].tolist()}
    _write(os.path.join(outdir, "event.json"), out["event"])
    save()
    v = a["verify"]
    freeze = v["steps"] // 2 if kern else int(bias.parameters["freeze_after"])
    parts = ("first_half", "second_half") if kern else ("before_freeze", "frozen")

    def spec(arm, j):
        if kern:
            return _kernel_bias(readouts, kern, W[arm], made[arm]["projection_offset"], made[arm]["sigma"])
        return dataclasses.replace(bias, parameters=dict(bias.parameters, subspace_W=W[arm].tolist(), seed=int(bias.parameters.get("seed") or 0) + j))
    for arm in arms:
        dump_config(_with(cfg, (spec(arm, 0),), seed + 500000), os.path.join(outdir, "biased.yaml" if arm == "event" else "control.yaml"))
    for j in range(v["runs"]):
        for arm in arms:
            q = spec(arm, j)
            vd = os.path.join(outdir, "verify", f"{arm}{j}")
            row = {"arm": arm, "run": j, "seed": seed + 500000 + j}
            try:
                _advance(_with(cfg, (q,), seed + 500000 + j), vd, v["steps"])
            except mm.OpenMMException as err:                 # NaN: counted, not hidden, and not the end of the other runs
                row["error"] = str(err)[:200]
            row.update(steps=_done(vd), seconds=_read(os.path.join(vd, "seconds.json")) or 0.0)
            if "error" not in row:
                row.update(score(vd, readouts, sign * direction, sign * lo, sign * hi, freeze, a["states"], parts))
            out["verify"].append(row)
            save()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir)
    e = r["event"]
    print(json.dumps({"event": None if e is None else {k: e[k] for k in ("trajectory", "first", "last", "peak_over_limit")}, "cost": r["cost"],
                      "verify": [{k: q[k] for k in ("arm", "run", "passages", "transitions", "error") if k in q} for q in r["verify"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
