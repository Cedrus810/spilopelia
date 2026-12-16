"""Run a config until its CVs enter a target state (2026-12-16, TODOLIST 1215 H110): first-passage stopping for
infrequent MetaD / unbiased transition times / committor-style "run until".

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.until CONFIG OUTDIR --state "B:x=0.3,2[&y=lo,hi]" \
        [--chunk-steps 50000] [--max-steps N (default run.steps)] [--replicas K [--seed-stride 1]]

The run advances in chunks through the normal resume path: Job.run(done + chunk) on OUTDIR, each call ending on a
checkpoint (so the trajectory is the one a single long run would give; the resume is exact, tests/api). After every
chunk the colvar rows written since the last check (every run.segment_steps) are tested; the first row whose CVs lie
in the state box ends the run: OUTDIR/stop.json {"reached": true, step, time_ps, cvs, bias columns of that row,
"overshoot_steps": steps run past it}. Reaching --max-steps without it gives {"reached": false, "steps"}. Rerunning
the same command continues (a stop.json with reached = true returns at once). The stop resolution is one colvar row;
the run itself overshoots by up to one chunk (the Context is rebuilt per chunk: choose chunks long against the build
time). Single walker only. For iMetaD, analysis.imetad rescales the time from the same colvar. No conclusions are
written.

--replicas K (2026-12-16, TODOLIST 1215 H111): K independent runs OUTDIR/rep<k> one after another (same device,
serial), replica k with run.seed + k * --seed-stride (integrator noise and initial velocities), each as above;
OUTDIR/until.json lists every replica's result plus the reached steps / times; rerunning continues the unfinished
replicas. The replica directories are the RUN_DIRs of analysis.imetad (metad configs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _rows(path):
    from ..analysis.opes_dg import read_colvar
    if not os.path.exists(path):
        return None, None
    return read_colvar(path)


def run(config_path, outdir, state_box, chunk_steps=50000, max_steps=None) -> dict:
    from ..spec.config import load_config
    from .api import Job
    stop = os.path.join(outdir, "stop.json")
    if os.path.exists(stop):
        prev = json.load(open(stop))
        if prev.get("reached"):
            return prev
    cfg = load_config(config_path)
    sc = cfg.extra.get("sidecar") or {}
    if int(sc.get("walkers", 1)) > 1:
        raise ValueError("runtime.until: single walker only")
    if max_steps is None:
        max_steps = (cfg.extra.get("run") or {}).get("steps")
    if max_steps is None:
        raise ValueError("runtime.until: give --max-steps or run.steps")
    max_steps = int(max_steps)
    if chunk_steps < 1:
        raise ValueError("--chunk-steps must be >= 1")
    cv_path = os.path.join(outdir, "colvar.dat")
    st_path = os.path.join(outdir, "state.json")
    done = json.load(open(st_path))["step"] if os.path.exists(st_path) else 0
    checked = 0                                          # colvar rows already tested (re-test all on a restart)
    while True:
        names, data = _rows(cv_path)
        if names is not None and len(data) > checked:
            bad = [cv for cv, _, _ in state_box if cv not in names]
            if bad:
                raise ValueError(f"state CVs {bad} not in colvar columns {names}")
            for r in range(checked, len(data)):
                row = dict(zip(names, (float(v) for v in data[r])))
                if all(lo <= row[cv] <= hi for cv, lo, hi in state_box):
                    out = {"reached": True, "step": int(row["step"]), "time_ps": row.get("time_ps"),
                           "cvs": {cv: row[cv] for cv in names if cv not in ("step", "time_ps")},
                           "overshoot_steps": int(done - row["step"])}
                    with open(stop, "w") as f:
                        json.dump(out, f, indent=1)
                    return out
            checked = len(data)
        if done >= max_steps:
            out = {"reached": False, "steps": done}
            with open(stop, "w") as f:
                json.dump(out, f, indent=1)
            return out
        target = min(done + chunk_steps, max_steps)
        Job.from_config(cfg, outdir=outdir).run(target)
        done = json.load(open(st_path))["step"]


def run_replicas(config_path, outdir, state_box, replicas, chunk_steps=50000, max_steps=None, seed_stride=1) -> dict:
    import dataclasses
    from ..spec.config import dump_config, load_config
    cfg = load_config(config_path)
    ro = dict(cfg.extra.get("run") or {})
    if "seed" not in ro:
        raise ValueError("runtime.until --replicas: the config needs run.seed (replica k uses seed + k * stride)")
    os.makedirs(outdir, exist_ok=True)
    res = []
    for k in range(int(replicas)):
        d = os.path.join(outdir, f"rep{k}")
        os.makedirs(d, exist_ok=True)
        cp = os.path.join(d, "config.until.yaml")
        if not os.path.exists(cp):
            ex = dict(cfg.extra, run=dict(ro, seed=int(ro["seed"]) + k * int(seed_stride)))
            dump_config(dataclasses.replace(cfg, extra=ex), cp)
        res.append(dict(run(cp, d, state_box, chunk_steps, max_steps), replica=k, dir=d))
    hit = [r for r in res if r["reached"]]
    out = {"replicas": len(res), "reached": len(hit), "steps": [r["step"] for r in hit],
           "times_ps": [r["time_ps"] for r in hit], "runs": res}
    with open(os.path.join(outdir, "until.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main(argv=None) -> int:
    from ..analysis.opes_dg import parse_state
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--state", required=True)
    ap.add_argument("--chunk-steps", type=int, default=50000)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--replicas", type=int, default=None)
    ap.add_argument("--seed-stride", type=int, default=1)
    a = ap.parse_args(argv)
    box = parse_state(a.state)[1]
    if a.replicas:
        r = run_replicas(a.config, a.outdir, box, a.replicas, a.chunk_steps, a.max_steps, a.seed_stride)
        print(json.dumps({k: v for k, v in r.items() if k != "runs"}))
    else:
        print(json.dumps(run(a.config, a.outdir, box, a.chunk_steps, a.max_steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
