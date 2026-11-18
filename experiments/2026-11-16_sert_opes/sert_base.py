"""Plain MD speed for the same SERT system (user 2026-11-16: "加一个 正常 md 运行速度"): sert_case.build() (barostat +
flat-bottom restraint, no CV / bias / Sidecar), same LangevinMiddle 300 K, 1/ps, 2 fs, CUDA mixed, same seeds and start
as the other legs; minimise as api.Job does (tolerance 10, 200 steps). Per-chunk wall times (integ.step(chunk) +
getState(getEnergy)) -> <outdir>/timing.jsonl. Not resumable (speed only; re-running starts over, ~minutes).
    PYTHONPATH=<openmm-ES>/src:<this dir> python sert_base.py <H|L> <steps> <outdir> [chunk=10000]
"""
import json
import os
import sys
import time
from pathlib import Path

import openmm as mm
import openmm.unit as u

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sert_case as sc  # noqa: E402

start, steps, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve()
chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
out.mkdir(parents=True, exist_ok=True)
rep, frame = sc.STARTS[start]
baro_seed, seed = sc.seeds(start)
t0 = time.time()
b = sc.build(rep, frame, baro_seed)
integ = mm.LangevinMiddleIntegrator(sc.TEMP * u.kelvin, 1.0 / u.picosecond, 0.002 * u.picoseconds)
integ.setRandomNumberSeed(seed)
ctx = mm.Context(b["system"], integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in b["box"]])
ctx.setPositions([mm.Vec3(*p) for p in b["positions"]])
mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
ctx.setVelocitiesToTemperature(sc.TEMP * u.kelvin, seed)
t1 = time.time()
print(json.dumps({"setup_s": t1 - t0}), flush=True)
done = 0
with open(out / "timing.jsonl", "w") as tf:
    while done < steps:
        n = min(chunk, steps - done)
        t = time.perf_counter()
        integ.step(n)
        ctx.getState(getEnergy=True)
        dt = time.perf_counter() - t
        done += n
        tf.write(json.dumps({"step": done, "steps": n, "s": dt, "ms_per_step": 1e3 * dt / n,
                             "host": os.uname().nodename}) + "\n")
        tf.flush()
print(json.dumps({"done": done, "run_s": time.time() - t1}), flush=True)
