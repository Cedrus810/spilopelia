"""PLUMED leg: the same SERT 2D OPES inside openmm-plumed (sert_case.plumed_input; PLUMED 2.10.1 all modules,
experiments/2026-11-16_plumed_all/). Same system / integrator / seeds as the api.Job leg.

Resume: re-running the same command continues from the checkpoint named in <outdir>/progress.json. Every `chunk` steps (multiple of PACE):
step(chunk) -> getState(getEnergy) at step count n (openmm-plumed then runs PLUMED update(n): kernel n deposited,
STATE written for n since n % STATE_WSTRIDE == 0) -> STATE copied to STATE.<n> + ckpt.<n>.chk -> progress.json (atomic) -> previous pair removed.
On resume PLUMED is started with setRestart(True) and STATE_RFILE = STATE.<n>; its first update after a start is
skipped (OPESmetad.cpp isFirstStep_), so kernel n is not deposited twice. KERNELS / COLVAR rows written after the last
checkpoint of a killed run remain in the appended files: analysis keeps, for each time, the last row.
Per-chunk wall times -> <outdir>/timing.jsonl.
    PYTHONPATH=<build_all/python>:<openmm-ES>/src:<this dir> PLUMED_NUM_THREADS=N \
      python sert_plumed.py <H|L> <steps> <outdir> [chunk=10000]
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import openmm as mm
import openmm.unit as u
from openmmplumed import PlumedForce

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sert_case as sc  # noqa: E402

start, steps, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve()
chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
assert chunk % sc.PACE == 0
out.mkdir(parents=True, exist_ok=True)
prog_f = out / "progress.json"
restart = prog_f.exists()

rep, frame = sc.STARTS[start]
baro_seed, seed = sc.seeds(start)
t0 = time.time()
b = sc.build(rep, frame, baro_seed)
system = b["system"]
script = sc.plumed_input(start, str(out), chunk, restart)
done = json.loads(prog_f.read_text())["step"] if restart else 0
if restart:
    script = script.replace(f"STATE_RFILE={out / 'STATE'}", f"STATE_RFILE={out / f'STATE.{done}'}")
(out / ("plumed_restart.dat" if restart else "plumed.dat")).write_text(script)
pf = PlumedForce(script)
pf.setRestart(restart)
pf.setForceGroup(1)
system.addForce(pf)
integ = mm.LangevinMiddleIntegrator(sc.TEMP * u.kelvin, 1.0 / u.picosecond, 0.002 * u.picoseconds)
integ.setRandomNumberSeed(seed)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
if restart:
    ctx.loadCheckpoint((out / f"ckpt.{done}.chk").read_bytes())
    assert ctx.getStepCount() == done, (ctx.getStepCount(), done)
else:
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in b["box"]])
    ctx.setPositions([mm.Vec3(*p) for p in b["positions"]])
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(sc.TEMP * u.kelvin, seed)
t1 = time.time()
print(json.dumps({"restart": restart, "from_step": done, "setup_s": t1 - t0,
                  "plumed_threads": os.environ.get("PLUMED_NUM_THREADS")}), flush=True)
with open(out / "timing.jsonl", "a") as tf:
    while done < steps:
        n = min(chunk, steps - done)
        t = time.perf_counter()
        integ.step(n)
        ctx.getState(getEnergy=True)     # PLUMED update at the new step count (see docstring)
        dt = time.perf_counter() - t
        done += n
        if done % chunk == 0:            # STATE was written for this step
            old = json.loads(prog_f.read_text())["step"] if prog_f.exists() else None
            shutil.copyfile(out / "STATE", out / f"STATE.{done}")
            (out / f"ckpt.{done}.chk").write_bytes(ctx.createCheckpoint())
            (out / "progress.json.tmp").write_text(json.dumps({"step": done}))
            os.replace(out / "progress.json.tmp", prog_f)      # the pair (STATE.n, ckpt.n.chk) becomes current here
            if old is not None and old != done:
                for f in (out / f"STATE.{old}", out / f"ckpt.{old}.chk"):
                    f.unlink(missing_ok=True)
        rec = {"step": done, "steps": n, "s": dt, "ms_per_step": 1e3 * dt / n, "host": os.uname().nodename}
        tf.write(json.dumps(rec) + "\n")
        tf.flush()
print(json.dumps({"done": done, "run_s": time.time() - t1}), flush=True)
