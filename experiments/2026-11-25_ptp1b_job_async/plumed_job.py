"""PLUMED leg of a PTP1B adaptive job (generalises ../2026-11-22_bench_ptp1b_v2/plumed_opes.py to any number of
OPES_METAD biases, e.g. the composite job): the same System and CVs, the static biases through plumed_input, one PLUMED
OPES_METAD per opes_metad bias (same SIGMA / BARRIER / PACE / TEMP), inside openmm-plumed (plumed_all build). Job
settings as the api runs: CV print every 500 steps, OPES state + OpenMM checkpoint every 10,000 steps. Wall time of
the step loop -> OUTDIR/timing.json.
    PYTHONPATH=<build_all/python>:src PLUMED_NUM_THREADS=N python plumed_job.py CONFIG STEPS OUTDIR"""
import json
import os
import sys
import time

import openmm as mm
import openmm.unit as u
import yaml

from om_sampling.cv.selection import resolve
from om_sampling.diagnostics.plumed_driver import plumed_input
from om_sampling.runtime import api

cfg_path, steps, out = sys.argv[1], int(sys.argv[2]), os.path.abspath(sys.argv[3])
os.makedirs(out, exist_ok=True)
t0 = time.time()
raw = yaml.safe_load(open(cfg_path))
opes = [b for b in raw["biases"] if b["kind"] == "opes_metad"]
static = [b for b in raw["biases"] if b["kind"] != "opes_metad"]
run = dict(raw["run"])
run.pop("molink_async", None)
job = api.Job.from_config({k: v for k, v in raw.items() if k not in ("sidecar", "run")} | {"biases": static, "run": run},
                          outdir=out)
system = job.system
cvs = resolve(job.config.cvs, job.topology, system.getNumParticles())
files = {}
script = plumed_input(cvs, job.config.biases, files=files, topology=job.topology)
lines = [ln for ln in script.splitlines() if not ln.startswith("PRINT")]
for b in opes:
    lines.append(f"opes_{b['name']}: OPES_METAD ARG={','.join(b['cvs'])} "
                 f"SIGMA={','.join(repr(float(s)) for s in b['sigma'])} BARRIER={float(b['barrier'])!r} "
                 f"PACE={int(b['pace'])} TEMP={float(b['temperature'])!r} FILE=KERNELS_{b['name']} "
                 f"STATE_WFILE=STATE_{b['name']} STATE_WSTRIDE=10000")
lines.append(f"PRINT ARG={','.join(c.name for c in cvs)},{','.join('opes_' + b['name'] + '.bias' for b in opes)} "
             f"STRIDE=500 FILE=COLVAR")
script = "\n".join(lines) + "\n"
os.chdir(out)
for name, text in files.items():
    open(name, "w").write(text)
open("plumed.dat", "w").write(script)
from openmmplumed import PlumedForce  # noqa: E402
system.addForce(PlumedForce(script))
integ = mm.LangevinMiddleIntegrator(run["temperature_K"] * u.kelvin, run["friction_per_ps"] / u.picosecond,
                                    run["timestep_ps"] * u.picoseconds)
integ.setRandomNumberSeed(run["seed"])
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPeriodicBoxVectors(*job.box)
ctx.setPositions(job.positions)
ctx.setVelocitiesToTemperature(run["temperature_K"] * u.kelvin, run["seed"] + 1_000_000)
t1 = time.time()
done = 0
while done < steps:
    n = min(10000, steps - done)
    integ.step(n)
    done += n
    if done % 10000 == 0:
        open("ckpt.chk", "wb").write(ctx.createCheckpoint())
ctx.getState(getPositions=True)
t2 = time.time()
res = {"config": cfg_path, "steps": steps, "setup_s": t1 - t0, "loop_s": t2 - t1,
       "steps_per_s": steps / (t2 - t1), "plumed_threads": os.environ.get("PLUMED_NUM_THREADS")}
json.dump(res, open("timing.json", "w"))
print("TIMING " + json.dumps(res), flush=True)
