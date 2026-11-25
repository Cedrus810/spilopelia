"""PLUMED leg of the adaptive job (PLAN.md #2): the same System, C3 CVs, frozen harmonic biases (plumed_input) and
PLUMED OPES_METAD with the parameters of job_molink.yaml, inside openmm-plumed (plumed_all build). Comparable job
settings: CV print every 500 steps (= our segment readout), OPES state + OpenMM checkpoint every 10,000 steps (= our
checkpoint_every 20 segments). Wall time of the step loop -> <outdir>/timing.json.
    PYTHONPATH=<build_all/python>:src PLUMED_NUM_THREADS=N python plumed_opes.py STEPS OUTDIR"""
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
from om_sampling.spec import config_from_dict

HERE = os.path.dirname(os.path.abspath(__file__))
steps, out = int(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(out, exist_ok=True)
t0 = time.time()
raw = yaml.safe_load(open(os.path.join(HERE, "job_molink.yaml")))
opes = [b for b in raw["biases"] if b["kind"] == "opes_metad"][0]
static = [b for b in raw["biases"] if b["kind"] != "opes_metad"]
job = api.Job.from_config({k: v for k, v in raw.items() if k != "sidecar"} | {"biases": static}, outdir=out)
system = job.system
cvs = resolve(job.config.cvs, job.topology, system.getNumParticles())
files = {}
script = plumed_input(cvs, job.config.biases, files=files, topology=job.topology)
lines = [ln for ln in script.splitlines() if not ln.startswith("PRINT")]
lines.append(f"opes: OPES_METAD ARG={','.join(opes['cvs'])} SIGMA={','.join(repr(float(s)) for s in opes['sigma'])} "
             f"BARRIER={float(opes['barrier'])!r} PACE={int(opes['pace'])} TEMP={float(opes['temperature'])!r} "
             f"FILE=KERNELS STATE_WFILE=STATE STATE_WSTRIDE=10000")
lines.append(f"PRINT ARG={','.join(c.name for c in cvs)},opes.bias STRIDE=500 FILE=COLVAR")
script = "\n".join(lines) + "\n"
os.chdir(out)
for name, text in files.items():
    open(name, "w").write(text)
open("plumed.dat", "w").write(script)
from openmmplumed import PlumedForce
system.addForce(PlumedForce(script))
ro = job.run_opts
integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                    ro["timestep_ps"] * u.picoseconds)
integ.setRandomNumberSeed(ro["seed"])
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPeriodicBoxVectors(*job.box)
ctx.setPositions(job.positions)
ctx.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, ro["seed"] + 1_000_000)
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
json.dump({"steps": steps, "setup_s": t1 - t0, "loop_s": t2 - t1, "plumed_threads": os.environ.get("PLUMED_NUM_THREADS")},
          open("timing.json", "w"))
print(json.dumps({"steps": steps, "setup_s": t1 - t0, "loop_s": t2 - t1}))
