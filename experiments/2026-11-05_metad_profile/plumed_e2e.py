"""End-to-end WT-MetaD inside openmm-plumed (PlumedForce), the counterpart of profile_run.py (user 2026-11-06:
"看看 fulda 上对比我们的和openmm-plumed 性能差别"). Same DHFR system (amber loader defaults: PME 0.9 nm, HBonds),
minimisation (tolerance 10, 200 steps), LangevinMiddle 300 K / 1 ps^-1 / 2 fs, CUDA mixed, and the same MetaD
(phi/psi of residue 79, SIGMA 0.35, HEIGHT 1.2, PACE 500, BIASFACTOR 6, TEMP 300, GRID -pi..pi x 100 bins).
Two Contexts in one process, base and PLUMED MetaD, timed in alternating rounds (default 10 x 10,000 steps each, in
step(500) calls as the runner's segments) after a 1,000-step warm-up; ms/step and ns/day per Context.
PLUMED's threads = PLUMED_NUM_THREADS (logged).

    python plumed_e2e.py OUTDIR [rounds] [steps_per_round]
"""
import json
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import openmmtools
from openmmplumed import PlumedForce

from om_sampling.cv.selection import resolve
from om_sampling.diagnostics.plumed_driver import plumed_input
from om_sampling.spec import CVSpec

out = sys.argv[1]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
per = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
os.makedirs(out, exist_ok=True)
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop"))
crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
mk = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
n_atoms = mk().getNumParticles()
cvs = [CVSpec("phi", "torsion", "phi:79", True, {}), CVSpec("psi", "torsion", "psi:79", True, {})]
text = plumed_input(resolve(cvs, prm.topology, n_atoms), [], files={}, topology=prm.topology)
script = "\n".join(l for l in text.splitlines() if not l.startswith("PRINT")) + "\n"
script += ("mtd: METAD ARG=phi,psi SIGMA=0.35,0.35 HEIGHT=1.2 PACE=500 BIASFACTOR=6 TEMP=300 "
           "GRID_MIN=-pi,-pi GRID_MAX=pi,pi GRID_BIN=100,100 FILE=" + os.path.join(out, "HILLS") + "\n")
open(os.path.join(out, "plumed.dat"), "w").write(script)


def context(system):
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261105)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*crd.boxVectors)
    ctx.setPositions(crd.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261105)
    return ctx


sp = mk()
f = PlumedForce(script)
f.setForceGroup(1)
sp.addForce(f)
ctxs = {"base": context(mk()), "plumed_metad": context(sp)}
for c in ctxs.values():
    c.getIntegrator().step(1000)
    c.getState(getEnergy=True)
ms = {k: [] for k in ctxs}
for r in range(rounds):
    for k, c in (list(ctxs.items()) if r % 2 == 0 else list(ctxs.items())[::-1]):
        integ = c.getIntegrator()
        t = time.perf_counter()
        for _ in range(per // 500):
            integ.step(500)
        c.getState(getEnergy=True)
        ms[k].append(1e3 * (time.perf_counter() - t) / per)
    print(f"round {r + 1}: " + ", ".join(f"{k} {v[-1]:.4f}" for k, v in ms.items()), flush=True)
res = {k: {"ms_per_step_median": float(np.median(v)), "ns_per_day": 2e-6 * 86400 / (float(np.median(v)) * 1e-3),
           "all_ms": v} for k, v in ms.items()}
res["plumed_threads"] = os.environ.get("PLUMED_NUM_THREADS")
# hills: PLUMED flushes HILLS only at exit; count them from the file afterwards
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "all_ms"})
                  for k, v in res.items()}), flush=True)
json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
