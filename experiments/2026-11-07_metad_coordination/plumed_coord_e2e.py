"""End-to-end WT-MetaD on the heavy CV (coord_case.py) inside openmm-plumed: copy of
experiments/2026-11-05_metad_profile/plumed_e2e.py with the CV and METAD replaced (2026-11-07). PLUMED: COORDINATION
GROUPA/GROUPB R_0=0.6 NN=6 (PLUMED's default switch stretch: a slightly different CV from ours, contract §1.1; the
value gap is known from experiments/2026-10-30_openmm_plumed) + METAD with our sigma / height / pace / biasfactor / grid.
Base and PLUMED MetaD Contexts alternate in one process, default 10 x 10,000 steps each in step(500) calls.
    python plumed_coord_e2e.py OUTDIR [rounds] [steps_per_round]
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coord_case as cc  # noqa: E402

out = sys.argv[1]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
per = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
os.makedirs(out, exist_ok=True)
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop"))
crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
mk = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
n_atoms = mk().getNumParticles()
ga, gb = cc.groups(prm)
s0, lo, hi = cc.grid()
script = (f"coord: COORDINATION GROUPA={','.join(str(i + 1) for i in ga)} GROUPB={','.join(str(i + 1) for i in gb)} "
          f"R_0=0.6 NN=6\n"
          f"mtd: METAD ARG=coord SIGMA={cc.SIGMA} HEIGHT={cc.HEIGHT} PACE={cc.PACE} BIASFACTOR={cc.BIASFACTOR} "
          f"TEMP={cc.TEMP} GRID_MIN={lo} GRID_MAX={hi} GRID_BIN={cc.BINS} FILE=" + os.path.join(out, "HILLS") + "\n")
open(os.path.join(out, "plumed.dat"), "w").write(script)


def context(system):
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261107)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*crd.boxVectors)
    ctx.setPositions(crd.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261107)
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
