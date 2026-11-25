"""(copied 2026-11-23 for 0.8.16 vs 0.8.15) 0.8.15 vs 0.8.14: group-31 energy and forces of the MOLINK leg (PathAMolink, mixed) for each variant config on 5
perturbed PTP1B closed-start frames. Run once per module dir (OM_ES_MOLINK_MODULES), then compare the npz files.
    python bitwise.py OUT.npz        |     python bitwise.py --compare A.npz B.npz"""
import os
import sys

import numpy as np

if sys.argv[1] == "--compare":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    for k in sorted({x.rsplit("_", 1)[0] for x in a.files}):
        ea, eb, fa, fb = a[k + "_E"], b[k + "_E"], a[k + "_F"], b[k + "_F"]
        print(f"{k}: E bitwise {bool((ea == eb).all())}  F bitwise {bool((fa == fb).all())}  "
              f"max|dE| {np.abs(ea - eb).max():.3e}  max|dF| {np.abs(fa - fb).max():.3e}  |E| {np.abs(ea).max():.3e}")
    sys.exit(0)
import openmm as mm
import openmm.unit as u
from om_sampling.runtime import api
from om_sampling.runtime.molink_force import PathAMolink

HERE = "/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split"  # its variant configs (2026-11-23 copy)
out = {}
rng = np.random.default_rng(15)
for v in ("v1_C1", "v2_tor", "v3_trig", "v4_C2", "v5_C3", "v6_C3_cvpath", "v7_C3_pathmsd", "v8_C5"):
    job = api.Job.from_config(os.path.join(HERE, f"{v}.yaml"), outdir=os.devnull)
    system = job.system
    n0 = system.getNumForces()
    PathAMolink.from_config(job.config, system, job.topology, readout_device="cpu", pair_share=True)
    for i in range(n0, system.getNumForces()):
        system.getForce(i).setForceGroup(31)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*job.box)
    x0 = np.asarray(job.positions.value_in_unit(u.nanometer))
    ctx.setPositions(x0 * u.nanometer)
    ctx.getState(getPositions=True)
    E, F = [], []
    for k in range(5):
        ctx.setPositions((x0 + rng.normal(0, 0.01, x0.shape) * (k > 0)) * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={31})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    out[v + "_E"], out[v + "_F"] = np.array(E), np.array(F)
    del ctx
    print(v, "done", flush=True)
np.savez(sys.argv[1], **out)
