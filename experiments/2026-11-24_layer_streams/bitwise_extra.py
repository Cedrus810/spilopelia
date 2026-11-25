"""0.8.16 candidate vs 0.8.15, cases the 11-22 variants do not cover: upper / lower walls (term kinds 1, 2, exp 2 and 4,
active) and a nested COMBINE (combine of trig rows, 2 layers). Group-31 energy and forces, 5 perturbed PTP1B frames.
    python bitwise_extra.py OUT.npz   |   compare with bitwise.py --compare A.npz B.npz"""
import copy
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml
from om_sampling.runtime import api
from om_sampling.runtime.molink_force import PathAMolink
from om_sampling.spec import config_from_dict

HERE = "/home/ruigengji/openmm-ES/experiments/2026-11-23_c2_torsion_perf"  # its c2_20.yaml (2026-11-24 copy)
base = yaml.safe_load(open(os.path.join(HERE, "c2_20.yaml")))
names = [c["name"] for c in base["cvs"]]
tor, trig = names[:8], names[8:]
at = dict(zip(base["biases"][0]["cvs"], base["biases"][0]["at"]))
walls = copy.deepcopy(base)
walls["biases"] = [
    {"name": "uw", "kind": "upper_wall", "cvs": tor[:4], "kappa": [50.0] * 4, "at": [at[n] - 0.3 for n in tor[:4]], "exp": 2},
    {"name": "lw", "kind": "lower_wall", "cvs": trig[:6], "kappa": [30.0] * 6, "at": [0.9] * 6, "exp": 4},
    {"name": "h", "kind": "harmonic", "cvs": tor[4:], "kappa": [1.0] * 4, "at": [at[n] for n in tor[4:]]}]
nested = copy.deepcopy(base)
nested["cvs"].append({"name": "nest1", "kind": "combine", "args": trig[:4], "coefficients": [1.0, -0.5, 0.25, 2.0],
                      "powers": [2, 1, 3, 1]})
nested["cvs"].append({"name": "nest2", "kind": "combine", "args": ["nest1", trig[5]], "coefficients": [0.7, 1.3],
                      "powers": [2, 1]})
nested["biases"][0]["cvs"] += ["nest1", "nest2"]
nested["biases"][0]["kappa"] += [3.0, 2.0]
nested["biases"][0]["at"] += [0.1, -0.2]
out = {}
rng = np.random.default_rng(16)
for v, raw in (("walls", walls), ("nested", nested)):
    job = api.Job.from_config(config_from_dict(copy.deepcopy(raw)), outdir=os.devnull)
    system = job.system
    n0 = system.getNumForces()
    PathAMolink.from_config(job.config, system, job.topology, readout_device="cpu", pair_share=True)
    for i in range(n0, system.getNumForces()):
        system.getForce(i).setForceGroup(31)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*job.box)
    x0 = np.asarray(job.positions.value_in_unit(u.nanometer))
    E, F = [], []
    for k in range(5):
        ctx.setPositions((x0 + rng.normal(0, 0.01, x0.shape) * (k > 0)) * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={31})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    out[v + "_E"], out[v + "_F"] = np.array(E), np.array(F)
    print(v, "E", E, flush=True)
    del ctx
np.savez(sys.argv[1], **out)
