"""PBM-V5 smoke (181, 2080 Ti): PBMetaD on the MOLINK leg through api.Job (force_backend molink, module 0.8.7 via
OM_ES_MOLINK_MODULES, CUDA mixed, strict Sidecar), 10,000 steps then resumed to 12,000. Input = the TorchForce-leg
smoke experiments/2026-11-18_pbmetad/smoke_ala2_api.py (phi / psi families, 60 bins, WT 10) plus force_backend.
Afterwards the final table is put on a TorchForce leg (PathBPBMetaD) and the MOLINK leg (PathBPBMolink) of the same
ala2 System and the bias group energy / forces are compared at 20 perturbed ala2 configurations (CUDA double; MOLINK
sees float32 coordinates, so the differences are of float32 size)."""
import json
import os
import time

import numpy as np

from om_sampling.runtime.api import Job
from om_sampling.spec import config_from_dict

HERE = os.path.dirname(os.path.abspath(__file__))
raw = {"system": {"loader": "ala2"},
       "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
       "biases": [{"name": "pb", "kind": "pbmetad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                   "pace": 500, "biasfactor": 10.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                   "grid_max": ["pi", "pi"], "grid_bin": [60, 60]}],
       "sidecar": {"method": "pbmetad", "update_stride": 1},
       "run": {"segment_steps": 500, "checkpoint_every": 4, "platform": "CUDA", "precision": "mixed",
               "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261118,
               "force_backend": "molink", "minimize": {"tolerance": 10.0, "max_steps": 200}}}
out = os.path.join(HERE, "smoke_181", "ala2")
job = None
for steps in (10000, 12000):
    t0 = time.time()
    job = Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=out)
    job.run(steps)
    print(json.dumps({"steps": steps, "wall_s": round(time.time() - t0, 2)}), flush=True)
vers = [json.loads(l) for l in open(os.path.join(out, "bias_versions.jsonl"))]
print(json.dumps({"bias_versions": len(vers),
                  "run_json_molink": '"force_backend": "molink"' in open(os.path.join(out, "run.json")).read(),
                  "identity_molink": '"force_backend": "molink"' in open(os.path.join(out, "identity.json")).read()}),
      flush=True)

# final table on both legs (CUDA double), at 20 ala2 configurations (loader positions + 0.02 nm Gaussian noise)
import openmm as mm                                         # noqa: E402
import openmm.unit as u                                     # noqa: E402
from om_sampling.runtime.molink_force import PathBPBMolink  # noqa: E402
from om_sampling.runtime.openmm_torchforce import PathABias, PathBPBMetaD  # noqa: E402

cfg = config_from_dict(json.loads(json.dumps(raw)))
table = json.load(open(os.path.join(out, "state.json")))["sidecar"]["tables"]["pb"]    # SidecarRunner._resume reads it here
base = np.asarray(job.positions.value_in_unit(u.nanometer) if isinstance(job.positions, u.Quantity) else job.positions)
rng = np.random.default_rng(5)
confs = [base + rng.normal(0, 0.02, base.shape) for _ in range(20)]
res = {}
for leg in ("torch", "molink"):
    j = Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=os.path.join(HERE, "smoke_181", "scratch"))
    system = j.system
    pa = PathABias(cfg.cvs, [], system, j.topology, readout_device="cpu", add_to_system=False)
    pb = (PathBPBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=31) if leg == "torch"
          else PathBPBMolink(pa, cfg.biases[0], system, force_group=31))
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    if j.box is not None:                                   # as api.Job._wired
        if isinstance(j.box, u.Quantity):
            ctx.setPeriodicBoxVectors(*j.box)
        else:
            ctx.setPeriodicBoxVectors(*(np.asarray(j.box, dtype=np.float64) * u.nanometer))
    pb.set_values(ctx, table)
    E, F = [], []
    for x in confs:
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={31})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    res[leg] = (np.array(E), np.array(F))
print(json.dumps({"table_range": [min(table), max(table)], "E_torch_range": [res["torch"][0].min(), res["torch"][0].max()],
                  "dE_max": float(np.abs(res["torch"][0] - res["molink"][0]).max()),
                  "dF_max": float(np.abs(res["torch"][1] - res["molink"][1]).max()),
                  "F_max": float(np.abs(res["torch"][1]).max())}), flush=True)
