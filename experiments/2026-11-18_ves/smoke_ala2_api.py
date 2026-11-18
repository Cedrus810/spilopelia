"""Smoke (181, 2080 Ti): VES (Fourier on ala2 phi, well-tempered target) through api.Job (CUDA mixed, strict Sidecar,
TorchForce leg), 10,000 steps (segments of 50 steps, a coefficient iteration every 10 samples), then resumed to 12,000;
the MOLINK leg must be refused.  PYTHONPATH=src python experiments/2026-11-18_ves/smoke_ala2_api.py"""
import json
import os
import time

from om_sampling.runtime.api import Job
from om_sampling.spec import config_from_dict

HERE = os.path.dirname(os.path.abspath(__file__))
raw = {"system": {"loader": "ala2"},
       "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
       "biases": [{"name": "v", "kind": "ves", "cvs": ["phi"], "basis": "fourier", "order": 6, "basis_min": "-pi",
                   "basis_max": "pi", "grid_bin": 100, "pace": 500, "temperature": 300.0, "stepsize": 1.0,
                   "target": "welltempered", "biasfactor": 5.0, "targetdist_stride": 5}],
       "sidecar": {"method": "ves", "update_stride": 10},
       "run": {"segment_steps": 50, "checkpoint_every": 40, "platform": "CUDA", "precision": "mixed",
               "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261118,
               "minimize": {"tolerance": 10.0, "max_steps": 200}}}
out = os.path.join(HERE, "smoke_181", "ala2")
for steps in (10000, 12000):
    t0 = time.time()
    Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=out).run(steps)
    print(json.dumps({"steps": steps, "wall_s": time.time() - t0}), flush=True)
mol = json.loads(json.dumps(raw))
mol["run"]["force_backend"] = "molink"
try:
    Job.from_config(config_from_dict(mol), outdir=os.path.join(HERE, "smoke_181", "molink_refused")).run(1000)
    print("MOLINK: NOT refused")
except ValueError as e:
    print(f"MOLINK refused: {e}")
