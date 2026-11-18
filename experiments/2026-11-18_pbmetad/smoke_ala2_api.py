"""Smoke (181, 2080 Ti): PBMetaD on ala2 phi / psi through api.Job (CUDA mixed, strict Sidecar, TorchForce leg),
10,000 steps, then the same config resumed to 12,000. Output smoke_181/ala2/.
    PYTHONPATH=src python experiments/2026-11-18_pbmetad/smoke_ala2_api.py"""
import json
import os
import time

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
               "minimize": {"tolerance": 10.0, "max_steps": 200}}}
out = os.path.join(HERE, "smoke_181", "ala2")
for steps in (10000, 12000):
    t0 = time.time()
    Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=out).run(steps)
    print(json.dumps({"steps": steps, "wall_s": time.time() - t0}), flush=True)
