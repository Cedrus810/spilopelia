"""Smoke (181, 2080 Ti): opes_explore / ves / opes_expanded on the MOLINK leg through api.Job (force_backend molink,
CUDA mixed, strict Sidecar), each 10,000 steps then resumed to 12,000. Bias blocks = the TorchForce-leg smokes of
experiments/2026-11-18_{opes_explore,ves,opes_expanded}/smoke_ala2_api.py (opes_explore 2D phi/psi, ves Fourier on
phi, opes_expanded 18 + P0 umbrellas on phi), so both legs ran the same input. pbmetad must still be refused.
Run with OM_ES_MOLINK_BUILD / OPENMM_KOKKOS_PLUGIN_DIR / PYTHONPATH as smoke_ala2_api.sh."""
import json
import os
import time

from om_sampling.runtime.api import Job
from om_sampling.spec import config_from_dict

HERE = os.path.dirname(os.path.abspath(__file__))
PHI = {"name": "phi", "kind": "torsion", "atoms": "phi:1"}
PSI = {"name": "psi", "kind": "torsion", "atoms": "psi:1"}
RUN = {"segment_steps": 500, "checkpoint_every": 4, "platform": "CUDA", "precision": "mixed", "temperature_K": 300.0,
       "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261118, "force_backend": "molink",
       "minimize": {"tolerance": 10.0, "max_steps": 200}}
CASES = {
    "opes_explore": ([PHI, PSI], {"name": "oe", "kind": "opes_explore", "cvs": ["phi", "psi"], "sigma": [0.15, 0.15],
                                  "barrier": 30.0, "pace": 500, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                                  "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}, 1, {}),
    "ves": ([PHI], {"name": "v", "kind": "ves", "cvs": ["phi"], "basis": "fourier", "order": 6, "basis_min": "-pi",
                    "basis_max": "pi", "grid_bin": 100, "pace": 500, "temperature": 300.0, "stepsize": 1.0,
                    "target": "welltempered", "biasfactor": 5.0, "targetdist_stride": 5}, 10,
            {"segment_steps": 50, "checkpoint_every": 40}),
    "opes_expanded": ([PHI], {"name": "oe", "kind": "opes_expanded", "cvs": ["phi"], "cv_min": "-pi", "cv_max": "pi",
                              "sigma": 0.3, "add_p0": True, "observation_steps": 10, "pace": 500,
                              "temperature": 300.0, "grid_min": "-pi", "grid_max": "pi", "grid_bin": 100}, 1, {}),
}


def raw(kind):
    cvs, bias, stride, run = CASES[kind]
    return {"system": {"loader": "ala2"}, "cvs": cvs, "biases": [bias],
            "sidecar": {"method": kind, "update_stride": stride}, "run": {**RUN, **run}}


for kind in CASES:
    out = os.path.join(HERE, "smoke_181", kind)
    for steps in (10000, 12000):
        t0 = time.time()
        Job.from_config(config_from_dict(raw(kind)), outdir=out).run(steps)
        print(json.dumps({"kind": kind, "steps": steps, "wall_s": round(time.time() - t0, 2)}), flush=True)
    vers = [json.loads(l) for l in open(os.path.join(out, "bias_versions.jsonl"))]
    # (the 2026-11-18 log printed "force_backend": null here: this line read a top-level key; run.json / identity.json
    # hold "force_backend": "molink" nested - checked with grep, RESULTS.md)
    molink = '"force_backend": "molink"' in open(os.path.join(out, "run.json")).read()
    print(json.dumps({"kind": kind, "bias_versions": len(vers), "run_json_molink": molink}), flush=True)
pb = {"system": {"loader": "ala2"}, "cvs": [PHI, PSI],
      "biases": [{"name": "pb", "kind": "pbmetad", "cvs": ["phi", "psi"], "sigma": [0.3, 0.3], "height": 1.2,
                  "pace": 500, "temperature": 300.0, "biasfactor": 6.0, "grid_min": ["-pi", "-pi"],
                  "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}],
      "sidecar": {"method": "pbmetad", "update_stride": 1}, "run": dict(RUN)}
try:
    Job.from_config(config_from_dict(pb), outdir=os.path.join(HERE, "smoke_181", "pbmetad_refused")).run(1000)
    print("pbmetad on MOLINK: NOT refused")
except ValueError as e:
    print(f"pbmetad on MOLINK refused: {e}")
