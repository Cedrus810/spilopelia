"""Smoke: where does the strict OPES RESULT wait go? ala2 2D OPES (phi, psi) on a 211 x 111 table (= 23,421 nodes,
the size of the 2026-11-02 hydration x chi1 grid), strict, 60 updates, with OM_ES_TIMING=1 so that the MD
(md_timing.jsonl) and the Sidecar (sidecar/timing.jsonl) log monotonic timestamps of every update.

    OM_ES_TIMING=1 PYTHONPATH=src python experiments/2026-11-02_perf_sidecar/smoke_timing.py [steps] [outdir name]
"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent


def config():
    return {
        "system": {"loader": "ala2"},
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"},
                {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
        "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["phi", "psi"], "sigma": [0.15, 0.15],
                    "barrier": 20.0, "pace": 500, "temperature": 300.0,
                    "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"], "grid_bin": [210, 110]}],
        "sidecar": {"method": "opes", "update_stride": 1},
        "run": {"platform": "CUDA", "precision": "mixed", "segment_steps": 500, "checkpoint_every": 20,
                "mode": "strict", "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002,
                "seed": 20261102, "minimize": {"tolerance": 10.0, "max_steps": 200}},
    }


def main():
    assert os.environ.get("OM_ES_TIMING"), "set OM_ES_TIMING=1"
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    name = sys.argv[2] if len(sys.argv) > 2 else "run_timing"
    from om_sampling.runtime import api
    out = HERE / name
    if out.exists():
        shutil.rmtree(out)          # this script's own output only
    t0 = time.time()
    job = api.Job.from_config(config(), outdir=str(out))
    t1 = time.time()
    job.run(steps)
    t2 = time.time()
    res = {"steps": steps, "out": name, "setup_s": t1 - t0, "run_s": t2 - t1}
    print(json.dumps(res), flush=True)
    json.dump(res, open(HERE / f"{name}_times.json", "w"), indent=1)


if __name__ == "__main__":
    main()
