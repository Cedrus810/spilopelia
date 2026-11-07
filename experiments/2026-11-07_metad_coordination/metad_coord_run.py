"""Our strict WT-MetaD on the heavy CV (coord_case.py): api.Job, Sidecar metad, force_backend molink | torch, CUDA
mixed, segment = pace = 500, checkpoint_every 20 segments with background writing (production default), same system
and integrator settings as experiments/2026-11-05_metad_profile/profile_run.py. Wall times to <outdir>/times.json.
    OM_ES_TIMING=1 python metad_coord_run.py <molink|torch> <steps> <outdir>"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coord_case as cc  # noqa: E402

backend, steps, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve()
if out.exists():
    shutil.rmtree(out)  # this script's own output only
d, prm, crd = cc.dhfr()
a, b = cc.groups(prm)
s0, lo, hi = cc.grid()
cfg = {
    "system": {"loader": "amber", "prmtop": os.path.join(d, "JAC.prmtop"), "crd": os.path.join(d, "JAC.inpcrd")},
    "cvs": [{"name": "coord", "kind": "coordination", "atoms": [a, b], "r0": 0.6, "nn": 6}],
    "biases": [{"name": "mtd", "kind": "metad", "cvs": ["coord"], "sigma": [cc.SIGMA], "height": cc.HEIGHT,
                "pace": cc.PACE, "biasfactor": cc.BIASFACTOR, "temperature": cc.TEMP, "grid_min": [lo],
                "grid_max": [hi], "grid_bin": [cc.BINS]}],
    "sidecar": {"method": "metad", "update_stride": 1},
    "run": {"platform": "CUDA", "precision": "mixed", "segment_steps": cc.PACE, "checkpoint_every": 20, "mode": "strict",
            "temperature_K": cc.TEMP, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261107,
            "minimize": {"tolerance": 10.0, "max_steps": 200}, "force_backend": backend, "async_checkpoint": True},
}
if backend == "molink":
    import openmm as mm
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
from om_sampling.runtime import api  # noqa: E402

t0 = time.time()
job = api.Job.from_config(cfg, outdir=str(out))
t1 = time.time()
job.run(steps)
t2 = time.time()
res = {"backend": backend, "steps": steps, "s0": s0, "grid": [lo, hi], "setup_s": t1 - t0, "run_s": t2 - t1}
print(json.dumps(res), flush=True)
json.dump(res, open(out / "times.json", "w"), indent=1)
