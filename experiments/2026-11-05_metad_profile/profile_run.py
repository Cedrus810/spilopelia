"""Where does a strict MetaD run spend its wall time outside integrator.step? DHFR (openmmtools JAC, 23,558 atoms),
2D WT-MetaD on phi/psi of residue 79 (the ledger's), grid 100 x 100 bins (101 x 101 periodic table), pace = segment
= 500, strict, Sidecar method metad, CUDA mixed; force_backend torch | molink. Whole run under cProfile; OM_ES_TIMING=1
for the per-update wait stages.

    OM_ES_TIMING=1 python profile_run.py <torch|molink> <steps> <outdir> [checkpoint_every (segments), default 20]
                                         [async|sync (run.async_checkpoint; default: the api default)] [noprofile]
With background checkpoint writing cProfile sees only the main thread: use run_s (wall clock), or noprofile.
"""
import cProfile
import json
import os
import pstats
import shutil
import sys
import time
from pathlib import Path

import openmmtools

backend, steps, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve()
ckpt_every = int(sys.argv[4]) if len(sys.argv) > 4 else 20
ck_mode = sys.argv[5] if len(sys.argv) > 5 else None
use_prof = "noprofile" not in sys.argv[6:]
if out.exists():
    shutil.rmtree(out)  # this script's own output only
dhfr = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
cfg = {
    "system": {"loader": "amber", "prmtop": os.path.join(dhfr, "JAC.prmtop"), "crd": os.path.join(dhfr, "JAC.inpcrd")},
    "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:79"}, {"name": "psi", "kind": "torsion", "atoms": "psi:79"}],
    "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                "pace": 500, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}],
    "sidecar": {"method": "metad", "update_stride": 1},
    "run": {"platform": "CUDA", "precision": "mixed", "segment_steps": 500, "checkpoint_every": ckpt_every, "mode": "strict",
            "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261105,
            "minimize": {"tolerance": 10.0, "max_steps": 200}, "force_backend": backend},
}
if ck_mode is not None:
    cfg["run"]["async_checkpoint"] = {"async": True, "sync": False}[ck_mode]
if backend == "molink":
    import openmm as mm
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
from om_sampling.runtime import api

t0 = time.time()
job = api.Job.from_config(cfg, outdir=str(out))
t1 = time.time()
prof = cProfile.Profile() if use_prof else None
if prof:
    prof.enable()
job.run(steps)
if prof:
    prof.disable()
t2 = time.time()
if prof:
    prof.dump_stats(str(out / "profile.pstats"))
    with open(out / "profile_top.txt", "w") as fh:
        st = pstats.Stats(prof, stream=fh).sort_stats("cumulative")
        st.print_stats(45)
        st.sort_stats("tottime").print_stats(30)
res = {"backend": backend, "steps": steps, "checkpoint_every": ckpt_every, "async_checkpoint": ck_mode,
       "profiled": use_prof, "setup_s": t1 - t0, "run_s": t2 - t1}
print(json.dumps(res), flush=True)
json.dump(res, open(out / "times.json", "w"), indent=1)
