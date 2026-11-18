"""Our leg: api.Job 2D OPES on SERT (sert_case.ours_config), force_backend molink (hydration neighbour list) | torch.
Re-running the same command resumes from the newest checkpoint (api.Job). Wall times appended to <outdir>/times.jsonl.
    PYTHONPATH=<openmm-ES>/src:<molink python>:<this dir> python sert_ours.py <molink|torch> <H|L> <steps> <outdir> [ckpt_every]
molink needs OM_ES_MOLINK_BUILD (np- build) and OPENMM_KOKKOS_PLUGIN_DIR.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sert_case as sc  # noqa: E402

backend, start, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]).resolve()
ckpt = int(sys.argv[5]) if len(sys.argv) > 5 else 20
if backend == "molink":
    import openmm as mm
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
from om_sampling.runtime import api  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
job = api.Job.from_config(sc.ours_config(start, backend, checkpoint_every=ckpt), outdir=str(out))
t1 = time.time()
job.run(steps)
t2 = time.time()
res = {"backend": backend, "start": start, "target_steps": steps, "setup_s": t1 - t0, "run_s": t2 - t1,
       "host": os.uname().nodename, "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}
print(json.dumps(res), flush=True)
with open(out / "times.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
