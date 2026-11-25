"""One timed api.Job (2026-11-25 PTP1B sync / async pairing): python job_timed.py CONFIG OUTDIR STEPS
Prints one line TIMING {json}: import_s (om_sampling.runtime.api import), from_config_s (Job.from_config: config,
System), run_s (Job.run(steps): Context, Sidecar, MD loop, table commits, checkpoints, finish), rc, steps."""
import json
import sys
import time

t0 = time.perf_counter()
cfg, out, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
from om_sampling.runtime.api import Job  # noqa: E402
t1 = time.perf_counter()
job = Job.from_config(cfg, outdir=out)
t2 = time.perf_counter()
rc = job.run(steps)
t3 = time.perf_counter()
print("TIMING " + json.dumps({"import_s": t1 - t0, "from_config_s": t2 - t1, "run_s": t3 - t2, "rc": rc, "steps": steps}),
      flush=True)
