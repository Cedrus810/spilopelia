"""Where do the 8-13 s extra before the MD loop go? (runs/20261107_rep: 3 of 10 runs; user 2026-11-07 "可以 看一眼").
Wraps profile_run.py without touching src/: monkeypatches the stages of api.Job.run before the loop and records
time.monotonic() (same clock as md_timing.jsonl) start / end of each, written to <outdir>/prestart.json:

  path_a        PathABias / PathAMolink construction (TorchScript module or MOLINK module, CV resolution)
  path_b        PathBMetaD / PathBMolink construction (table force)
  context       openmm.Context(...) (platform init, kernel compilation / cache, plugin kernels)
  minimize      LocalEnergyMinimizer.minimize
  runner_init   SidecarRunner.__init__ (Sidecar launch, HELLO, identity / config files)
  run_json      Job._record_run_json (run.json on NFS)
  runner_run    SidecarRunner.run entry -> first boundary is in md_timing.jsonl (first 500 steps incl. first force
                evaluation / CUDA Graphs capture)

    python prestart_timing.py <same arguments as profile_run.py>
"""
import json
import os
import runpy
import sys
import time

import openmm

HERE = os.path.dirname(os.path.abspath(__file__))
REC = []


def timed(label, fn):
    def wrapper(*a, **k):
        t = time.monotonic()
        try:
            return fn(*a, **k)
        finally:
            REC.append({"stage": label, "t0": t, "t1": time.monotonic()})
    return wrapper


_Context = openmm.Context
openmm.Context = timed("context", _Context)  # returns the real Context object (no isinstance checks on it in src/)
openmm.LocalEnergyMinimizer.minimize = staticmethod(timed("minimize", openmm.LocalEnergyMinimizer.minimize))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
from om_sampling.runtime import api, openmm_torchforce as otf  # noqa: E402

otf.PathABias.from_config = classmethod(timed("path_a", otf.PathABias.from_config.__func__))
otf.PathBMetaD.__init__ = timed("path_b", otf.PathBMetaD.__init__)
if sys.argv[1] == "molink":  # own from_config / __init__ (PathAMolink.__init__ calls PathABias.__init__, untimed)
    from om_sampling.runtime import molink_force as mf  # noqa: E402
    mf.PathAMolink.from_config = classmethod(timed("path_a", mf.PathAMolink.from_config.__func__))
    mf.PathBMolink.__init__ = timed("path_b", mf.PathBMolink.__init__)
otf.SidecarRunner.__init__ = timed("runner_init", otf.SidecarRunner.__init__)
api.Job._record_run_json = timed("run_json", api.Job._record_run_json)
_run = otf.SidecarRunner.run


def run_marked(self, total):
    REC.append({"stage": "runner_run_entry", "t0": time.monotonic(), "t1": time.monotonic()})
    return _run(self, total)


otf.SidecarRunner.run = run_marked
_jobrun = api.Job.run


def jobrun_marked(self, *a, **k):
    REC.append({"stage": "job_run_entry", "t0": time.monotonic(), "t1": time.monotonic()})
    try:
        return _jobrun(self, *a, **k)
    finally:
        REC.append({"stage": "job_run_exit", "t0": time.monotonic(), "t1": time.monotonic()})


api.Job.run = jobrun_marked
out = os.path.abspath(sys.argv[3])
sys.argv = [os.path.join(HERE, "profile_run.py")] + sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    # PathAMolink / PathBMolink subclass the wrapped classes: their super().__init__ / from_config hit the wrappers
    REC.sort(key=lambda r: r["t0"])
    t_entry = next((r["t0"] for r in REC if r["stage"] == "job_run_entry"), None)
    first = None
    p = os.path.join(out, "md_timing.jsonl")
    if os.path.exists(p):
        with open(p) as fh:
            first = json.loads(fh.readline())["sample_sent"]
    summary = {r["stage"] + (f"#{i}" if sum(q["stage"] == r["stage"] for q in REC) > 1 else ""): round(r["t1"] - r["t0"], 4)
               for i, r in enumerate(REC)}
    if t_entry is not None:
        summary["entry_to_first_boundary"] = round(first - t_entry, 4) if first else None
        rr = next((r["t0"] for r in REC if r["stage"] == "runner_run_entry"), None)
        if rr and first:
            summary["runner_run_to_first_boundary"] = round(first - rr, 4)
    json.dump({"records": REC, "summary_s": summary}, open(os.path.join(out, "prestart.json"), "w"), indent=1)
    print("prestart:", json.dumps(summary), flush=True)
