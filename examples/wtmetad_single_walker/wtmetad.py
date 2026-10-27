"""ala2 well-tempered MetaD through api.Job (v1 tooling T5; Phase 3 example): single walker, or --walkers K
sharing one Sidecar (multiple-walker MetaD, decision D2 — the launcher is the api itself, runtime.multiwalker).

    PYTHONPATH=src python examples/wtmetad_single_walker/wtmetad.py configs/ala2_wtmetad.yaml \
        --outdir runs/ala2_wtmetad [--steps N] [--platform CUDA] [--walkers K] [--ala2-dir DIR] \
        [--sidecar-work-base DIR]

Re-running the same command resumes every walker from their newest common checkpoint; a larger --steps extends a
finished run. The ala2 System comes from the config's `system: {loader: ala2}` block (openmmtools data, T5,
overridable here). Each walker writes <outdir>/w<k>/ (colvar.dat, bias_versions.jsonl, state.json, identity.json,
run.json, checkpoint) and the shared Sidecar logs to <outdir>/sidecar/ (working dir /dev/shm by default).
"""
import argparse
import os
import sys
import time

T0 = time.time()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--walkers", type=int, default=1, help="number of walkers sharing one Sidecar")
    ap.add_argument("--ala2-dir")
    ap.add_argument("--sidecar-work-base")
    a = ap.parse_args()
    log(f"START {' '.join(sys.argv)}")
    from om_sampling.runtime.api import Job
    from om_sampling.spec import load_config

    job = Job.from_config(load_config(a.config), outdir=a.outdir, walkers=a.walkers, platform=a.platform,
                          ala2_dir=a.ala2_dir, sidecar_work_base=a.sidecar_work_base, run_id="ala2_wtmetad",
                          log=log)
    job.run(a.steps)
    log(f"END {a.steps} steps")


if __name__ == "__main__":
    main()
