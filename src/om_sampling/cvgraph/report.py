"""CVGraph plan report for a job configuration (docs/design_cvgraph.md §2.4, CG-0):

    PYTHONPATH=src python -m om_sampling.cvgraph.report CONFIG.yaml [--json]

Builds the System / Topology the way api.Job does (registered loader or system_loader), resolves the CVs and prints
plan() / summary(): forces per leg, CV evaluations per step, pair terms vs shared switch evaluations, MSD entries,
hydration pairs, combine depths. No Context, no GPU, nothing written."""
from __future__ import annotations

import argparse
import json
import os
import sys


def plan_config(config) -> dict:
    """plan() of a config (YAML path, Config or dict) whose system comes from the config (system: / system_loader:)."""
    from ..cv.selection import resolve
    from ..runtime.api import Job
    from .plan import plan
    job = Job.from_config(config, outdir=os.devnull)        # outdir unused: nothing is run or written
    if job.system is None:
        raise ValueError("the config has no system: / system_loader:, so the CVs cannot be resolved here")
    cvs = resolve(job.config.cvs, job.topology, job.system.getNumParticles())
    return plan(cvs, job.config.biases, job.system.usesPeriodicBoundaryConditions())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CVGraph plan report (docs/design_cvgraph.md §2.4)")
    ap.add_argument("config")
    ap.add_argument("--json", action="store_true", help="print the full plan as JSON instead of the summary")
    args = ap.parse_args(argv)
    from .plan import summary
    p = plan_config(args.config)
    print(json.dumps(p, indent=1, default=str) if args.json else summary(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
