"""R5 / R2 (docs/plan_r5_runtime_switch.md): the multi-walker launcher is molink.runtime.multiwalker (extracted from this
file on 2026-11-18; the old copy is in git). Everything is re-exported; run_walkers wraps the config in
sidecar.process.WorkerConfig so the shared Sidecar's config.yaml carries the molink worker keys (cv_names / cv_periods /
sidecar.method_factory). Usage unchanged:

    rc = run_walkers(config, n_walkers, outdir, walker_argv, run_id="mw")

Needs /home/ruigengji/molink on PYTHONPATH (R5-1, no fallback)."""
from __future__ import annotations

from molink.runtime import multiwalker as _impl
from molink.runtime.multiwalker import *  # noqa: F401,F403
from molink.runtime.multiwalker import common_resume_step, walker_dir  # noqa: F401

from ..sidecar.process import WorkerConfig


def run_walkers(config, n_walkers: int, outdir: str, walker_argv, **kw) -> int:
    return _impl.run_walkers(WorkerConfig(config), n_walkers, outdir, walker_argv, **kw)
