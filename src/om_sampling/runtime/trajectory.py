"""R5 / R2 (docs/plan_r5_runtime_switch.md): DCDTrajectory lives in molink.runtime.trajectory (extracted verbatim from
this file on 2026-11-18; the old copy is in git). This module IS that module (same object). Needs
/home/ruigengji/molink on PYTHONPATH (R5-1, no fallback)."""
import sys

from molink.runtime import trajectory as _impl

sys.modules[__name__] = _impl
