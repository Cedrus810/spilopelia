"""R5 / R2 (docs/plan_r5_runtime_switch.md): the multi-walker Sidecar worker is molink.runtime.multi (extracted from
this file on 2026-11-18; the old copy is in git). This module IS that module (same object). Needs
/home/ruigengji/molink on PYTHONPATH (R5-1, no fallback)."""
import sys

from molink.runtime import multi as _impl

sys.modules[__name__] = _impl
