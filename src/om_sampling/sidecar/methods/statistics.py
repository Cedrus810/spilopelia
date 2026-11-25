"""R5 / R2 (docs/plan_r5_runtime_switch.md): SampleStatistics lives in molink.runtime.statistics (extracted verbatim
from this file on 2026-11-18; the old copy is in git). This module is the same module object (alias), so existing
imports keep working. Needs /home/ruigengji/molink on PYTHONPATH (R5-1, no fallback)."""
import sys

from molink.runtime import statistics as _impl

sys.modules[__name__] = _impl
