"""R5 / R1 (docs/plan_r5_runtime_switch.md, user decisions R5-1..R5-3 2026-11-20 "可以"): this module IS molink.runtime.transport.protocol
(the same module object: private names, monkeypatching and isinstance checks behave as before). The code was extracted
verbatim from this file on 2026-11-18 (molink/runtime/EXTRACTION.md); the old copy is in git. Needs /home/ruigengji/molink on
PYTHONPATH; there is no fallback to the old copy (R5-1)."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("molink.runtime.transport.protocol")
