"""R5 / R2 (docs/plan_r5_runtime_switch.md; user decisions R5-1..R5-3 2026-11-20 "可以"; user 2026-11-20 "R2 做了"): the
Sidecar worker is molink.runtime.worker (extracted from this file on 2026-11-18, molink/runtime/EXTRACTION.md; the old
copy is in git). This module IS that module (same object). The worker builds the openmm-ES methods through
`sidecar.method_factory: "om_sampling.sidecar.methods:make_method"` and reads the generic keys cv_names / cv_periods /
biases; sidecar.process.WorkerConfig writes them into the Sidecar's config.yaml. `python -m om_sampling.sidecar.worker`
still works for such a config. Needs /home/ruigengji/molink on PYTHONPATH (R5-1, no fallback)."""
import sys

from molink.runtime import worker as _impl

if __name__ == "__main__":
    sys.exit(_impl.main())
sys.modules[__name__] = _impl
