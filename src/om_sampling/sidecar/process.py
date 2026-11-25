"""R5 / R1 + R2 (docs/plan_r5_runtime_switch.md, user decisions R5-1..R5-3 2026-11-20 "可以"): SidecarProcess comes from
molink.runtime.process (extracted from this file on 2026-11-18; the old copy is in git). Since R2 the worker is molink's
(molink.runtime.worker, molink's default worker_module). The molink worker reads a plain YAML dict with the generic keys
cv_names / cv_periods / biases and builds the method through sidecar.method_factory; WorkerConfig adds those to the
openmm-ES Config (the Sidecar's config.yaml = Config.to_dict() + cv_names + cv_periods + sidecar.method_factory; the run's
config.resolved.yaml is unchanged). Needs /home/ruigengji/molink on PYTHONPATH (R5-1, no fallback)."""
from molink.runtime import process as _impl
from molink.runtime.process import *  # noqa: F401,F403  (module-level helpers, as before)

METHOD_FACTORY = "om_sampling.sidecar.methods:make_method"


class WorkerConfig:
    """An openmm-ES Config (or its dict form) as the molink worker reads it. Duck-types what the molink runtime uses
    of a config (.extra, .cvs, .biases, .to_dict()); to_dict() = Config.to_dict() + cv_names / cv_periods (the CV
    columns and periods, 0.0 = non-periodic, as the openmm-ES worker took them from the parsed CVs) +
    sidecar.method_factory (unless given). Wrapping a WorkerConfig again is a no-op."""

    def __new__(cls, config):
        if isinstance(config, WorkerConfig):
            return config
        return super().__new__(cls)

    def __init__(self, config):
        if isinstance(config, WorkerConfig):
            return
        if isinstance(config, dict):
            from ..spec.config import config_from_dict
            from .methods import WORKER_KEYS
            config = config_from_dict({k: v for k, v in config.items() if k not in WORKER_KEYS})
        self.config = config
        self.extra, self.cvs, self.biases = config.extra, config.cvs, config.biases

    def to_dict(self) -> dict:
        d = self.config.to_dict()
        d["cv_names"] = [c.name for c in self.cvs]
        d["cv_periods"] = [float(c.period) for c in self.cvs]
        sc = dict(d.get("sidecar") or {})
        sc.setdefault("method_factory", METHOD_FACTORY)
        d["sidecar"] = sc
        return d


class SidecarProcess(_impl.SidecarProcess):
    """molink SidecarProcess (worker molink.runtime.worker) whose config.yaml is WorkerConfig(config).to_dict()."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(WorkerConfig(config), *args, **kwargs)
