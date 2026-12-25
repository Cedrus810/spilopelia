"""Sidecar methods (v0.3 §5.1). A method runs on the method lane, sees every CV sample in seq order and returns the
target parameter set at update boundaries. Its state is plain JSON data (checkpointed by the worker).

Interface:
    on_sample(sample: dict) -> None          every CV_SAMPLE (dict with step, cv, initial, ...; eabf: aux.lambda)
    prepare(step: int) -> dict | None        at update boundaries: full target {global parameter: value}, or None
    on_commit(msg: dict) -> None             COMMITTED notices from the MD
    state() -> dict / load(state: dict)      checkpoint data
Optional: summary(target) -> dict (what the results log keeps instead of a large target), new_hills (MetaD: hills
deposited since the worker last collected them, [step, time, centre, height, walker]; OPES: one dict per deposited
kernel; PBMetaD: one dict per deposited hill with its family; logged to hills.jsonl).
Worker (R5 / R2: the molink worker, molink.runtime.worker): methods with extra logs declare log_names and hand the
records out through new_log_records() (_logs.HillsLog / RecordsLog); run-aborting errors inherit
molink.runtime.interfaces.MethodError with their own code (CVOutsideGridError: CV_OUTSIDE_GRID).
"""
from .eabf import EABFMethod
from .string_method import StringMethod
from .metad import MetaDMethod
from .opes import OPESMethod
from .opes_explore import OPESExploreMethod
from .pbmetad import PBMetaDMethod
from .ves import VESMethod
from .opes_expanded import OPESExpandedMethod
from .composite import CompositeMethod
from .lowrank_opes import LowRankOPESMethod
from .opes_kernels import KernelOPESMethod
from .probe import ProbeMethod
from .schedule import ScheduleMethod
from .abmd import ABMDMethod
from .eds import EDSMethod
from .maxent import MaxEntMethod
from .statistics import SampleStatistics

METHODS = {"schedule": ScheduleMethod, "probe": ProbeMethod, "metad": MetaDMethod, "opes": OPESMethod, "opes_explore": OPESExploreMethod, "pbmetad": PBMetaDMethod, "ves": VESMethod, "opes_expanded": OPESExpandedMethod, "eabf": EABFMethod, "string": StringMethod, "composite": CompositeMethod, "lowrank_opes": LowRankOPESMethod, "opes_kernels": KernelOPESMethod, "abmd": ABMDMethod, "eds": EDSMethod, "maxent": MaxEntMethod}  # probe: protocol tests only


WORKER_KEYS = ("cv_names", "cv_periods")  # generic keys of the molink worker config (sidecar.process.WorkerConfig)


def make_method(name: str, config, options: dict):
    """Method factory; also the molink worker's `sidecar.method_factory` entry point
    ("om_sampling.sidecar.methods:make_method", R5 / R2): there `config` is the worker's plain YAML dict (the openmm-ES
    Config dumped by sidecar.process.WorkerConfig, plus the generic keys cv_names / cv_periods, which are dropped
    here); it is parsed back into a Config, so the methods see the same object as before."""
    if name not in METHODS:
        raise ValueError(f"unknown sidecar method {name!r}; known: {sorted(METHODS)}")
    if isinstance(config, dict):
        from ...spec.config import config_from_dict
        config = config_from_dict({k: v for k, v in config.items() if k not in WORKER_KEYS})
    return METHODS[name](config, options)


__all__ = ["METHODS", "make_method", "ScheduleMethod", "ABMDMethod", "EDSMethod", "MaxEntMethod", "ProbeMethod", "MetaDMethod", "OPESMethod", "OPESExploreMethod", "PBMetaDMethod", "VESMethod", "OPESExpandedMethod", "CompositeMethod", "LowRankOPESMethod", "KernelOPESMethod", "EABFMethod", "StringMethod", "SampleStatistics"]
