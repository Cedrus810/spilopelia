"""Sidecar methods (v0.3 §5.1). A method runs on the method lane, sees every CV sample in seq order and returns the
target parameter set at update boundaries. Its state is plain JSON data (checkpointed by the worker).

Interface:
    on_sample(sample: dict) -> None          every CV_SAMPLE (dict with step, cv, initial, ...; eabf: aux.lambda)
    prepare(step: int) -> dict | None        at update boundaries: full target {global parameter: value}, or None
    on_commit(msg: dict) -> None             COMMITTED notices from the MD
    state() -> dict / load(state: dict)      checkpoint data
Optional: summary(target) -> dict (what the results log keeps instead of a large target), new_hills (MetaD: hills
deposited since the worker last collected them, [step, time, centre, height, walker]; OPES: one dict per deposited
kernel; logged to hills.jsonl).
"""
from .eabf import EABFMethod
from .string_method import StringMethod
from .metad import MetaDMethod
from .opes import OPESMethod
from .probe import ProbeMethod
from .schedule import ScheduleMethod
from .statistics import SampleStatistics

METHODS = {"schedule": ScheduleMethod, "probe": ProbeMethod, "metad": MetaDMethod, "opes": OPESMethod, "eabf": EABFMethod, "string": StringMethod}  # probe: protocol tests only


def make_method(name: str, config, options: dict):
    if name not in METHODS:
        raise ValueError(f"unknown sidecar method {name!r}; known: {sorted(METHODS)}")
    return METHODS[name](config, options)


__all__ = ["METHODS", "make_method", "ScheduleMethod", "ProbeMethod", "MetaDMethod", "OPESMethod", "EABFMethod", "StringMethod", "SampleStatistics"]
