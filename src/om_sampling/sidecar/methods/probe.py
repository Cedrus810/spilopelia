"""Diagnostic method for protocol tests: its target depends on the samples and on its own state, so a RESULT computed
from the wrong sample, a sample processed twice or skipped, or a state that was not restored, all change the output.

Target at update boundary b (CV_SAMPLE at b with update = true):
    probe_<cv>  = the CV value of the sample at b
    probe_count = number of samples seen so far (including b)
    probe_sum   = running sum of the first CV over those samples
Not a sampling method; its parameter names are not OpenMM global parameters.
"""
from __future__ import annotations


class ProbeMethod:
    def __init__(self, config, options: dict):
        self.cv_names = [c.name for c in config.cvs]
        self.count, self.total, self.last = 0, 0.0, None

    def on_sample(self, sample: dict) -> None:
        self.count += 1
        self.total += float(sample["cv"][0])
        self.last = (sample["step"], [float(x) for x in sample["cv"]])

    def prepare(self, step: int) -> dict:
        if self.last is None or self.last[0] != step:
            raise RuntimeError(f"probe: prepare({step}) but the last sample is {self.last}")
        out = {f"probe_{n}": v for n, v in zip(self.cv_names, self.last[1])}
        out.update(probe_count=float(self.count), probe_sum=self.total)
        return out

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"count": self.count, "total": self.total, "last": self.last}

    def load(self, state: dict) -> None:
        self.count, self.total = state["count"], state["total"]
        self.last = None if state["last"] is None else (state["last"][0], list(state["last"][1]))
