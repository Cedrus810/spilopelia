"""Time-scheduled restraint parameters computed in the Sidecar (Phase 2: "a versioned static / scheduled bias update").

The target at update boundary b is the union of every bias's `update_schedule` evaluated at b (BiasSpec.scheduled_values,
the same code the local Phase 1 SegmentRunner uses), so strict mode reproduces the local run exactly.
"""
from __future__ import annotations


class ScheduleMethod:
    def __init__(self, config, options: dict):
        self.biases = [b for b in config.biases if b.update_schedule]

    def on_sample(self, sample: dict) -> None:
        pass

    def prepare(self, step: int) -> dict | None:
        if not self.biases:
            return None
        out = {}
        for b in self.biases:
            out.update(b.scheduled_values(step))
        return out

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {}

    def load(self, state: dict) -> None:
        pass
