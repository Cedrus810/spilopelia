"""Running CV sample statistics (analysis lane). Plain float64, updated in seq order, so a rollback + replay gives
bitwise the same numbers.

Per CV: count, min, max, mean and M2 (Welford). Periodic CVs (torsions) additionally keep sum cos / sum sin; their
circular mean is atan2(sum sin, sum cos) and the mean resultant length R = |sum e^{is}| / n. The linear mean of a
periodic CV is kept for completeness but is meaningless near the branch cut.
"""
from __future__ import annotations

import math


class SampleStatistics:
    def __init__(self, cv_names: list, periods: list):
        self.cv_names, self.periods = list(cv_names), [float(p) for p in periods]
        self.reset()

    def reset(self) -> None:
        n = len(self.cv_names)
        self.count = 0
        self.first_step = self.last_step = None
        self.mean, self.m2 = [0.0] * n, [0.0] * n
        self.vmin, self.vmax = [math.inf] * n, [-math.inf] * n
        self.sum_cos, self.sum_sin = [0.0] * n, [0.0] * n

    def add(self, step: int, cv: list) -> None:
        if len(cv) != len(self.cv_names):
            raise ValueError(f"sample has {len(cv)} CVs, expected {len(self.cv_names)}")
        self.count += 1
        if self.first_step is None:
            self.first_step = step
        self.last_step = step
        for i, x in enumerate(cv):
            x = float(x)
            d = x - self.mean[i]
            self.mean[i] += d / self.count
            self.m2[i] += d * (x - self.mean[i])
            self.vmin[i], self.vmax[i] = min(self.vmin[i], x), max(self.vmax[i], x)
            if self.periods[i]:
                w = 2 * math.pi / self.periods[i]
                self.sum_cos[i] += math.cos(w * x)
                self.sum_sin[i] += math.sin(w * x)

    def summary(self) -> dict:
        out = {"count": self.count, "first_step": self.first_step, "last_step": self.last_step, "cvs": {}}
        for i, name in enumerate(self.cv_names):
            d = {"mean": self.mean[i], "var": self.m2[i] / (self.count - 1) if self.count > 1 else None,
                 "min": self.vmin[i] if self.count else None, "max": self.vmax[i] if self.count else None}
            if self.periods[i] and self.count:
                w = 2 * math.pi / self.periods[i]
                d["circular_mean"] = math.atan2(self.sum_sin[i], self.sum_cos[i]) / w
                d["resultant_length"] = math.hypot(self.sum_sin[i], self.sum_cos[i]) / self.count
            out["cvs"][name] = d
        return out

    def state(self) -> dict:
        inf = lambda v: [None if math.isinf(x) else x for x in v]  # JSON has no inf
        return {"cv_names": self.cv_names, "count": self.count, "first_step": self.first_step,
                "last_step": self.last_step, "mean": self.mean, "m2": self.m2, "min": inf(self.vmin),
                "max": inf(self.vmax), "sum_cos": self.sum_cos, "sum_sin": self.sum_sin}

    def load(self, s: dict) -> None:
        if s["cv_names"] != self.cv_names:
            raise ValueError(f"statistics state is for CVs {s['cv_names']}, not {self.cv_names}")
        self.count, self.first_step, self.last_step = s["count"], s["first_step"], s["last_step"]
        self.mean, self.m2 = list(s["mean"]), list(s["m2"])
        self.vmin = [math.inf if x is None else x for x in s["min"]]
        self.vmax = [-math.inf if x is None else x for x in s["max"]]
        self.sum_cos, self.sum_sin = list(s["sum_cos"]), list(s["sum_sin"])
