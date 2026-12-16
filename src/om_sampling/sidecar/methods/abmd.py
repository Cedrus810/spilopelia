"""Sidecar method "abmd" (2026-12-16, TODOLIST 1215 H17): keeps rhomin of every abmd bias (spec/bias.py abmd).

rho = diff(s, at)^2 of each boundary sample (the bias's current "at": its spec value; abmd takes no schedule);
rhomin = min over the samples seen, the initial sample of a fresh run included (PLUMED ABMD starts from the first
value). prepare(step) -> {"<bias>_rhomin_<cv>": rhomin} for every CV that has a sample. State: the rhomin dict (JSON),
so a resume continues the ratchet exactly.
"""
from __future__ import annotations

from ...cv.reference import periodic_diff


class ABMDMethod:
    def __init__(self, config, options: dict):
        self.biases = [b for b in config.biases if b.kind == "abmd"]
        if not self.biases:
            raise ValueError("sidecar method abmd needs at least one bias of kind 'abmd'")
        names = [c.name for c in config.cvs]
        period = {c.name: c.period for c in config.cvs}
        self.rows = [(b.global_name("rhomin", cv), names.index(cv), b.parameters["at"][i], period[cv])
                     for b in self.biases for i, cv in enumerate(b.cvs)]
        self.rhomin: dict = {}

    def on_sample(self, sample: dict) -> None:
        s = sample["cv"]
        for g, i, at, per in self.rows:
            rho = periodic_diff(float(s[i]), at, per) ** 2
            if g not in self.rhomin or rho < self.rhomin[g]:
                self.rhomin[g] = rho

    def prepare(self, step: int) -> dict | None:
        return dict(self.rhomin) if self.rhomin else None

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"rhomin": dict(self.rhomin)}

    def load(self, state: dict) -> None:
        self.rhomin = {k: float(v) for k, v in state.get("rhomin", {}).items()}
