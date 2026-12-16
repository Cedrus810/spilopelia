"""Sidecar method "maxent": maximum-entropy restraints (Cesari, Gil-Ley & Bussi, J. Chem. Theory Comput. 12, 6192
(2016); PLUMED MAXENT, bias/MaxEnt.cpp); 2026-12-16, TODOLIST 1215 H113.

PLUMED's bias is V = kT sum_i l_i s_i with Lagrange multipliers l_i learned on the fly. Here it acts through one
`linear` bias of the config (spec/bias.py: E = kappa * diff(s, at)): kappa_i = kT conv(l_i), the same forces (the
energies differ by the constant kappa_i at_i). Options in the sidecar block:
    maxent: {bias: <linear bias name>, kappa: [...] (learning rates, PLUMED KAPPA), tau: [...] (ps, PLUMED TAU),
             type: EQUAL | INEQUAL> | INEQUAL< (default EQUAL), error_type: GAUSSIAN | LAPLACE (optional, with
             sigma, and alpha for LAPLACE; PLUMED ERROR_TYPE / SIGMA / ALPHA), tstart / tend (ps, PLUMED TSTART /
             TEND: average the multipliers over [tstart, tend] and keep the average afterwards; default off),
             temperature (K, default run.temperature_K)}
kappa / tau take one value or one per CV of the bias. The bias's targets are its "at" (PLUMED AT); its initial kappa
gives l_i(0) = kappa_i / kT (PLUMED starts at 0: use kappa 0 for that). On every sample (PLUMED PACE = the sample
spacing x update_stride; the initial sample at step 0 included) in order, as MaxEnt::update_lambda: x_i = s_i + err(l_i) - at_i, err = -conv(l) sigma^2 (GAUSSIAN) or
-conv(l) sigma^2 / (1 - conv(l)^2 sigma^2 / (alpha + 1)) (LAPLACE), l_i += kappa_i / (1 + t / tau_i) x_i (PLUMED's
LAPLACE range clamp never acts, see _clamp), the [tstart, tend] average, and the work sum (conv(l_new) - conv(l_old)) s_i. conv: EQUAL l; INEQUAL> 0 if
l > 0 else l; INEQUAL< 0 if l < 0 else l. prepare(step) -> {"<bias>_kappa_<cv>": kT conv(l_i)}. Not done: REWEIGHT,
multiple replicas (LEARN_REPLICA / APPLY_WEIGHTS / NO_BROADCAST). summary: the multipliers and the work. State (JSON):
multipliers, averages, counters, work.
"""
from __future__ import annotations

import math

KB = 0.0083144626


class MaxEntMethod:
    TYPES = ("EQUAL", "INEQUAL>", "INEQUAL<")
    ERRORS = ("GAUSSIAN", "LAPLACE")

    def __init__(self, config, options: dict):
        o = dict(options.get("maxent") or {})
        unknown = set(o) - {"bias", "kappa", "tau", "type", "error_type", "sigma", "alpha", "tstart", "tend",
                            "temperature"}
        if unknown:
            raise ValueError(f"sidecar maxent: unknown keys {sorted(unknown)}")
        byname = {b.name: b for b in config.biases}
        b = byname.get(o.get("bias"))
        if b is None or b.kind != "linear" or b.update_schedule:
            raise ValueError(f"sidecar maxent.bias must name a linear bias of the config without update_schedule, "
                             f"got {o.get('bias')!r}")
        self.bias = b
        n = len(b.cvs)

        def per_cv(key):
            v = o.get(key)
            if v is None:
                raise ValueError(f"sidecar maxent.{key} is required (one value or one per CV)")
            v = [float(v)] * n if isinstance(v, (int, float)) else [float(x) for x in v]
            if len(v) != n or not all(math.isfinite(x) and x > 0 for x in v):
                raise ValueError(f"sidecar maxent.{key}: finite > 0, one value or one per CV ({n})")
            return v
        self.kappa, self.tau = per_cv("kappa"), per_cv("tau")
        self.type = str(o.get("type", "EQUAL")).upper()
        if self.type not in self.TYPES:
            raise ValueError(f"sidecar maxent.type must be one of {self.TYPES}")
        self.err = o.get("error_type")
        self.sigma = float(o.get("sigma", 0.0))
        self.alpha = float(o.get("alpha", 1.0))
        if self.err is not None:
            self.err = str(self.err).upper()
            if self.err not in self.ERRORS or not (self.sigma > 0):
                raise ValueError(f"sidecar maxent.error_type one of {self.ERRORS} with sigma > 0")
        self.tstart = float(o.get("tstart", -1.0))
        self.tend = float(o.get("tend", -1.0))
        t = o.get("temperature", (config.extra.get("run") or {}).get("temperature_K"))
        if t is None:
            raise ValueError("sidecar maxent: temperature or run.temperature_K is needed (kT)")
        self.kt = KB * float(t)
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]
        self.at = [float(v) for v in b.parameters["at"]]
        self.gnames = [b.global_name("kappa", cv) for cv in b.cvs]
        lam0 = [float(v) / self.kt for v in b.parameters["kappa"]]
        self.lam = list(lam0)
        self.old = [self.conv(v) for v in lam0]
        self.avg = [0.0] * n
        self.avg_done = [False] * n
        self.avg_counter = 0
        self.work = [0.0] * n

    def conv(self, l: float) -> float:
        if self.type == "INEQUAL>":
            return 0.0 if l > 0.0 else l
        if self.type == "INEQUAL<":
            return 0.0 if l < 0.0 else l
        return l

    def _error(self, l: float) -> float:
        l2, s2 = self.conv(l), self.sigma ** 2
        if self.err == "GAUSSIAN":
            return -l2 * s2
        if self.err == "LAPLACE":
            return -l2 * s2 / (1.0 - l2 * l2 * s2 / (self.alpha + 1))
        return 0.0

    @staticmethod
    def _clamp(l: float) -> float:
        # PLUMED check_lambda_boundaries (MaxEnt.cpp) compares convert_lambda(error_type, l), and convert_lambda returns 0
        # for a type string that is not EQUAL / INEQUAL: the LAPLACE range clamp never acts. Reproduced (no clamp).
        return l

    def on_sample(self, sample: dict) -> None:
        # PLUMED MaxEnt::update runs at every step % PACE == 0, step 0 included (no first-step skip, unlike METAD):
        # every sample with update set, the initial one too
        if not sample.get("update", True):
            return
        t = float(sample["sim_time_ps"])
        s = sample["cv"]
        for i, j in enumerate(self.idx):
            x = float(s[j]) + self._error(self.lam[i]) - self.at[i]
            rate = self.kappa[i] / (1.0 + t / self.tau[i])
            self.lam[i] += rate * x
            self.lam[i] = self._clamp(self.lam[i])
            if self.tstart <= t <= self.tend and not self.avg_done[i]:
                self.avg[i] += self.conv(self.lam[i])
            if t >= self.tend and self.tend >= 0:
                if not self.avg_done[i]:
                    self.avg[i] /= self.avg_counter
                    self.avg_done[i] = True
                self.lam[i] = self.avg[i]
            self.work[i] += (self.conv(self.lam[i]) - self.old[i]) * float(s[j])
            self.old[i] = self.conv(self.lam[i])
        if self.tstart <= t <= self.tend:
            self.avg_counter += 1

    def prepare(self, step: int) -> dict | None:
        return {g: self.kt * self.conv(l) for g, l in zip(self.gnames, self.lam)}

    def on_commit(self, msg: dict) -> None:
        pass

    def summary(self, target: dict) -> dict:
        return {"lambda": [self.conv(l) for l in self.lam], "work": sum(self.work)}

    def state(self) -> dict:
        return {"maxent": {"lam": self.lam, "old": self.old, "avg": self.avg, "avg_done": self.avg_done,
                           "avg_counter": self.avg_counter, "work": self.work}}

    def load(self, state: dict) -> None:
        m = state.get("maxent")
        if m:
            self.lam, self.old, self.avg = [float(v) for v in m["lam"]], [float(v) for v in m["old"]], \
                [float(v) for v in m["avg"]]
            self.avg_done, self.avg_counter = [bool(v) for v in m["avg_done"]], int(m["avg_counter"])
            self.work = [float(v) for v in m["work"]]
