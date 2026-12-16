"""Sidecar method "eds": experiment-directed simulation (White & Voth, J. Chem. Theory Comput. 10, 3023 (2014); PLUMED
EDS, default gradient-descent form); 2026-12-16, TODOLIST 1215 H34.

Adapts the coupling (the "kappa" global parameter) of every CV of one `linear` bias (spec/bias.py: E = kappa * diff(s,
at)) so that <s> reaches the bias's "at" (PLUMED CENTER; the linear bias's own kappa is the starting coupling, PLUMED
INIT). Options in the sidecar block: `eds: {bias: <linear bias name>, period: <samples>, range: 25.0 (in kT, PLUMED
RANGE), scale: [...] (per CV, PLUMED BIAS_SCALE; default: the centres, which must then be non-zero)}`; kT from
run.temperature_K. Cycle per CV, as PLUMED EDS::update: collect `period` boundary samples (Welford mean m and sum of
squared deviations ssd), then
    g = 2 (m - at) ssd / max(1, n - 1) / kT / scale,  clipped to |g| <= range kT,
    G += g^2,  set += g range kT / sqrt(G)                                   (AdaGrad, White & Voth eq. 5)
and ramp the coupling linearly from its current value to `set` over the next `period` samples (rate (set - current) /
period; the ramp ends when within one rate step), statistics paused; then collect again. prepare(step) ->
{"<bias>_kappa_<cv>": current coupling}. Not done (PLUMED options): COVAR / LM, MULTI_PROP, VIRIAL, LOGWEIGHTS.
State (JSON): every per-CV counter, so a resume continues the same cycle.
"""
from __future__ import annotations

import math

from ...cv.reference import periodic_diff

KB = 0.0083144626


class EDSMethod:
    def __init__(self, config, options: dict):
        o = dict(options.get("eds") or {})
        unknown = set(o) - {"bias", "period", "range", "scale"}
        if unknown:
            raise ValueError(f"sidecar eds: unknown keys {sorted(unknown)}")
        byname = {b.name: b for b in config.biases}
        b = byname.get(o.get("bias"))
        if b is None or b.kind != "linear":
            raise ValueError(f"sidecar eds.bias must name a linear bias of the config, got {o.get('bias')!r}")
        if b.update_schedule:
            raise ValueError(f"sidecar eds: bias {b.name} has an update_schedule")
        self.period = int(o.get("period", 0))
        if self.period < 2:
            raise ValueError("sidecar eds.period must be >= 2 samples")
        t = (config.extra.get("run") or {}).get("temperature_K")
        if t is None:
            raise ValueError("sidecar eds: run.temperature_K is needed (kT)")
        self.kt = KB * float(t)
        self.range = float(o.get("range", 25.0)) * self.kt
        if not (math.isfinite(self.range) and self.range > 0):
            raise ValueError("sidecar eds.range must be finite and > 0")
        at = [float(v) for v in b.parameters["at"]]
        scale = o.get("scale")
        if scale is None:
            if any(a == 0 for a in at):
                raise ValueError("sidecar eds: a centre (the bias's at) is 0, so the default scale would divide by "
                                 "0; give eds.scale")
            scale = at
        scale = [float(v) for v in (scale if isinstance(scale, (list, tuple)) else [scale])]
        if len(scale) != len(b.cvs) or any(v == 0 or not math.isfinite(v) for v in scale):
            raise ValueError(f"sidecar eds.scale: one finite non-zero value per CV ({len(b.cvs)})")
        names = [c.name for c in config.cvs]
        period = {c.name: c.period for c in config.cvs}
        self.rows = [(b.global_name("kappa", cv), names.index(cv), at[i], period[cv], scale[i])
                     for i, cv in enumerate(b.cvs)]
        k0 = [float(v) for v in b.parameters["kappa"]]
        self.st = {g: {"n": 0, "mean": 0.0, "ssd": 0.0, "accum": 0.0, "set": k0[i], "current": k0[i], "rate": 0.0,
                       "ramp": False, "updates": 0} for i, (g, *_r) in enumerate(self.rows)}

    def on_sample(self, sample: dict) -> None:
        s = sample["cv"]
        for g, i, at, per, scale in self.rows:
            q = self.st[g]
            if q["ramp"]:
                if q["rate"] == 0 or (q["current"] - q["set"]) ** 2 < q["rate"] ** 2:
                    q["ramp"] = False
                    q.update(n=0, mean=0.0, ssd=0.0)
                else:
                    q["current"] += q["rate"]
                    continue
            d = periodic_diff(float(s[i]), at, per)               # statistics of s - at (periodic-safe)
            q["n"] += 1
            delta = d - q["mean"]
            q["mean"] += delta / q["n"]
            q["ssd"] += delta * (d - q["mean"])
            if q["n"] == self.period:
                gr = 2.0 * q["mean"] * q["ssd"] / max(1, q["n"] - 1) / self.kt / scale
                if gr != 0:
                    gr = math.copysign(min(abs(gr), self.range), gr)
                    q["accum"] += gr * gr
                    q["set"] += gr * self.range / math.sqrt(q["accum"])
                q["rate"] = (q["set"] - q["current"]) / self.period
                q["ramp"] = True
                q["updates"] += 1

    def prepare(self, step: int) -> dict | None:
        return {g: q["current"] for g, q in self.st.items()}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"eds": {g: dict(q) for g, q in self.st.items()}}

    def load(self, state: dict) -> None:
        for g, q in state.get("eds", {}).items():
            if g in self.st:
                self.st[g] = {k: (bool(v) if k == "ramp" else int(v) if k in ("n", "updates") else float(v))
                              for k, v in q.items()}
