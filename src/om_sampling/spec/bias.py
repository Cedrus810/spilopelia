"""Bias specification: plain data (v0.3 §3 `BiasSpec(kind, cv_names, parameters, update_schedule)`).

Kinds and energies (PLUMED semantics; d = diff(s, at), wrapped for periodic CVs):
  harmonic    0.5 * kappa * d^2                                   (RESTRAINT, SLOPE=0)
  upper_wall  kappa * ((d + offset) / eps)^exp   if (d + offset) > 0   (UPPER_WALLS)
  lower_wall  kappa * (-(d - offset) / eps)^exp  if (d - offset) < 0   (LOWER_WALLS)
Each term acts on one CV; a bias with several CVs is the sum of its per-CV terms.

kappa and at are OpenMM global parameters named "<bias>_<kappa|at>_<cv>"; they can be changed between step segments
(Context.setParameter), which is how umbrella windows and time-dependent restraints are driven. exp/eps/offset are
constants of the TorchScript module.

update_schedule: knots [{"step": int, "kappa": [...], "at": [...]}, ...] (either key optional per knot). The value at a
step is the linear interpolation between knots (held constant before the first and after the last knot), as in PLUMED
MOVINGRESTRAINT. It is applied at step-segment boundaries: the value at boundary step b governs steps (b, b + n].
With segment length n = 1 this is MOVINGRESTRAINT; with n > 1 it is its piecewise-constant version.

metad (Phase 3, path B, PLUMED METAD with GRID_*; semantics in sidecar/methods/metad.py, timing in
docs/physics_contract.md §5). Parameters:
  sigma [per CV], height (kJ/mol), pace (steps; must equal segment_steps * update_stride of the run),
  biasfactor (optional: well-tempered), temperature (K; required with biasfactor),
  grid_min / grid_max [per CV; "-pi" / "pi" accepted], grid_bin [per CV].
It has no global parameters and no update_schedule: its state (the hills) lives in the Sidecar and reaches the MD as a
tabulated function of a CustomCVForce.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .cv import NAME_RE

STATIC_KINDS = ("harmonic", "upper_wall", "lower_wall")   # path A: one TorchForce, global parameters
METAD_KINDS = ("metad",)                                   # path B: CustomCVForce + table, state in the Sidecar
BIAS_KINDS = STATIC_KINDS + METAD_KINDS
METAD_PER_CV = ("sigma", "grid_min", "grid_max", "grid_bin")
METAD_SCALARS = ("height", "pace", "biasfactor", "temperature")
GLOBAL_PARAMETERS = ("kappa", "at")
WALL_CONSTANTS = {"exp": 2.0, "eps": 1.0, "offset": 0.0}


@dataclass(frozen=True)
class BiasSpec:
    name: str
    kind: str
    cvs: tuple
    parameters: dict = field(default_factory=dict)
    update_schedule: tuple = ()

    def __post_init__(self):
        if not NAME_RE.match(self.name):
            raise ValueError(f"bias name {self.name!r}: letters and digits only, starting with a letter")
        if self.kind not in BIAS_KINDS:
            raise ValueError(f"bias {self.name}: kind {self.kind!r} not in {BIAS_KINDS}")
        cvs = (self.cvs,) if isinstance(self.cvs, str) else tuple(self.cvs)
        object.__setattr__(self, "cvs", cvs)
        n = len(cvs)
        if n == 0 or len(set(cvs)) != n:
            raise ValueError(f"bias {self.name}: cvs must be non-empty and unique")
        if self.kind in METAD_KINDS:
            self._init_metad(n)
            return
        p = dict(self.parameters)
        allowed = set(GLOBAL_PARAMETERS) | (set(WALL_CONSTANTS) if self.kind != "harmonic" else set())
        if set(p) - allowed:
            raise ValueError(f"bias {self.name}: unknown parameters {sorted(set(p) - allowed)}")
        for k in GLOBAL_PARAMETERS:
            if k not in p:
                raise ValueError(f"bias {self.name}: missing {k}")
        if self.kind != "harmonic":
            for k, v in WALL_CONSTANTS.items():
                p.setdefault(k, [v] * n)
        for k in list(p):
            v = p[k]
            v = [v] * n if isinstance(v, (int, float)) else list(v)
            if len(v) != n:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for {n} cvs")
            p[k] = tuple(float(x) for x in v)
        if self.kind != "harmonic" and any(e <= 0 for e in p["eps"]):
            raise ValueError(f"bias {self.name}: eps must be > 0")
        object.__setattr__(self, "parameters", p)
        knots = []
        for kn in self.update_schedule:
            kn = dict(kn)
            if "step" not in kn or set(kn) - {"step", *GLOBAL_PARAMETERS}:
                raise ValueError(f"bias {self.name}: schedule knot needs 'step' and only {GLOBAL_PARAMETERS}: {kn}")
            out = {"step": int(kn["step"])}
            for k in GLOBAL_PARAMETERS:
                if k in kn:
                    v = [kn[k]] * n if isinstance(kn[k], (int, float)) else list(kn[k])
                    if len(v) != n:
                        raise ValueError(f"bias {self.name}: knot {k} has {len(v)} values for {n} cvs")
                    out[k] = tuple(float(x) for x in v)
            knots.append(out)
        steps = [k["step"] for k in knots]
        if steps != sorted(steps) or len(set(steps)) != len(steps):
            raise ValueError(f"bias {self.name}: schedule steps must be strictly increasing")
        object.__setattr__(self, "update_schedule", tuple(knots))

    def _init_metad(self, n: int) -> None:
        p = dict(self.parameters)
        if self.update_schedule:
            raise ValueError(f"bias {self.name}: metad takes no update_schedule")
        unknown = set(p) - set(METAD_PER_CV) - set(METAD_SCALARS)
        if unknown:
            raise ValueError(f"bias {self.name}: unknown metad parameters {sorted(unknown)}")
        missing = [k for k in METAD_PER_CV + ("height", "pace") if k not in p]
        if missing:
            raise ValueError(f"bias {self.name}: metad needs {missing}")
        out = {}
        for k in METAD_PER_CV:
            v = p[k]
            v = [v] * n if isinstance(v, (int, float, str)) else list(v)
            if len(v) != n:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for {n} cvs")
            if k == "grid_bin" and any(float(x) != int(float(x)) for x in v):
                raise ValueError(f"bias {self.name}: grid_bin must be integers, got {v}")
            out[k] = tuple(int(float(x)) for x in v) if k == "grid_bin" else tuple(_number(x) for x in v)
        out["height"] = float(p["height"])
        out["pace"] = int(p["pace"])
        if "biasfactor" in p and p["biasfactor"] is not None:
            out["biasfactor"] = float(p["biasfactor"])
            if out["biasfactor"] < 1.0:
                raise ValueError(f"bias {self.name}: biasfactor must be >= 1")
            if "temperature" not in p:
                raise ValueError(f"bias {self.name}: well-tempered metad needs temperature")
        if "temperature" in p:
            out["temperature"] = float(p["temperature"])
        if any(s <= 0 for s in out["sigma"]) or out["height"] <= 0 or out["pace"] < 1:
            raise ValueError(f"bias {self.name}: sigma, height and pace must be > 0")
        if any(b < 1 for b in out["grid_bin"]) or any(hi <= lo for lo, hi in zip(out["grid_min"], out["grid_max"])):
            raise ValueError(f"bias {self.name}: grid_bin >= 1 and grid_max > grid_min required")
        if not 1 <= n <= 3:
            raise ValueError(f"bias {self.name}: metad tables have 1-3 dimensions (Continuous{{1,2,3}}DFunction)")
        object.__setattr__(self, "parameters", out)

    def global_name(self, param: str, cv: str) -> str:
        return f"{self.name}_{param}_{cv}"

    def global_parameters(self) -> dict:
        """{global name: initial value} for kappa and at of every CV, in a fixed order ({} for metad)."""
        if self.kind in METAD_KINDS:
            return {}
        return {self.global_name(k, cv): self.parameters[k][i] for k in GLOBAL_PARAMETERS for i, cv in enumerate(self.cvs)}

    def scheduled_values(self, step: int) -> dict:
        """{global name: value at `step`} for the parameters the schedule drives; {} without a schedule."""
        out = {}
        for k in GLOBAL_PARAMETERS:
            knots = [kn for kn in self.update_schedule if k in kn]
            if not knots:
                continue
            if step <= knots[0]["step"]:
                vals = knots[0][k]
            elif step >= knots[-1]["step"]:
                vals = knots[-1][k]
            else:
                j = next(j for j in range(1, len(knots)) if knots[j]["step"] >= step)
                a, b = knots[j - 1], knots[j]
                w = (step - a["step"]) / (b["step"] - a["step"])
                vals = tuple(x + w * (y - x) for x, y in zip(a[k], b[k]))
            for i, cv in enumerate(self.cvs):
                out[self.global_name(k, cv)] = vals[i]
        return out

    def with_parameters(self, **values) -> "BiasSpec":
        """Copy with some parameters replaced (e.g. at=[...] for an umbrella window)."""
        p = {k: list(v) for k, v in self.parameters.items()}
        p.update(values)
        return BiasSpec(self.name, self.kind, self.cvs, p, self.update_schedule)

    def to_dict(self) -> dict:
        d = {"name": self.name, "kind": self.kind, "cvs": list(self.cvs)}
        d.update({k: list(v) if isinstance(v, tuple) else v for k, v in self.parameters.items()})
        if self.update_schedule:
            d["update_schedule"] = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in kn.items()} for kn in self.update_schedule]
        return d


def _number(x) -> float:
    """float, or "pi" / "-pi" (PLUMED-style grid bounds for periodic CVs)."""
    if isinstance(x, str):
        t = x.strip().lower()
        if t in ("pi", "+pi", "-pi"):
            return -math.pi if t.startswith("-") else math.pi
        return float(t)
    return float(x)


def umbrella_windows(bias: BiasSpec, centers: dict) -> list:
    """Cartesian product of per-CV window centers -> list of BiasSpec copies with `at` set.

    centers: {cv name: [c0, c1, ...]} for every CV of the (harmonic) bias. Windows are separate simulations; WHAM/MBAR
    over them is done offline (v0.3 §7.2).
    """
    import itertools
    if bias.kind != "harmonic":
        raise ValueError("umbrella windows need a harmonic bias")
    if set(centers) != set(bias.cvs):
        raise ValueError(f"centers must be given for exactly {bias.cvs}")
    return [bias.with_parameters(at=list(c)) for c in itertools.product(*(centers[cv] for cv in bias.cvs))]
