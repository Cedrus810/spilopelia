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
  grid_min / grid_max [per CV; "-pi" / "pi" accepted], grid_bin [per CV],
  interval [lo, hi] (optional; PLUMED METAD INTERVAL: one non-periodic CV, grid_min <= lo < hi <= grid_max; outside
  [lo, hi] the bias is its value at the nearest limit and its force is 0, hills are still deposited).
A periodic CV needs the grid [-pi, pi]; a non-periodic CV leaving the grid stops the run (as PLUMED), see
docs/physics_contract.md §5.
It has no global parameters and no update_schedule: its state (the hills) lives in the Sidecar and reaches the MD as a
tabulated function of a CustomCVForce.

opes_metad (Phase 4, path B, PLUMED OPES_METAD; semantics in sidecar/methods/opes.py, design docs/design_opes.md, user
decisions P1-P4 2026-10-19). Parameters (PLUMED keyword in lower case):
  sigma [per CV] (fixed initial widths; SIGMA=ADAPTIVE is not supported, P1), barrier (kJ/mol), pace (steps; =
  segment_steps * update_stride), temperature (K, required: PLUMED's kB),
  optional: biasfactor (> 1 or "inf"; default barrier / kT), epsilon, kernel_cutoff, compression_threshold (default 1,
  0 = no compression), sigma_min [per CV], fixed_sigma, no_zed, recursive_merge_off (booleans),
  grid_min / grid_max [per CV], grid_bin [per CV]: the path B table (P3; PLUMED's OPES has no grid). Same table rules
  as metad (periodic CVs need [-pi, pi]; non-periodic: clamp, a readout outside the grid stops the run; no mixing).
Not supported (P2): NLIST, EXCLUDED_REGION, EXTRA_BIAS, CALC_WORK, EXPLORE, several walkers.

opes_expanded (path B, PLUMED OPES_EXPANDED with one ECV_UMBRELLAS_LINE; semantics in sidecar/methods/opes_expanded.py,
design docs/design_opes_expanded.md, EX1-EX6 drafted by Claude with the user's authorisation 2026-11-18). Parameters:
sigma, cv_min / cv_max [per CV], spacing, add_p0, barrier, observation_steps, pace, temperature, grid_min / grid_max /
grid_bin [per CV] (the table; table rules as metad: periodic [-pi, pi], clamp, a readout outside the grid stops).

ves (path B, PLUMED VES_LINEAR_EXPANSION + OPT_AVERAGED_SGD; semantics in sidecar/methods/ves.py, design
docs/design_ves.md, V1-V6 drafted by Claude with the user's authorisation 2026-11-18). Per CV: basis (legendre |
fourier), order, basis_min / basis_max, grid_bin; pace, temperature, stepsize, target (uniform | welltempered with
biasfactor > 1 and targetdist_stride). V = sum a_i f_i(s) committed as a path B table on the basis interval; a CV
outside the interval keeps the boundary value with zero force and does not stop the run (as PLUMED VES).

pbmetad (path B, PLUMED PBMETAD = parallel-bias MetaD; semantics in sidecar/methods/pbmetad.py, runtime PathBPBMetaD,
design docs/design_pbmetad.md, user decisions PB1-PB5 2026-11-18). One one-dimensional MetaD bias per CV, combined by
V = -kT ln[(1/N) sum_i exp(-V_i/kT)]. Parameters: sigma, grid_min, grid_max, grid_bin [per CV]; height (kJ/mol, one
scalar shared by all CVs: one round deposits height in total, split by the softmax); pace (= segment_steps *
update_stride); temperature (K, required: kT enters the combination even without biasfactor); biasfactor (optional,
>= 1: well-tempered with each CV's own V_i). Any number of CVs (PB5), each its own 1-D table, so periodic and
non-periodic CVs may be mixed (N3 does not apply); a periodic CV needs the grid [-pi, pi]. Not supported (PB1-PB3):
ADAPTIVE, TAU, SELECTOR, PF families, INTERVAL, grid-less mode, several walkers.

eabf (Phase 4, design §7.3 ②-a: subsampled extended-variable ABF + CZAR; semantics in sidecar/methods/eabf.py,
runtime PathBEABF, proposal docs/design_abf.md, user decisions A1-A6 2026-10-20; two CVs: docs/design_abf_2d.md, B1-B6
2026-11-03, per-CV lists as in _init_eabf_2d). One or two CVs. Parameters (PLUMED DRR
keyword in lower case): grid_min / grid_max / grid_bin [per CV] (the lambda grid and the CZAR grid; a periodic CV needs
[-pi, pi]), temperature (K), pace (= segment_steps * update_stride; bias commits), optional kappa (default kT /
width^2), tau (ps, default 0.5; mass = kappa tau^2 / (4 pi^2)), fullsamples (default 500, counted in boundary
samples), maxfactor (default 1), lambda_lower_wall / lambda_upper_wall {at, kappa} (non-periodic CV only:
kappa (lambda - at)^2 beyond at, PLUMED LOWER/UPPER_WALLS with EXP 2 on the fictitious variable).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .cv import NAME_RE

STATIC_KINDS = ("harmonic", "upper_wall", "lower_wall")   # path A: one TorchForce, global parameters
METAD_KINDS = ("metad",)                                   # path B: CustomCVForce + table, state in the Sidecar
OPES_KINDS = ("opes_metad",)                               # path B as metad; state (kernels) in the Sidecar
OPES_EXPLORE_KINDS = ("opes_explore",)                     # path B as opes; estimates the target itself (docs/design_opes_explore.md)
PBMETAD_KINDS = ("pbmetad",)                               # path B: N one-dimensional tables + log-sum-exp
OPES_EXPANDED_KINDS = ("opes_expanded",)                   # path B: umbrella-line OPES_EXPANDED (docs/design_opes_expanded.md)
VES_KINDS = ("ves",)                                       # path B: V = sum a_i f_i(s) tabulated (docs/design_ves.md)
TABLE_KINDS = METAD_KINDS + OPES_KINDS + OPES_EXPLORE_KINDS + PBMETAD_KINDS + VES_KINDS + OPES_EXPANDED_KINDS  # biases committed as a path B table
EABF_KINDS = ("eabf",)                                     # path B with an extended variable (PathBEABF)
BIAS_KINDS = STATIC_KINDS + TABLE_KINDS + EABF_KINDS
METAD_PER_CV = ("sigma", "grid_min", "grid_max", "grid_bin")
METAD_SCALARS = ("height", "pace", "biasfactor", "temperature")
METAD_OPTIONAL = ("interval",)
PBMETAD_SCALARS = ("height", "pace", "temperature", "biasfactor")
OPES_EXPANDED_PER_CV = ("cv_min", "cv_max", "grid_min", "grid_max", "grid_bin")
OPES_EXPANDED_SCALARS = ("sigma", "pace", "temperature", "spacing", "add_p0", "barrier", "observation_steps")
VES_PER_CV = ("basis", "order", "basis_min", "basis_max", "grid_bin")
VES_SCALARS = ("pace", "temperature", "stepsize", "target", "biasfactor", "targetdist_stride")
OPES_PER_CV = ("sigma", "grid_min", "grid_max", "grid_bin")
OPES_REQUIRED = ("barrier", "pace", "temperature")
OPES_OPTIONAL = ("biasfactor", "epsilon", "kernel_cutoff", "compression_threshold", "sigma_min")
OPES_FLAGS = ("fixed_sigma", "no_zed", "recursive_merge_off")
OPES_UNSUPPORTED = ("adaptive_sigma_stride", "nlist", "nlist_parameters", "nlist_pace_reset", "excluded_region",
                    "extra_bias", "calc_work", "explore", "walkers_mpi")
OPES_EXPLORE_UNSUPPORTED = ("adaptive_sigma_stride", "nlist", "nlist_parameters", "nlist_pace_reset",
                            "excluded_region", "extra_bias", "calc_work", "walkers_mpi", "fixed_sigma")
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
        if self.kind in OPES_KINDS:
            self._init_opes(n)
            return
        if self.kind in OPES_EXPLORE_KINDS:
            self._init_opes_explore(n)
            return
        if self.kind in PBMETAD_KINDS:
            self._init_pbmetad(n)
            return
        if self.kind in VES_KINDS:
            self._init_ves(n)
            return
        if self.kind in OPES_EXPANDED_KINDS:
            self._init_opes_expanded(n)
            return
        if self.kind in EABF_KINDS:
            self._init_eabf(n)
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
        unknown = set(p) - set(METAD_PER_CV) - set(METAD_SCALARS) - set(METAD_OPTIONAL)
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
        if p.get("interval") is not None:
            iv = p["interval"]
            if isinstance(iv, (int, float, str)) or len(iv) != 2:
                raise ValueError(f"bias {self.name}: interval is [lo, hi], got {iv!r}")
            lo, hi = (_number(x) for x in iv)
            if n != 1:
                raise ValueError(f"bias {self.name}: interval works only for one CV (as PLUMED INTERVAL)")
            if not out["grid_min"][0] <= lo < hi <= out["grid_max"][0]:
                raise ValueError(f"bias {self.name}: interval needs grid_min <= lo < hi <= grid_max, got [{lo}, {hi}] "
                                 f"on the grid [{out['grid_min'][0]}, {out['grid_max'][0]}]")
            out["interval"] = (lo, hi)
        object.__setattr__(self, "parameters", out)

    def _init_opes_expanded(self, n: int) -> None:
        """OPES_EXPANDED + ECV_UMBRELLAS_LINE (docs/design_opes_expanded.md, EX1-EX6 + §7): sigma (one for all CVs and
        umbrellas, CV units), cv_min / cv_max (the umbrella line), spacing (default 1, units of sigma), add_p0, barrier
        (initial-guess clamp only, default none = inf), observation_steps (default 100, in PACE), pace, temperature,
        grid_min / grid_max / grid_bin (the path B table; PLUMED has no grid)."""
        p = dict(self.parameters)
        if self.update_schedule:
            raise ValueError(f"bias {self.name}: opes_expanded takes no update_schedule")
        unknown = set(p) - set(OPES_EXPANDED_PER_CV) - set(OPES_EXPANDED_SCALARS)
        if unknown:
            raise ValueError(f"bias {self.name}: unknown opes_expanded parameters {sorted(unknown)} (not supported: "
                             "multithermal / multibaric / linear / custom ECVs, lower_half_only, umbrella files, "
                             "walkers; docs/design_opes_expanded.md §6)")
        missing = [k for k in OPES_EXPANDED_PER_CV + ("sigma", "pace", "temperature") if k not in p]
        if missing:
            raise ValueError(f"bias {self.name}: opes_expanded needs {missing}")
        if not 1 <= n <= 3:
            raise ValueError(f"bias {self.name}: opes_expanded tables have 1-3 dimensions (Continuous{{1,2,3}}DFunction)")
        out = {}
        for k in OPES_EXPANDED_PER_CV:
            v = p[k]
            v = [v] * n if isinstance(v, (int, float, str)) else list(v)
            if len(v) != n:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for {n} cvs")
            if k == "grid_bin":
                if any(float(x) != int(float(x)) or int(float(x)) < 1 for x in v):
                    raise ValueError(f"bias {self.name}: grid_bin must be integers >= 1, got {v}")
                out[k] = tuple(int(float(x)) for x in v)
            else:
                out[k] = tuple(_number(x) for x in v)
        if any(hi <= lo for lo, hi in zip(out["grid_min"], out["grid_max"])):
            raise ValueError(f"bias {self.name}: grid_max > grid_min required")
        out["sigma"] = float(p["sigma"])
        out["pace"] = int(p["pace"])
        out["temperature"] = float(p["temperature"])
        out["spacing"] = float(p.get("spacing", 1.0))
        out["add_p0"] = bool(p.get("add_p0", False))
        out["barrier"] = None if p.get("barrier") is None else float(p["barrier"])
        out["observation_steps"] = int(p.get("observation_steps", 100))
        if out["sigma"] <= 0 or out["pace"] < 1 or out["temperature"] <= 0 or out["spacing"] <= 0:
            raise ValueError(f"bias {self.name}: sigma, pace, temperature and spacing must be > 0")
        if out["observation_steps"] < 1 or (out["barrier"] is not None and out["barrier"] <= 0):
            raise ValueError(f"bias {self.name}: observation_steps >= 1 and barrier > 0 required")
        object.__setattr__(self, "parameters", out)

    def _init_ves(self, n: int) -> None:
        """VES_LINEAR_EXPANSION + OPT_AVERAGED_SGD (docs/design_ves.md, V1-V6 + §7): per-CV basis (legendre for a
        non-periodic CV, fourier for a periodic one, checked at the runtime against the CV), order, basis interval and
        grid_bin (= PLUMED GRID_BINS, also the path B table grid); pace, temperature, stepsize, target (uniform |
        welltempered; welltempered needs biasfactor > 1 and targetdist_stride >= 1, in coefficient iterations).
        The basis interval is stored as grid_min / grid_max too (the table host reads those)."""
        p = dict(self.parameters)
        if self.update_schedule:
            raise ValueError(f"bias {self.name}: ves takes no update_schedule")
        derived = {k: p.pop(k) for k in ("grid_min", "grid_max") if k in p}   # to_dict round trip of the copies below
        unknown = set(p) - set(VES_PER_CV) - set(VES_SCALARS)
        if unknown:
            raise ValueError(f"bias {self.name}: unknown ves parameters {sorted(unknown)} (not supported: scaled "
                             "basis, full_hessian, bias_cutoff, mask, exp_decaying_aver, other BF_/TD_/OPT_; "
                             "docs/design_ves.md §6)")
        missing = [k for k in VES_PER_CV + ("pace", "temperature", "stepsize") if k not in p]
        if missing:
            raise ValueError(f"bias {self.name}: ves needs {missing}")
        if not 1 <= n <= 3:
            raise ValueError(f"bias {self.name}: ves tables have 1-3 dimensions (Continuous{{1,2,3}}DFunction)")
        out = {}
        for k in VES_PER_CV:
            v = p[k]
            v = [v] * n if isinstance(v, (int, float, str)) else list(v)
            if len(v) != n:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for {n} cvs")
            if k == "basis":
                if any(x not in ("legendre", "fourier") for x in v):
                    raise ValueError(f"bias {self.name}: basis must be legendre or fourier, got {v}")
                out[k] = tuple(v)
            elif k in ("order", "grid_bin"):
                if any(float(x) != int(float(x)) or int(float(x)) < 1 for x in v):
                    raise ValueError(f"bias {self.name}: {k} must be integers >= 1, got {v}")
                out[k] = tuple(int(float(x)) for x in v)
            else:
                out[k] = tuple(_number(x) for x in v)
        if any(hi <= lo for lo, hi in zip(out["basis_min"], out["basis_max"])):
            raise ValueError(f"bias {self.name}: basis_max > basis_min required")
        for k, src in (("grid_min", "basis_min"), ("grid_max", "basis_max")):
            if k in derived:
                v = derived[k]
                v = [v] * n if isinstance(v, (int, float, str)) else list(v)
                if tuple(_number(x) for x in v) != out[src]:
                    raise ValueError(f"bias {self.name}: ves takes no separate {k}; the table grid is the basis "
                                     f"interval ({src})")
        out["grid_min"], out["grid_max"] = out["basis_min"], out["basis_max"]
        out["pace"] = int(p["pace"])
        out["temperature"] = float(p["temperature"])
        out["stepsize"] = float(p["stepsize"])
        out["target"] = str(p.get("target", "uniform"))
        if out["pace"] < 1 or out["temperature"] <= 0 or out["stepsize"] <= 0:
            raise ValueError(f"bias {self.name}: pace, temperature and stepsize must be > 0")
        if out["target"] == "uniform":
            if p.get("biasfactor") is not None or p.get("targetdist_stride") is not None:
                raise ValueError(f"bias {self.name}: biasfactor / targetdist_stride belong to target welltempered")
        elif out["target"] == "welltempered":
            if p.get("biasfactor") is None or float(p["biasfactor"]) <= 1.0:
                raise ValueError(f"bias {self.name}: target welltempered needs biasfactor > 1")
            if p.get("targetdist_stride") is None or int(p["targetdist_stride"]) < 1:
                raise ValueError(f"bias {self.name}: target welltempered needs targetdist_stride >= 1 (coefficient "
                                 "iterations between target updates; PLUMED TARGETDIST_STRIDE)")
            out["biasfactor"] = float(p["biasfactor"])
            out["targetdist_stride"] = int(p["targetdist_stride"])
        else:
            raise ValueError(f"bias {self.name}: target must be uniform or welltempered, got {out['target']!r}")
        object.__setattr__(self, "parameters", out)

    def _init_pbmetad(self, n: int) -> None:
        """PBMETAD (docs/design_pbmetad.md §2.3): per-CV sigma / grid, one shared height, kT always required."""
        p = dict(self.parameters)
        if self.update_schedule:
            raise ValueError(f"bias {self.name}: pbmetad takes no update_schedule")
        unknown = set(p) - set(METAD_PER_CV) - set(PBMETAD_SCALARS)
        if unknown:
            raise ValueError(f"bias {self.name}: unknown pbmetad parameters {sorted(unknown)} (not supported: adaptive "
                             "sigma, tau, selector, pf families, interval; decisions PB1-PB3, 2026-11-18)")
        missing = [k for k in METAD_PER_CV + ("height", "pace", "temperature") if k not in p]
        if missing:
            raise ValueError(f"bias {self.name}: pbmetad needs {missing} (temperature: kT enters the log-sum-exp "
                             "combination even without biasfactor)")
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
        out["temperature"] = float(p["temperature"])
        if p.get("biasfactor") is not None:
            out["biasfactor"] = float(p["biasfactor"])
            if out["biasfactor"] < 1.0:
                raise ValueError(f"bias {self.name}: biasfactor must be >= 1")
        if any(s <= 0 for s in out["sigma"]) or out["height"] <= 0 or out["pace"] < 1 or out["temperature"] <= 0:
            raise ValueError(f"bias {self.name}: sigma, height, pace and temperature must be > 0")
        if any(b < 1 for b in out["grid_bin"]) or any(hi <= lo for lo, hi in zip(out["grid_min"], out["grid_max"])):
            raise ValueError(f"bias {self.name}: grid_bin >= 1 and grid_max > grid_min required")
        object.__setattr__(self, "parameters", out)

    def _init_opes(self, n: int) -> None:
        p = dict(self.parameters)
        if self.update_schedule:
            raise ValueError(f"bias {self.name}: opes_metad takes no update_schedule")
        bad = set(p) & set(OPES_UNSUPPORTED)
        if bad:
            raise ValueError(f"bias {self.name}: opes_metad options {sorted(bad)} are not supported (user decision P2, "
                             "2026-10-19, docs/design_opes.md)")
        unknown = set(p) - set(OPES_PER_CV) - set(OPES_REQUIRED) - set(OPES_OPTIONAL) - set(OPES_FLAGS)
        if unknown:
            raise ValueError(f"bias {self.name}: unknown opes_metad parameters {sorted(unknown)}")
        missing = [k for k in OPES_PER_CV + OPES_REQUIRED if k not in p]
        if missing:
            raise ValueError(f"bias {self.name}: opes_metad needs {missing}")
        sig = p["sigma"]
        sig = [sig] if isinstance(sig, (int, float, str)) else list(sig)
        if any(isinstance(s, str) and s.strip().lower() == "adaptive" for s in sig):
            raise ValueError(f"bias {self.name}: SIGMA=ADAPTIVE is not supported (user decision P1, 2026-10-19): it "
                             "needs per-step CV statistics; give fixed sigma values")
        out = {}
        for k in OPES_PER_CV + ("sigma_min",):
            if k not in p or p[k] is None:
                continue
            v = p[k]
            v = [v] * n if isinstance(v, (int, float, str)) else list(v)
            if len(v) != n:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for {n} cvs")
            if k == "grid_bin" and any(float(x) != int(float(x)) for x in v):
                raise ValueError(f"bias {self.name}: grid_bin must be integers, got {v}")
            out[k] = tuple(int(float(x)) for x in v) if k == "grid_bin" else tuple(_number(x) for x in v)
        out["barrier"] = float(p["barrier"])
        out["pace"] = int(p["pace"])
        out["temperature"] = float(p["temperature"])
        if p.get("biasfactor") is not None:
            bf = p["biasfactor"]
            if isinstance(bf, str) and bf.strip().lower() == "inf":
                out["biasfactor"] = "inf"   # a string: the protocol's JSON refuses non-finite numbers
            else:
                out["biasfactor"] = float(bf)
        for k in ("epsilon", "kernel_cutoff", "compression_threshold"):
            if p.get(k) is not None:
                out[k] = float(p[k])
        for k in OPES_FLAGS:
            if p.get(k) is not None:
                if not isinstance(p[k], bool):
                    raise ValueError(f"bias {self.name}: {k} must be true or false, got {p[k]!r}")
                if p[k]:
                    out[k] = True
        if any(s <= 0 for s in out["sigma"]) or out["pace"] < 1 or out["barrier"] < 0 or out["temperature"] <= 0:
            raise ValueError(f"bias {self.name}: sigma, pace, temperature must be > 0 and barrier >= 0")
        if "sigma_min" in out and any(m > s for m, s in zip(out["sigma_min"], out["sigma"])):
            raise ValueError(f"bias {self.name}: sigma_min must not exceed sigma (as PLUMED)")
        if any(b < 1 for b in out["grid_bin"]) or any(hi <= lo for lo, hi in zip(out["grid_min"], out["grid_max"])):
            raise ValueError(f"bias {self.name}: grid_bin >= 1 and grid_max > grid_min required")
        if not 1 <= n <= 3:
            raise ValueError(f"bias {self.name}: opes_metad tables have 1-3 dimensions (Continuous{{1,2,3}}DFunction)")
        from ..sidecar.methods.opes import opes_constants  # PLUMED's derived constants and their checks (numpy only)
        try:
            opes_constants(out)
        except ValueError as e:
            raise ValueError(f"bias {self.name}: {e}") from None
        object.__setattr__(self, "parameters", out)

    def _init_opes_explore(self, n: int) -> None:
        """OPES_METAD_EXPLORE (docs/design_opes_explore.md, decisions OE1-OE5 2026-11-18): fixed SIGMA only (OE3; the
        stored sigma is the user value, the method scales it by sqrt(gamma) as PLUMED :426-430 does); BIASFACTOR must
        be finite and > 1 (inf is refused, :402); no ADAPTIVE / NLIST / EXCLUDED_REGION / EXTRA_BIAS / CALC_WORK."""
        p = dict(self.parameters)
        if self.update_schedule:
            raise ValueError(f"bias {self.name}: opes_explore takes no update_schedule")
        bad = set(p) & set(OPES_EXPLORE_UNSUPPORTED)
        if bad:
            raise ValueError(f"bias {self.name}: opes_explore options {sorted(bad)} are not supported (user decisions "
                             "OE1-OE3, 2026-11-18, docs/design_opes_explore.md)")
        unknown = set(p) - set(OPES_PER_CV) - set(OPES_REQUIRED) - set(OPES_OPTIONAL) - {"no_zed", "recursive_merge_off"}
        if unknown:
            raise ValueError(f"bias {self.name}: unknown opes_explore parameters {sorted(unknown)}")
        missing = [k for k in OPES_PER_CV + OPES_REQUIRED if k not in p]
        if missing:
            raise ValueError(f"bias {self.name}: opes_explore needs {missing}")
        sig = p["sigma"]
        sig = [sig] if isinstance(sig, (int, float, str)) else list(sig)
        if any(isinstance(s, str) and s.strip().lower() == "adaptive" for s in sig):
            raise ValueError(f"bias {self.name}: SIGMA=ADAPTIVE is not supported (decision OE3, 2026-11-18): "
                             "opes_explore runs with fixed SIGMA only")
        out = {}
        for k in OPES_PER_CV:
            v = p[k]
            v = [v] * n if isinstance(v, (int, float, str)) else list(v)
            if len(v) != n:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for {n} cvs")
            if k == "grid_bin" and any(float(x) != int(float(x)) for x in v):
                raise ValueError(f"bias {self.name}: grid_bin must be integers, got {v}")
            out[k] = tuple(int(float(x)) for x in v) if k == "grid_bin" else tuple(_number(x) for x in v)
        out["barrier"] = float(p["barrier"])
        out["pace"] = int(p["pace"])
        out["temperature"] = float(p["temperature"])
        if p.get("biasfactor") is not None:
            bf = p["biasfactor"]
            if isinstance(bf, str) and bf.strip().lower() == "inf":
                raise ValueError(f"bias {self.name}: BIASFACTOR=inf is not compatible with EXPLORE mode (as PLUMED)")
            out["biasfactor"] = float(bf)
        for k in ("epsilon", "kernel_cutoff", "compression_threshold"):
            if p.get(k) is not None:
                out[k] = float(p[k])
        for k in ("no_zed", "recursive_merge_off"):
            if p.get(k) is not None:
                if not isinstance(p[k], bool):
                    raise ValueError(f"bias {self.name}: {k} must be true or false, got {p[k]!r}")
                if p[k]:
                    out[k] = True
        if any(s <= 0 for s in out["sigma"]) or out["pace"] < 1 or out["barrier"] < 0 or out["temperature"] <= 0:
            raise ValueError(f"bias {self.name}: sigma, pace, temperature must be > 0 and barrier >= 0")
        if p.get("sigma_min") is not None:
            v = p["sigma_min"]
            v = [v] * n if isinstance(v, (int, float, str)) else list(v)
            if len(v) != n:
                raise ValueError(f"bias {self.name}: sigma_min has {len(v)} values for {n} cvs")
            out["sigma_min"] = tuple(_number(x) for x in v)
        if any(b < 1 for b in out["grid_bin"]) or any(hi <= lo for lo, hi in zip(out["grid_min"], out["grid_max"])):
            raise ValueError(f"bias {self.name}: grid_bin >= 1 and grid_max > grid_min required")
        if not 1 <= n <= 3:
            raise ValueError(f"bias {self.name}: opes_explore tables have 1-3 dimensions (Continuous{{1,2,3}}DFunction)")
        from ..sidecar.methods.opes_explore import opes_explore_constants
        try:
            c = opes_explore_constants(out)
        except ValueError as e:
            raise ValueError(f"bias {self.name}: {e}") from None
        if "sigma_min" in out and any(m > s * math.sqrt(c["biasfactor"])
                                      for m, s in zip(out["sigma_min"], out["sigma"])):
            raise ValueError(f"bias {self.name}: sigma_min must not exceed sigma * sqrt(gamma) (PLUMED checks it "
                             "against the scaled sigma0)")
        object.__setattr__(self, "parameters", out)

    def _init_eabf(self, n: int) -> None:
        p = dict(self.parameters)
        if self.update_schedule:
            raise ValueError(f"bias {self.name}: eabf takes no update_schedule")
        if n not in (1, 2):
            raise ValueError(f"bias {self.name}: eabf takes one or two CVs (user decisions A3 2026-10-20, B1 "
                             "2026-11-03: 3D is refused until validated)")
        known = {"grid_min", "grid_max", "grid_bin", "temperature", "pace", "kappa", "tau", "fullsamples", "maxfactor",
                 "lambda_lower_wall", "lambda_upper_wall"}
        if set(p) - known:
            raise ValueError(f"bias {self.name}: unknown eabf parameters {sorted(set(p) - known)}")
        missing = [k for k in ("grid_min", "grid_max", "grid_bin", "temperature", "pace") if k not in p]
        if missing:
            raise ValueError(f"bias {self.name}: eabf needs {missing}")
        if n == 2:
            self._init_eabf_2d(p)
            return
        out = {}
        for k in ("grid_min", "grid_max", "grid_bin"):
            v = p[k]
            v = [v] if isinstance(v, (int, float, str)) else list(v)
            if len(v) != 1:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for 1 cv")
            if k == "grid_bin" and float(v[0]) != int(float(v[0])):
                raise ValueError(f"bias {self.name}: grid_bin must be an integer, got {v}")
            out[k] = (int(float(v[0])),) if k == "grid_bin" else (_number(v[0]),)
        out["temperature"], out["pace"] = float(p["temperature"]), int(p["pace"])
        for k in ("kappa", "tau", "fullsamples", "maxfactor"):
            if p.get(k) is not None:
                out[k] = float(p[k])
        for k in ("lambda_lower_wall", "lambda_upper_wall"):
            if p.get(k) is not None:
                w = dict(p[k])
                if set(w) != {"at", "kappa"}:
                    raise ValueError(f"bias {self.name}: {k} is {{at, kappa}}, got {sorted(w)}")
                out[k] = {"at": float(w["at"]), "kappa": float(w["kappa"])}
        if out["grid_bin"][0] < 3 or out["grid_max"][0] <= out["grid_min"][0]:
            raise ValueError(f"bias {self.name}: grid_bin >= 3 (CZAR's one-sided stencil) and grid_max > grid_min")
        if out["temperature"] <= 0 or out["pace"] < 1 or any(out.get(k, 1.0) <= 0 for k in ("kappa", "tau",
                                                                                            "fullsamples")):
            raise ValueError(f"bias {self.name}: temperature, pace, kappa, tau, fullsamples must be > 0")
        if out.get("maxfactor", 1.0) < 0:
            raise ValueError(f"bias {self.name}: maxfactor must be >= 0")
        object.__setattr__(self, "parameters", out)

    def _init_eabf_2d(self, p: dict) -> None:
        """Two CVs (docs/design_abf_2d.md, user decisions B1-B6 2026-11-03). Per-CV lists: grid_min / grid_max /
        grid_bin; optional kappa, tau, maxfactor (a scalar applies to both CVs; PLUMED DRR KAPPA / TAU / MAXFACTORS),
        lambda_lower_wall / lambda_upper_wall ([{at, kappa} or null per CV]). Scalars: temperature, pace, fullsamples."""
        out = {}
        for k in ("grid_min", "grid_max", "grid_bin"):
            v = p[k]
            v = [v] if isinstance(v, (int, float, str)) else list(v)
            if len(v) != 2:
                raise ValueError(f"bias {self.name}: {k} has {len(v)} values for 2 cvs")
            if k == "grid_bin" and any(float(x) != int(float(x)) for x in v):
                raise ValueError(f"bias {self.name}: grid_bin must be integers, got {v}")
            out[k] = tuple(int(float(x)) for x in v) if k == "grid_bin" else tuple(_number(x) for x in v)
        out["temperature"], out["pace"] = float(p["temperature"]), int(p["pace"])
        if p.get("fullsamples") is not None:
            out["fullsamples"] = float(p["fullsamples"])
        for k in ("kappa", "tau", "maxfactor"):
            if p.get(k) is not None:
                v = [p[k]] * 2 if isinstance(p[k], (int, float)) else list(p[k])
                if len(v) != 2:
                    raise ValueError(f"bias {self.name}: {k} has {len(v)} values for 2 cvs")
                out[k] = tuple(float(x) for x in v)
        for k in ("lambda_lower_wall", "lambda_upper_wall"):
            if p.get(k) is not None:
                ws = list(p[k])
                if len(ws) != 2:
                    raise ValueError(f"bias {self.name}: {k} is a list of 2 entries ({{at, kappa}} or null per cv)")
                norm = []
                for w in ws:
                    if w is None:
                        norm.append(None)
                        continue
                    w = dict(w)
                    if set(w) != {"at", "kappa"}:
                        raise ValueError(f"bias {self.name}: {k} entries are {{at, kappa}}, got {sorted(w)}")
                    norm.append({"at": float(w["at"]), "kappa": float(w["kappa"])})
                out[k] = tuple(norm)
        if any(b < 3 for b in out["grid_bin"]) or any(hi <= lo for lo, hi in zip(out["grid_min"], out["grid_max"])):
            raise ValueError(f"bias {self.name}: grid_bin >= 3 (CZAR's one-sided stencil) and grid_max > grid_min")
        if out["temperature"] <= 0 or out["pace"] < 1 or out.get("fullsamples", 1.0) <= 0 or \
                any(x <= 0 for k in ("kappa", "tau") for x in out.get(k, (1.0,))):
            raise ValueError(f"bias {self.name}: temperature, pace, kappa, tau, fullsamples must be > 0")
        if any(x < 0 for x in out.get("maxfactor", (1.0,))):
            raise ValueError(f"bias {self.name}: maxfactor must be >= 0")
        object.__setattr__(self, "parameters", out)

    def global_name(self, param: str, cv: str) -> str:
        return f"{self.name}_{param}_{cv}"

    def global_parameters(self) -> dict:
        """{global name: initial value} for kappa and at of every CV, in a fixed order ({} for metad)."""
        if self.kind in TABLE_KINDS + EABF_KINDS:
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
