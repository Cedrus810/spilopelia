"""CV specification: plain data, no torch / openmm (v0.3 §2 `spec` layer, §3 `CVSpec(name, kind, atoms, pbc, parameters, units)`).

Conventions (fixed, tested):
  * atoms are 0-based indices into the OpenMM System (PLUMED is 1-based; diagnostics.plumed_driver converts).
  * distance -> nm; angle in [0, pi] rad (vertex = middle point, PLUMED ANGLE with 3 atoms);
    torsion in (-pi, pi] rad, periodic, PLUMED TORSION sign convention;
    combine -> sum_i c_i * diff(x_i, p_i)^n_i (PLUMED COMBINE; diff wraps periodic arguments), non-periodic output.
  * a point is one atom or a group; a group is its mass-weighted center (PLUMED COM) or, with
    parameters["center"] == "geometric", its geometric center (PLUMED CENTER).
  * pbc=True (PLUMED default): minimum image for vectors between points, and group atoms are unwrapped relative to the
    group's first atom before averaging (PLUMED makes groups whole by chaining consecutive atoms; identical as long as
    the group spans less than half a box). Has no effect when the System is not periodic.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

GEOMETRIC_KINDS = {"distance": 2, "angle": 3, "torsion": 4}
KINDS = tuple(GEOMETRIC_KINDS) + ("combine",)
DEFAULT_UNITS = {"distance": "nm", "angle": "rad", "torsion": "rad", "combine": ""}
CENTERS = ("mass", "geometric")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")  # used inside OpenMM global-parameter names "<bias>_<p>_<cv>"


def _freeze(x):
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    return x


@dataclass(frozen=True)
class CVSpec:
    """One collective variable. See the module docstring for conventions.

    atoms: geometric kinds -> one entry per point: an int, a selection string (om_sampling.cv.selection), or a list of
        those (a group). A torsion may also be given as a single shortcut string "phi:<res>" / "psi:<res>".
    parameters: geometric -> optional "center" ("mass" | "geometric");
        combine -> "args" (names of geometric CVs), "coefficients", "offsets" (PLUMED PARAMETERS), "powers".
    """
    name: str
    kind: str
    atoms: tuple = ()
    pbc: bool = True
    parameters: dict = field(default_factory=dict)
    units: str = ""

    def __post_init__(self):
        if not NAME_RE.match(self.name):
            raise ValueError(f"CV name {self.name!r}: letters and digits only, starting with a letter "
                             "(it becomes part of OpenMM global-parameter names)")
        if self.kind not in KINDS:
            raise ValueError(f"CV {self.name}: kind {self.kind!r} not in {KINDS}")
        atoms = self.atoms if isinstance(self.atoms, str) else _freeze(self.atoms)
        object.__setattr__(self, "atoms", atoms)
        object.__setattr__(self, "parameters", dict(self.parameters))
        if not self.units:
            object.__setattr__(self, "units", DEFAULT_UNITS[self.kind])
        p = self.parameters
        if self.kind == "combine":
            if self.atoms:
                raise ValueError(f"CV {self.name}: combine takes no atoms")
            args = p.get("args")
            if not args:
                raise ValueError(f"CV {self.name}: combine needs parameters['args']")
            n = len(args)
            p["args"] = tuple(args)
            p["coefficients"] = tuple(float(v) for v in p.get("coefficients", [1.0] * n))
            p["offsets"] = tuple(float(v) for v in p.get("offsets", [0.0] * n))
            p["powers"] = tuple(float(v) for v in p.get("powers", [1.0] * n))
            if not (len(p["coefficients"]) == len(p["offsets"]) == len(p["powers"]) == n):
                raise ValueError(f"CV {self.name}: args/coefficients/offsets/powers lengths differ")
            unknown = set(p) - {"args", "coefficients", "offsets", "powers"}
        else:
            if p.get("center", "mass") not in CENTERS:
                raise ValueError(f"CV {self.name}: center must be one of {CENTERS}")
            if not (isinstance(self.atoms, str) and self.kind == "torsion"):
                if len(self.atoms) != GEOMETRIC_KINDS[self.kind]:
                    raise ValueError(f"CV {self.name}: {self.kind} needs {GEOMETRIC_KINDS[self.kind]} points, got {len(self.atoms)}")
            unknown = set(p) - {"center"}
        if unknown:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(unknown)}")

    @property
    def period(self) -> float:
        """Period of the CV, 0.0 if non-periodic."""
        return 2 * math.pi if self.kind == "torsion" else 0.0

    @property
    def resolved(self) -> bool:
        if self.kind == "combine":
            return True
        if isinstance(self.atoms, str):
            return False
        return all(isinstance(a, int) or (isinstance(a, tuple) and all(isinstance(b, int) for b in a)) for a in self.atoms)

    def to_dict(self) -> dict:
        def thaw(x):
            return [thaw(v) for v in x] if isinstance(x, tuple) else x
        d = {"name": self.name, "kind": self.kind}
        if self.kind != "combine":
            d["atoms"] = thaw(self.atoms)
            d["pbc"] = self.pbc
        d.update({k: thaw(v) for k, v in self.parameters.items()})
        d["units"] = self.units
        return d
