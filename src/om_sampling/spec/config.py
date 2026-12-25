"""Python dict / YAML front end for CV and bias specs.

YAML layout (keys other than the listed ones go into `parameters`):

    cvs:
      - {name: phi, kind: torsion, atoms: "phi:1"}
      - {name: d, kind: distance, atoms: [8, 1408]}            # pbc: true is the default
      - {name: dc, kind: distance, atoms: [[4, 6, 8], [1408, 1409, 1410]], center: geometric}
      - {name: c, kind: combine, args: [d, phi], coefficients: [1, 0.5], offsets: [0.3, 1.0], powers: [1, 2]}
    biases:
      - {name: us, kind: harmonic, cvs: [phi], kappa: 200, at: -1.2}
      - {name: wall, kind: upper_wall, cvs: [d], kappa: 100, at: 1.0, exp: 2}
    # anything else (run options, umbrella grid, system) is returned untouched in Config.extra
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .bias import BiasSpec
from .cv import CVSpec


@dataclass
class Config:
    cvs: list
    biases: list
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(self.extra)
        d["cvs"] = [c.to_dict() for c in self.cvs]
        d["biases"] = [b.to_dict() for b in self.biases]
        return d


def cv_from_dict(d: dict) -> CVSpec:
    d = dict(d)
    base = {k: d.pop(k) for k in ("name", "kind", "atoms", "pbc", "units") if k in d}
    return CVSpec(parameters=d, **base)


def bias_from_dict(d: dict) -> BiasSpec:
    d = dict(d)
    base = {k: d.pop(k) for k in ("name", "kind", "cvs", "update_schedule") if k in d}
    return BiasSpec(parameters=d, **base)


def config_from_dict(d: dict) -> Config:
    d = dict(d)
    cvs = [cv_from_dict(c) for c in d.pop("cvs", [])]
    biases = [bias_from_dict(b) for b in d.pop("biases", [])]
    names = [c.name for c in cvs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate CV names in {names}")
    bnames = [b.name for b in biases]
    if len(set(bnames)) != len(bnames):
        raise ValueError(f"duplicate bias names in {bnames}")
    from .cv import readout_only
    byname = {c.name: c for c in cvs}

    def jumps(n):
        c = byname.get(n)
        return [] if c is None else ([n] if readout_only(c) else [y for a in c.parameters.get("args", ()) for y in jumps(a)])
    for b in biases:
        bad = sorted({y for cv in b.cvs for y in jumps(cv)})
        if bad:
            raise ValueError(f"bias {b.name}: {bad} are readouts only (their gradient jumps where eigenvalues or ranks "
                             "cross); bias graph_heat_trace or piv with power instead")
    for b in biases:
        missing = set(b.cvs) - set(names)
        if missing:
            raise ValueError(f"bias {b.name}: unknown CVs {sorted(missing)}")
    return Config(cvs, biases, d)


def load_config(path) -> Config:
    import yaml
    with open(path) as fh:
        return config_from_dict(yaml.safe_load(fh))


def dump_config(config: Config, path) -> None:
    import yaml
    with open(path, "w") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False)
