"""Strict, deliberately small PLUMED input front end (nm, kJ/mol, ps).

Supported: labelled DISTANCE/ANGLE/TORSION with numeric atoms, GYRATION (TYPE=RADIUS, unit weights or MASS /
MASS_WEIGHTED), POSITION (ATOM=; makes <label>x/y/z, referenced as <label>.x in ARGs), ALPHARMSD / ANTIBETARMSD
(numeric RESIDUES or all; TYPE, R_0/D_0/NN/MM, STRANDS_CUTOFF, STYLE), COMBINE PERIODIC=NO, RESTRAINT (zero
slope), UPPER_WALLS, LOWER_WALLS; optional UNITS with the fixed units above; MOLINFO is accepted and ignored
(the structure file is not read: residues resolve against the OpenMM Topology by index).
Every action is a single line. Unsupported actions/keywords fail with a line number;
PRINT, virtual atoms, macros, includes, multiline actions and MetaD are not interpreted.
The returned Config is executed by the normal runtime, with its segment timing contract.
"""
from __future__ import annotations

import math
import re
import shlex

from .config import config_from_dict


def _csv(value, convert=str):
    fields = value.split(",")
    if not all(fields):
        raise ValueError("empty comma-separated field")
    return [convert(v) for v in fields]


def _number(value):
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("numbers must be finite")
    return out


def _ints(value):
    """1-based indices or ascending ranges, PLUMED style (RESIDUES)."""
    out = []
    for field in value.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", field)
        if match is None:
            raise ValueError("need positive 1-based indices or ascending ranges")
        lo = int(match[1])
        hi = int(match[2]) if match[2] else lo
        if hi < lo:
            raise ValueError("descending range")
        out.extend(range(lo, hi + 1))
    return out


def _atoms(value, cap: int | None = 4):
    atoms = []
    for field in value.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", field)
        if match is None:
            raise ValueError("ATOMS needs positive 1-based indices or ascending ranges")
        lo = int(match[1])
        hi = int(match[2]) if match[2] else lo
        if hi < lo:
            raise ValueError("descending atom range")
        # Geometry supports at most four atoms; refuse huge expansions before allocating them.
        if cap is not None and len(atoms) + hi - lo + 1 > cap:
            raise ValueError("geometry actions take at most four atoms")
        atoms.extend(range(lo - 1, hi))
    return atoms


def parse_plumed(text: str):
    """Translate the supported subset to Config. No files or external commands are executed."""
    cvs, biases, labels = [], [], set()
    components = {}                                  # "<label>.x" -> "<label>x" (POSITION)
    for lineno, raw in enumerate(text.splitlines(), 1):
        try:
            tokens = shlex.split(raw, comments=True)
            if not tokens:
                continue
            label = None
            if tokens[0].endswith(":"):
                label = tokens.pop(0)[:-1]
            if not tokens:
                raise ValueError("missing action")
            action = tokens.pop(0)
            values = {}
            for token in tokens:
                key, sep, val = token.partition("=")
                if key in values or not key or (sep and not val):
                    raise ValueError(f"duplicate or empty keyword {key!r}")
                values[key] = val if sep else None
            if action == "UNITS":
                if label is not None or cvs or biases:
                    raise ValueError("UNITS must be unlabelled and precede all CVs/biases")
                fixed = {"LENGTH": "nm", "ENERGY": "kj/mol", "TIME": "ps"}
                if any(k not in fixed or v != fixed[k] for k, v in values.items()):
                    raise ValueError("only LENGTH=nm ENERGY=kj/mol TIME=ps are supported")
                continue
            if action == "MOLINFO":
                if label is not None or cvs or biases:
                    raise ValueError("MOLINFO must be unlabelled and precede all CVs/biases")
                if set(values) != {"STRUCTURE"}:
                    raise ValueError("MOLINFO needs STRUCTURE=<file> (the file is not read)")
                continue
            if label is None or label in labels:
                raise ValueError("each CV/bias needs a unique label")
            labels.add(label)

            def take(key, default=None, required=False):
                if required and key not in values:
                    raise ValueError(f"{action} needs {key}")
                value = values.pop(key, default)
                if value is None:
                    raise ValueError(f"{key} needs a value")
                return value

            def vector(key, default=None, required=False):
                value = take(key, default, required)
                return _csv(value, _number)

            def flag(key):
                if key in values and values.pop(key) is not None:
                    raise ValueError(f"{key} is a flag")

            def args(key, required=False):
                out = []
                for a in _csv(take(key, required=required)):
                    out.append(components.get(a, a))
                return out

            if action in ("DISTANCE", "ANGLE", "TORSION"):
                atoms = _atoms(take("ATOMS", required=True))
                nopbc = "NOPBC" in values
                if nopbc and values.pop("NOPBC") is not None:
                    raise ValueError("NOPBC is a flag")
                cvs.append(dict(name=label, kind=action.lower(), atoms=atoms, pbc=not nopbc))
            elif action == "GYRATION":
                atoms = _atoms(take("ATOMS", required=True), cap=None)
                if take("TYPE", "RADIUS") != "RADIUS":
                    raise ValueError("GYRATION supports only TYPE=RADIUS")
                center = "geometric"
                for key in ("MASS", "MASS_WEIGHTED"):
                    if key in values:
                        flag(key)
                        center = "mass"
                if "WEIGHTS" in values:
                    if take("WEIGHTS") != "@Masses":
                        raise ValueError("WEIGHTS supports only @Masses")
                    center = "mass"
                nopbc = "NOPBC" in values
                flag("NOPBC")
                cvs.append(dict(name=label, kind="gyrate", atoms=atoms, center=center, pbc=not nopbc))
            elif action == "POSITION":
                atom = take("ATOM", required=True)
                atoms = _atoms(atom)
                if len(atoms) != 1:
                    raise ValueError("POSITION needs exactly one atom (ATOM=)")
                if "SCALED_COMPONENTS" in values:
                    raise ValueError("SCALED_COMPONENTS is not supported")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                for comp in "xyz":
                    components[f"{label}.{comp}"] = f"{label}{comp}"
                    cvs.append(dict(name=f"{label}{comp}", kind="position", atoms=atoms,
                                    component=comp, pbc=not nopbc))
            elif action in ("ALPHARMSD", "ANTIBETARMSD"):
                res = take("RESIDUES", required=True)
                residues = "all" if res == "all" else [r - 1 for r in _ints(res)]
                cv_type = take("TYPE", "DRMSD")
                if cv_type not in ("DRMSD", "OPTIMAL", "SIMPLE"):
                    raise ValueError("TYPE must be DRMSD, OPTIMAL or SIMPLE")
                d = dict(name=label, kind=action.lower(), residues=residues, type=cv_type.lower())
                for key, dest in (("R_0", "r_0"), ("D_0", "d_0")):
                    if key in values:
                        d[dest] = _number(take(key))
                for key in ("NN", "MM"):
                    if key in values:
                        v = take(key)
                        if not re.fullmatch(r"[0-9]+", v):
                            raise ValueError(f"{key} must be an integer")
                        d[key.lower()] = int(v)
                nopbc = "NOPBC" in values
                flag("NOPBC")
                d["pbc"] = not nopbc
                if action == "ANTIBETARMSD":
                    if "STYLE" in values:
                        d["style"] = take("STYLE").lower()
                    if "STRANDS_CUTOFF" in values:
                        d["strands_cutoff"] = _number(take("STRANDS_CUTOFF"))
                cvs.append(d)
            elif action == "COMBINE":
                cargs = args("ARG", required=True)
                if take("PERIODIC", required=True) != "NO":
                    raise ValueError("COMBINE supports only PERIODIC=NO")
                if not set(cargs) <= {c["name"] for c in cvs}:      # nested COMBINE allowed (design_cvgraph.md S6)
                    raise ValueError("COMBINE arguments must be previously declared CVs")
                d = dict(name=label, kind="combine", args=cargs)
                for key, dest in (("COEFFICIENTS", "coefficients"), ("PARAMETERS", "offsets"), ("POWERS", "powers")):
                    if key in values:
                        d[dest] = vector(key)
                cvs.append(d)
            elif action in ("RESTRAINT", "UPPER_WALLS", "LOWER_WALLS"):
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("bias arguments must be previously declared CVs")
                kind = {"RESTRAINT": "harmonic", "UPPER_WALLS": "upper_wall", "LOWER_WALLS": "lower_wall"}[action]
                d = dict(name=label, kind=kind, cvs=bargs, at=vector("AT", required=True),
                         kappa=vector("KAPPA", required=True))
                if action != "RESTRAINT":
                    for key, dest in (("EXP", "exp"), ("EPS", "eps"), ("OFFSET", "offset")):
                        if key in values:
                            d[dest] = vector(key)
                biases.append(d)
            else:
                raise ValueError(f"unsupported action {action!r}")
            if values:
                raise ValueError(f"unsupported keywords for {action}: {sorted(values)}")
            # Validate each line now so errors retain their source location.
            config_from_dict({"cvs": cvs, "biases": biases})
        except (ValueError, TypeError) as exc:
            raise ValueError(f"PLUMED line {lineno}: {exc}") from exc
    return config_from_dict({"cvs": cvs, "biases": biases})


def load_plumed(path):
    with open(path) as fh:
        return parse_plumed(fh.read())
