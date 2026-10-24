"""Strict, deliberately small PLUMED input front end (nm, kJ/mol, ps).

Supported: labelled DISTANCE/ANGLE/TORSION with numeric atoms, COMBINE PERIODIC=NO,
RESTRAINT (zero slope), UPPER_WALLS, LOWER_WALLS; optional UNITS with the fixed units above.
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


def _atoms(value):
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
        if len(atoms) + hi - lo + 1 > 4:
            raise ValueError("geometry actions take at most four atoms")
        atoms.extend(range(lo - 1, hi))
    return atoms


def parse_plumed(text: str):
    """Translate the supported subset to Config. No files or external commands are executed."""
    cvs, biases, labels = [], [], set()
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

            if action in ("DISTANCE", "ANGLE", "TORSION"):
                atoms = _atoms(take("ATOMS", required=True))
                nopbc = "NOPBC" in values
                if nopbc and values.pop("NOPBC") is not None:
                    raise ValueError("NOPBC is a flag")
                cvs.append(dict(name=label, kind=action.lower(), atoms=atoms, pbc=not nopbc))
            elif action == "COMBINE":
                args = _csv(take("ARG", required=True))
                if take("PERIODIC", required=True) != "NO":
                    raise ValueError("COMBINE supports only PERIODIC=NO")
                if not set(args) <= {c["name"] for c in cvs if c["kind"] != "combine"}:
                    raise ValueError("COMBINE arguments must be previously declared geometric CVs")
                d = dict(name=label, kind="combine", args=args)
                for key, dest in (("COEFFICIENTS", "coefficients"), ("PARAMETERS", "offsets"), ("POWERS", "powers")):
                    if key in values:
                        d[dest] = vector(key)
                cvs.append(d)
            elif action in ("RESTRAINT", "UPPER_WALLS", "LOWER_WALLS"):
                args = _csv(take("ARG", required=True))
                if not set(args) <= {c["name"] for c in cvs}:
                    raise ValueError("bias arguments must be previously declared CVs")
                kind = {"RESTRAINT": "harmonic", "UPPER_WALLS": "upper_wall", "LOWER_WALLS": "lower_wall"}[action]
                d = dict(name=label, kind=kind, cvs=args, at=vector("AT", required=True),
                         kappa=vector("KAPPA", required=True))
                if action != "RESTRAINT":
                    for key in ("EXP", "EPS", "OFFSET"):
                        if key in values:
                            d[key.lower()] = vector(key)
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
