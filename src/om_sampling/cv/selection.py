"""Resolve atom entries of CVSpecs against an openmm.app.Topology.

Entry forms:
  int               0-based atom index
  "R:NAME"          atom NAME of residue R (R = 0-based residue index in the Topology, i.e. Residue.index)
  [e1, e2, ...]     a group of the above (its center is the point)
Torsion shortcut (whole `atoms` field): "phi:R" -> C(R-1) N(R) CA(R) C(R); "psi:R" -> N(R) CA(R) C(R) N(R+1).
"""
from __future__ import annotations

import dataclasses

from ..spec.cv import DERIVED_KINDS, CVSpec

BACKBONE = {"phi": ((-1, "C"), (0, "N"), (0, "CA"), (0, "C")),
            "psi": ((0, "N"), (0, "CA"), (0, "C"), (1, "N"))}


def _atom(topology, res: int, name: str) -> int:
    residues = list(topology.residues())
    if not 0 <= res < len(residues):
        raise ValueError(f"residue index {res} out of range (0..{len(residues) - 1})")
    hits = [a.index for a in residues[res].atoms() if a.name == name]
    if len(hits) != 1:
        raise ValueError(f"residue {res} ({residues[res].name}): {len(hits)} atoms named {name!r}")
    return hits[0]


def resolve_entry(entry, topology):
    if isinstance(entry, bool):
        raise ValueError(f"bad atom entry {entry!r}")
    if isinstance(entry, int):
        return entry
    if isinstance(entry, str):
        if topology is None:
            raise ValueError(f"atom entry {entry!r} needs a topology")
        res, _, name = entry.partition(":")
        return _atom(topology, int(res), name)
    if isinstance(entry, (list, tuple)):
        group = tuple(resolve_entry(e, topology) for e in entry)
        if any(isinstance(g, tuple) for g in group) or len(group) == 0:
            raise ValueError(f"groups must be flat and non-empty: {entry!r}")
        if len(set(group)) != len(group):
            raise ValueError(f"duplicate atoms in group {entry!r}")
        return group if len(group) > 1 else group[0]
    raise ValueError(f"bad atom entry {entry!r}")


def resolve_cv(cv: CVSpec, topology=None, n_atoms: int | None = None) -> CVSpec:
    if cv.kind in DERIVED_KINDS:
        return cv
    if cv.kind in ("alpharmsd", "antibetarmsd"):
        if topology is None:
            raise ValueError(f"CV {cv.name}: {cv.kind} needs a topology")
        from .protein import resolve_ss
        out = resolve_ss(cv, topology)
        if n_atoms is not None:
            bad = sorted({a for seg in out.parameters["segments"] for a in seg if not 0 <= a < n_atoms})
            if bad:
                raise ValueError(f"CV {cv.name}: atom indices {bad} out of range (System has {n_atoms})")
        return out
    atoms = cv.atoms
    if isinstance(atoms, str):
        kind, _, res = atoms.partition(":")
        if cv.kind != "torsion" or kind not in BACKBONE:
            raise ValueError(f"CV {cv.name}: shortcut {atoms!r} only for torsion phi:R / psi:R")
        if topology is None:
            raise ValueError(f"CV {cv.name}: shortcut {atoms!r} needs a topology")
        atoms = tuple(_atom(topology, int(res) + off, name) for off, name in BACKBONE[kind])
    else:
        atoms = tuple(resolve_entry(e, topology) for e in atoms)
    if n_atoms is not None:
        flat = [a for e in atoms for a in (e if isinstance(e, tuple) else (e,))]
        bad = [a for a in flat if not 0 <= a < n_atoms]
        if bad:
            raise ValueError(f"CV {cv.name}: atom indices {bad} out of range (System has {n_atoms})")
    if cv.kind in ("q4", "q6", "local_q4", "local_q6"):   # contract §1.5: groups of single atoms
        atoms = tuple(a if isinstance(a, tuple) else (a,) for a in atoms)
        for g in atoms:
            if len(set(g)) != len(g):
                raise ValueError(f"CV {cv.name}: duplicate atoms in a group")
        if len(set(atoms[0]) | set(atoms[-1])) < 2:     # some centre i and neighbour j != i must exist
            raise ValueError(f"CV {cv.name}: no non-self pairs")
        if cv.kind.startswith("local_") and len(atoms[0]) < 2:   # LOCAL pairs are centre pairs i != j
            raise ValueError(f"CV {cv.name}: {cv.kind} needs at least two centres (LOCAL pairs)")
    if cv.kind == "hydration":
        atoms = tuple(a if isinstance(a, tuple) else (a,) for a in atoms)
        common = sorted(set(atoms[0]) & set(atoms[1]))
        if common:
            raise ValueError(f"CV {cv.name}: atoms {common[:10]} are both solvent and solute")
    out = dataclasses.replace(cv, atoms=atoms)
    if cv.kind in ("coordination", "contacts", "drmsd"):
        from .pairs import pair_indices
        if not pair_indices(out):
            raise ValueError(f"CV {cv.name}: no non-self pairs")
    return out


def resolve(cvs, topology=None, n_atoms: int | None = None) -> list:
    """Resolve all CVs; checks that combine arguments are CVs of this config. Since 2026-11-20 (docs/design_cvgraph.md
    S6, user decision CG2) an argument may itself be a combine; self references and cycles are refused."""
    out = [resolve_cv(c, topology, n_atoms) for c in cvs]
    combine_order(out)                                  # raises on unknown arguments, self references, cycles
    return out


def combine_order(cvs) -> list:
    """The combine CVs of `cvs` in topological order (every combine after the combines it uses), stable with respect
    to declaration order; non-nested configurations return them in declaration order."""
    byname = {c.name: c for c in cvs}
    combs = [c for c in cvs if c.kind in DERIVED_KINDS]
    for c in combs:
        bad = [a for a in c.parameters["args"] if a not in byname]
        if bad:
            raise ValueError(f"CV {c.name}: {c.kind} args {bad} are not CVs of this config")
        if c.name in c.parameters["args"]:
            raise ValueError(f"CV {c.name}: a {c.kind} cannot use itself as an argument")
        if c.kind == "trig":
            n, a = c.parameters["multiplier"], c.parameters["args"][0]
            if byname[a].period > 0 and n != round(n):
                raise ValueError(f"CV {c.name}: trig of the periodic CV {a} needs an integer multiplier (got {n}); "
                                 "otherwise the value jumps where the argument wraps")
    depth = combine_depth(cvs)
    return sorted(combs, key=lambda c: depth[c.name])   # sorted() is stable: declaration order within a depth


def combine_depth(cvs) -> dict:
    """{combine name: depth}: 0 if every argument is a non-combine CV, else 1 + the deepest combine argument.
    Raises on a cycle."""
    byname = {c.name: c for c in cvs}
    depth, active = {}, set()

    def visit(name, path):
        if name in depth:
            return depth[name]
        if name in active:
            cycle = path[path.index(name):] + [name]
            raise ValueError(f"combine CVs form a cycle: {' -> '.join(cycle)}")
        active.add(name)
        d = 0
        for a in byname[name].parameters["args"]:
            if a in byname and byname[a].kind in DERIVED_KINDS:
                d = max(d, 1 + visit(a, path + [name]))
        active.discard(name)
        depth[name] = d
        return d

    for c in cvs:
        if c.kind in DERIVED_KINDS:
            visit(c.name, [])
    return depth


def combine_closure(name: str, byname: dict) -> list:
    """Every CV that combine `name` depends on (transitively), non-combines first in first-use order, then the nested
    combines in topological order; `name` itself is not included."""
    seen, plain, combs = set(), [], []

    def walk(n):
        for a in byname[n].parameters["args"]:
            if a in seen:
                continue
            seen.add(a)
            if byname[a].kind in DERIVED_KINDS:
                walk(a)
                combs.append(a)
            else:
                plain.append(a)

    walk(name)
    return plain + combs


TRIG_FUNC = {"cos": 1, "sin": 2}   # row function codes; 0 = power (a combine row), as ost_geom_bias comb_func (0.8.14)


def derived_rows(c) -> list:
    """Evaluation rows of a derived CV (combine / trig): [(arg, coefficient, offset, exponent-or-multiplier, func)],
    term = coefficient * pow(wrap(x_arg - offset), exponent) for func 0 (combine), coefficient * cos / sin(multiplier *
    wrap(x_arg - offset)) for func 1 / 2 (trig, one row); the CV is the sum of its rows."""
    p = c.parameters
    if c.kind == "cvpath":
        raise ValueError(f"CV {c.name}: cvpath has no rows (evaluate it with cvpath_value)")
    if c.kind == "trig":
        return [(p["args"][0], p["coefficient"], p["offset"], p["multiplier"], TRIG_FUNC[p["function"]])]
    return [(a, co, of, pw, 0) for a, co, of, pw in zip(p["args"], p["coefficients"], p["offsets"], p["powers"])]


def cvpath_value(c, x, periods):
    """numpy reference of a cvpath CV (spec.cv): x = its argument values, periods = their periods (0 = none).
    Returns (value, d value / d x) with D_min subtracted before the exponentials (contract §1.2)."""
    import numpy as np
    p = c.parameters
    F = np.asarray(p["frames"], dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    per = np.asarray(periods, dtype=np.float64)
    c2 = np.asarray(p["coefficients"], dtype=np.float64) ** 2
    d = x[None, :] - F
    wrap = per > 0
    d[:, wrap] = d[:, wrap] - per[wrap] * np.floor(d[:, wrap] / per[wrap] + 0.5)
    D = (c2[None, :] * d * d).sum(axis=1)
    lam = p["lambda"]
    dmin = D.min()
    w = np.exp(-lam * (D - dmin))
    Z = w.sum()
    idx = np.arange(1, len(D) + 1, dtype=np.float64)
    s = float((idx * w).sum() / Z)
    dD = 2.0 * c2[None, :] * d                                         # dD_i / dx_j
    if p["component"] == "s":
        g = (lam * w * (s - idx) / Z) @ dD
        return s, g
    return float(dmin - np.log(Z) / lam), (w / Z) @ dD
