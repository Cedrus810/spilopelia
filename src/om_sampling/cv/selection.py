"""Resolve atom entries of CVSpecs against an openmm.app.Topology.

Entry forms:
  int               0-based atom index
  "R:NAME"          atom NAME of residue R (R = 0-based residue index in the Topology, i.e. Residue.index)
  [e1, e2, ...]     a group of the above (its center is the point)
Torsion shortcut (whole `atoms` field): "phi:R" -> C(R-1) N(R) CA(R) C(R); "psi:R" -> N(R) CA(R) C(R) N(R+1).
"""
from __future__ import annotations

import dataclasses

from ..spec.cv import CVSpec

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
    if cv.kind == "combine":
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
    if cv.kind in ("coordination", "contacts"):
        from .pairs import pair_indices
        if not pair_indices(out):
            raise ValueError(f"CV {cv.name}: no non-self pairs")
    return out


def resolve(cvs, topology=None, n_atoms: int | None = None) -> list:
    """Resolve all CVs; checks that combine arguments exist and are geometric CVs."""
    out = [resolve_cv(c, topology, n_atoms) for c in cvs]
    geo = {c.name for c in out if c.kind != "combine"}
    for c in out:
        if c.kind == "combine":
            bad = [a for a in c.parameters["args"] if a not in geo]
            if bad:
                raise ValueError(f"CV {c.name}: combine args {bad} are not geometric CVs of this config "
                                 "(nested combine is not supported)")
    return out
