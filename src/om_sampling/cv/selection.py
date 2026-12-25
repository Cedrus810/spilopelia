"""Resolve atom entries of CVSpecs against an openmm.app.Topology.

Entry forms:
  int               0-based atom index
  "R:NAME"          atom NAME of residue R (R = 0-based residue index in the Topology, i.e. Residue.index)
  [e1, e2, ...]     a group of the above (its center is the point)
  "sel:<terms>"     a group selected by attributes (2026-12-16, TODOLIST 1215 H84), terms separated by spaces, all of
                    them must hold: resname=A,B (residue names), name=X,Y (atom names), resid=0-2,5 (0-based
                    Residue.index, ranges inclusive), index=10-20,25 (atom indices), element=C,N; flags heavy (not
                    hydrogen), water (HOH / WAT / TIP3 / SOL ...), protein (residues with a CA atom), not_water.
                    Atoms in topology order; one atom -> that atom, none -> error. Inside a group list the selected
                    atoms are spliced in.
Torsion shortcut (whole `atoms` field): "phi:R" -> C(R-1) N(R) CA(R) C(R); "psi:R" -> N(R) CA(R) C(R) N(R+1).
"""
from __future__ import annotations

import math

import dataclasses

from ..spec.cv import DERIVED_KINDS, MODEL_KINDS, TERMINAL_KINDS, CVSpec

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


FLAT_KINDS = ("gyrate", "gyration_shape", "dipole", "puckering", "pca_projection")   # atoms = a flat list of single atoms
WATER_NAMES = {"HOH", "WAT", "TIP3", "TIP4", "TIP5", "SOL", "T3P", "T4P", "SPC", "H2O"}


def _ranges(text: str) -> set:
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b) + 1)) if b else {int(a)}
    return out


def select(topology, terms: str) -> tuple:
    """Atom indices matching every term of a "sel:" entry (see the module docstring), in topology order."""
    tests = []
    for t in terms.split():
        key, eq, val = t.partition("=")
        if not eq:
            if key == "heavy":
                tests.append(lambda a: a.element is None or a.element.symbol != "H")
            elif key == "water":
                tests.append(lambda a: a.residue.name.strip().upper() in WATER_NAMES)
            elif key == "not_water":
                tests.append(lambda a: a.residue.name.strip().upper() not in WATER_NAMES)
            elif key == "protein":
                prot = {r.index for r in topology.residues() if any(x.name == "CA" for x in r.atoms())}
                tests.append(lambda a, prot=prot: a.residue.index in prot)
            else:
                raise ValueError(f"sel: unknown flag {key!r}")
            continue
        vals = val.split(",")
        if key == "resname":
            s_ = {v.upper() for v in vals}
            tests.append(lambda a, s_=s_: a.residue.name.strip().upper() in s_)
        elif key == "name":
            s_ = set(vals)
            tests.append(lambda a, s_=s_: a.name in s_)
        elif key == "element":
            s_ = {v.capitalize() for v in vals}
            tests.append(lambda a, s_=s_: a.element is not None and a.element.symbol in s_)
        elif key == "resid":
            s_ = _ranges(val)
            tests.append(lambda a, s_=s_: a.residue.index in s_)
        elif key == "index":
            s_ = _ranges(val)
            tests.append(lambda a, s_=s_: a.index in s_)
        else:
            raise ValueError(f"sel: unknown key {key!r}")
    out = tuple(a.index for a in topology.atoms() if all(f(a) for f in tests))
    if not out:
        raise ValueError(f"sel:{terms!r} selects no atom")
    return out


def resolve_entry(entry, topology):
    if isinstance(entry, bool):
        raise ValueError(f"bad atom entry {entry!r}")
    if isinstance(entry, int):
        return entry
    if isinstance(entry, str):
        if topology is None:
            raise ValueError(f"atom entry {entry!r} needs a topology")
        if entry.startswith("sel:"):
            g = select(topology, entry[4:])
            return g if len(g) > 1 else g[0]
        res, _, name = entry.partition(":")
        return _atom(topology, int(res), name)
    if isinstance(entry, (list, tuple)):
        parts = [resolve_entry(e, topology) for e in entry]
        group = []
        for e, p in zip(entry, parts):
            if isinstance(e, str) and e.startswith("sel:") and isinstance(p, tuple):
                group.extend(p)                         # a selection inside a group list is spliced in
            else:
                group.append(p)
        group = tuple(group)
        if any(isinstance(g, tuple) for g in group) or len(group) == 0:
            raise ValueError(f"groups must be flat and non-empty: {entry!r}")
        if len(set(group)) != len(group):
            raise ValueError(f"duplicate atoms in group {entry!r}")
        return group if len(group) > 1 else group[0]
    raise ValueError(f"bad atom entry {entry!r}")


def resolve_cv(cv: CVSpec, topology=None, n_atoms: int | None = None) -> CVSpec:
    if cv.kind in DERIVED_KINDS or cv.kind in TERMINAL_KINDS:
        return cv
    if cv.kind in ("alpharmsd", "antibetarmsd", "parabetarmsd"):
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
    elif cv.kind in ("dihcor", "alphabeta"):        # terms of 8 / 4 single atoms (not groups; atoms may repeat)
        atoms = tuple(tuple(resolve_entry(a, topology) for a in t) for t in atoms)
        if any(isinstance(a, tuple) for t in atoms for a in t):
            raise ValueError(f"CV {cv.name}: {cv.kind} terms take single atoms")
    elif cv.kind == "hbond_count":                  # (((D, H), ...), acceptors): acceptors may be a "sel:" string
        dh = tuple(tuple(resolve_entry(a, topology) for a in pr) for pr in atoms[0])
        if any(len(pr) != 2 or any(isinstance(a, tuple) for a in pr) for pr in dh):
            raise ValueError(f"CV {cv.name}: hbond_count donors are (D, H) pairs of single atoms")
        acc = resolve_entry(atoms[1], topology) if isinstance(atoms[1], str) else \
            tuple(resolve_entry(a, topology) for a in atoms[1])
        acc = acc if isinstance(acc, tuple) else (acc,)
        if any(isinstance(a, tuple) for a in acc):
            raise ValueError(f"CV {cv.name}: hbond_count acceptors are single atoms")
        atoms = (dh, acc)
    elif cv.kind in ("bridge", "bridge2"):                       # (A, B, K): groups of single atoms, kept as tuples
        atoms = tuple((g,) if isinstance(g, int) else g for g in (resolve_entry(e, topology) for e in atoms))
    elif cv.kind in ("cavity_volume", "pocket_water", "piv", "site_match", "water_wire", "ligand_pose"):   # groups; the anchors may be single atoms
        atoms = tuple((g,) if isinstance(g, int) else g for g in (resolve_entry(e, topology) for e in atoms))
        r = cv.parameters.get("radius")
        if isinstance(r, tuple) and len(r) != len(atoms[3]):
            raise ValueError(f"CV {cv.name}: radius has {len(r)} values for {len(atoms[3])} pocket atoms")
        if cv.kind == "piv" and cv.parameters.get("rank", 0) > len({(min(i, j), max(i, j)) for i in atoms[0] for j in atoms[1] if i != j}):
            raise ValueError(f"CV {cv.name}: rank is larger than the number of pairs")
        if cv.kind == "water_wire" and (len(set(atoms[2])) != len(atoms[2]) or (set(atoms[0]) | set(atoms[1])) & set(atoms[2]) or set(atoms[0]) & set(atoms[1])):
            raise ValueError(f"CV {cv.name}: water_wire: A, B and the waters must be distinct atoms")
        if cv.kind == "ligand_pose":
            n, p = len(atoms[3]), cv.parameters
            if len(set(atoms[3])) != n or set(atoms[3]) & {a for g in atoms[:3] for a in g}:
                raise ValueError(f"CV {cv.name}: ligand_pose: the ligand atoms must be distinct and not part of a receptor point")
            if any(not 0 <= k < n for k in p.get("vector", ())) or len(p.get("reference", atoms[3])) != n or \
                    any(sorted(q) != list(range(n)) for q in p.get("permutations", ())):
                raise ValueError(f"CV {cv.name}: ligand_pose: vector, reference and permutations must fit the {n} ligand atoms")
        if cv.kind == "site_match" and (len(set(atoms[-1])) != len(atoms[-1]) or {a for g in atoms[:-1] for a in g} & set(atoms[-1])):
            raise ValueError(f"CV {cv.name}: site_match: the movable atoms must be distinct and not part of a site")
    elif cv.kind == "cylinder_count":               # (a, b, counted atoms as a tuple of single atoms)
        cnt = resolve_entry(atoms[2], topology)
        atoms = (resolve_entry(atoms[0], topology), resolve_entry(atoms[1], topology),
                 cnt if isinstance(cnt, tuple) else (cnt,))
    elif cv.kind in ("native_q", "contactmap_dist"):  # pairs of single atoms (atoms may repeat across pairs)
        atoms = tuple(tuple(resolve_entry(a, topology) for a in pr) for pr in atoms)
        if any(isinstance(a, tuple) for pr in atoms for a in pr) or any(pr[0] == pr[1] for pr in atoms):
            raise ValueError(f"CV {cv.name}: {cv.kind} pairs take two distinct single atoms")
    elif cv.kind == "min_distance":                 # (A, B): disjoint groups of single atoms, kept as tuples (H102)
        atoms = tuple((g,) if isinstance(g, int) else g for g in (resolve_entry(e, topology) for e in atoms))
        if any(isinstance(a, tuple) for g in atoms for a in g) or set(atoms[0]) & set(atoms[1]):
            raise ValueError(f"CV {cv.name}: min_distance groups must be disjoint lists of single atoms")
    elif cv.kind == "dhenergy":                     # (A,) or (A, B): groups of single atoms, kept as tuples
        atoms = tuple((g,) if isinstance(g, int) else g for g in (resolve_entry(e, topology) for e in atoms))
        q = cv.parameters.get("charges")
        if q is not None and len(q) != sum(len(g) for g in atoms):
            raise ValueError(f"CV {cv.name}: dhenergy charges need one value per atom of A then B "
                             f"({sum(len(g) for g in atoms)})")
    elif cv.kind in FLAT_KINDS:                     # flat atom lists: a "sel:" entry is spliced in (H84)
        flat = []
        for e in atoms:
            r = resolve_entry(e, topology)
            if isinstance(r, tuple) and isinstance(e, str) and e.startswith("sel:"):
                flat.extend(r)
            else:
                flat.append(r)
        atoms = tuple(flat)
    else:
        atoms = tuple(resolve_entry(e, topology) for e in atoms)
    if n_atoms is not None:
        def _flat(e):                                # nested tuples (dihcor / hbond_count terms) flattened
            return [a for x in e for a in _flat(x)] if isinstance(e, tuple) else [e]
        flat = _flat(tuple(atoms))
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
    if cv.kind == "dhenergy" and not dh_pairs(out):
        raise ValueError(f"CV {cv.name}: no non-self pairs")
    return out


def dh_pairs(cv) -> list:
    """dhenergy pairs (spec/cv.py) as (atom_i, atom_j, index of q_i, index of q_j) in the flat A-then-B charge list."""
    if len(cv.atoms) == 1:
        A = cv.atoms[0]
        return [(A[i], A[j], i, j) for i in range(len(A)) for j in range(i + 1, len(A))]
    A, B = cv.atoms
    return [(a, b, i, len(A) + j) for i, a in enumerate(A) for j, b in enumerate(B) if a != b]


def dh_constants(cv) -> tuple:
    """(prefactor kJ/mol nm e^-2, inverse screening length nm^-1), PLUMED DHEnergy's constants."""
    p = cv.parameters
    return 138.935458111 / p["epsilon"], math.sqrt(p["ionic_strength"] / (p["epsilon"] * p["temperature"])) * 502.903741125


def resolve(cvs, topology=None, n_atoms: int | None = None) -> list:
    """Resolve all CVs; checks that combine arguments are CVs of this config. Since 2026-11-20 (docs/design_cvgraph.md
    S6, user decision CG2) an argument may itself be a combine; self references and cycles are refused."""
    out = [resolve_cv(c, topology, n_atoms) for c in cvs]
    combine_order(out)                                  # raises on unknown arguments, self references, cycles
    check_models(out)
    return out


def check_models(cvs) -> None:
    """model / custom CVs are terminal (spec/cv.py): arguments are CVs of this config that are not terminal; nothing
    but biases may use a terminal CV."""
    byname = {c.name: c for c in cvs}
    for c in cvs:
        if c.kind in TERMINAL_KINDS:
            bad = [a for a in c.parameters["args"] if a not in byname]
            if bad:
                raise ValueError(f"CV {c.name}: {c.kind} args {bad} are not CVs of this config")
            nested = [a for a in c.parameters["args"] if byname[a].kind in TERMINAL_KINDS]
            if nested:
                raise ValueError(f"CV {c.name}: {c.kind} args {nested} are models / custom CVs (terminal; "
                                 "a model or custom CV takes other CVs)")
        elif c.kind in DERIVED_KINDS:
            used = [a for a in c.parameters["args"] if a in byname and byname[a].kind in TERMINAL_KINDS]
            if used:
                raise ValueError(f"CV {c.name}: {c.kind} args {used} are model CVs or custom CVs (terminal)")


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
