"""Parameters of the ligand_pose CV from a structure: the reference pose in the receptor frame and the ligand's symmetry (2026-12-23, TODOLIST 17).

    PYTHONPATH=src python -m om_sampling.cv.pose PDB --receptor E1 E2 E3 --ligand "sel:resname=LIG heavy" [--name pose] [--no-symmetry]

E1 E2 E3: the three receptor points (cv.selection entries): origin, a point along the axis, a third one that fixes the turn about it. Prints the YAML of the
CV entries rmsd, axial and radial. permutations = all relabellings of the ligand atoms that keep elements and bonds (needs CONECT records for the
ligand): two-fold rings, carboxylates, symmetric ligands. Leave hydrogens out: every methyl group multiplies the number by 6 (refused above 1000). Bonds and elements only: exchanging
two groups at a prochiral centre counts as a symmetry although no rotation does it."""
from __future__ import annotations

import argparse
import sys

import numpy as np

COMPONENTS = ("axial", "radial", "cosine", "cosine2", "rmsd", "msd")
MAX_PERMUTATIONS = 1000


def frame(p, box, mic):
    """(origin, 3 x 3 with the unit vectors as rows) of three points"""
    a, b = mic(p[1] - p[0], box), mic(p[2] - p[0], box)
    e1 = a / np.linalg.norm(a)
    n = np.cross(e1, b)
    e3 = n / np.linalg.norm(n)
    return p[0], np.array([e1, np.cross(e3, e1), e3])


def local(points, ligand, box, mic) -> np.ndarray:
    """ligand coordinates (made whole by chaining) in the frame of the three points, the image of its centre nearest to the origin"""
    o, E = frame(points, box, mic)
    y = [np.zeros(3)]
    for q, r in zip(ligand, ligand[1:]):
        y.append(y[-1] + mic(r - q, box))
    y = np.array(y)
    c = mic(ligand[0] + y.mean(0) - o, box)
    return (y - y.mean(0) + c) @ E.T


def symmetries(elements, bonds, limit=MAX_PERMUTATIONS) -> list:
    """all permutations p with element[p[k]] == element[k] that map bonds onto bonds, the identity first"""
    n = len(elements)
    adj = [set() for _ in range(n)]
    for i, j in bonds:
        adj[i].add(j)
        adj[j].add(i)
    colour = list(elements)                                   # refine by the neighbours' colours until stable
    while True:
        new = [(colour[i], tuple(sorted(str(colour[j]) for j in adj[i]))) for i in range(n)]
        ids = {c: k for k, c in enumerate(sorted(set(new), key=str))}
        new = [ids[c] for c in new]
        if len(set(new)) == len(set(colour)):
            break
        colour = new
    order, seen = [], set()                                   # neighbours first: a wrong choice fails early
    for s in range(n):
        stack = [s]
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                order.append(i)
                stack += sorted(adj[i] - seen)
    out, p, used = [], [-1] * n, [False] * n

    def place(k):
        if k == n:
            out.append(list(p))
            if len(out) > limit:
                raise ValueError(f"more than {limit} symmetry permutations: leave out the hydrogens or give permutations by hand")
            return
        i = order[k]
        for q in range(n):
            if used[q] or colour[q] != colour[i] or any(p[j] >= 0 and p[j] not in adj[q] for j in adj[i]):
                continue
            p[i], used[q] = q, True
            place(k + 1)
            p[i], used[q] = -1, False
    place(0)
    out.sort(key=lambda v: v != list(range(n)))
    return out


def entries(pdb, receptor, ligand, name="pose", symmetry=True) -> list:
    import openmm.app as app
    import openmm.unit as u

    from .reference import mic, point
    from .selection import resolve_entry
    f = app.PDBFile(pdb)
    x = np.array(f.getPositions(asNumpy=True).value_in_unit(u.nanometer), dtype=np.float64)
    bv = f.topology.getPeriodicBoxVectors()
    box = None if bv is None else np.array([[v.x, v.y, v.z] for v in bv.value_in_unit(u.nanometer)])
    image = (lambda d, _: d) if box is None else mic
    pts = [resolve_entry(e, f.topology) for e in receptor]
    lig = resolve_entry(ligand, f.topology)
    lig = lig if isinstance(lig, tuple) else (lig,)
    ref = local([point(p, x, box, None, "geometric", box is not None) for p in pts], x[list(lig)], box, image)
    par = {"reference": np.round(ref, 6).tolist()}
    if symmetry:
        at, k = list(f.topology.atoms()), {a: i for i, a in enumerate(lig)}
        bonds = [(k[b[0].index], k[b[1].index]) for b in f.topology.bonds() if b[0].index in k and b[1].index in k]
        if len(lig) > 1 and not bonds:
            raise ValueError("the PDB has no bonds for the ligand (CONECT): add them or use --no-symmetry")
        s = symmetries([at[a].element.symbol for a in lig], bonds)
        if len(s) > 1:
            par["permutations"] = s
    atoms = [list(p) if isinstance(p, tuple) else p for p in pts] + [list(lig)]
    return [{"name": name, "kind": "ligand_pose", "atoms": atoms, "component": "rmsd", **par}] + \
        [{"name": name + c, "kind": "ligand_pose", "atoms": atoms, "component": c} for c in ("axial", "radial")]


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pdb")
    ap.add_argument("--receptor", nargs=3, required=True)
    ap.add_argument("--ligand", required=True)
    ap.add_argument("--name", default="pose")
    ap.add_argument("--no-symmetry", action="store_true")
    a = ap.parse_args(argv)
    rec = [int(e) if e.isdigit() else e for e in a.receptor]
    yaml.safe_dump({"cvs": entries(a.pdb, rec, a.ligand, a.name, not a.no_symmetry)}, sys.stdout, sort_keys=False, default_flow_style=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
