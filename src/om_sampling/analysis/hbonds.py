"""Hydrogen-bond occupancy over a trajectory, Baker-Hubbard criterion (2026-12-16, TODOLIST 1215 H99). MDTraj.

    PYTHONPATH=src python -m om_sampling.analysis.hbonds TRAJ --top PDB [--sel "sel:not_water" (default all atoms)]
        [--sel2 "sel:resname LIG"] [--min-occ 0.1] [--stride 1] [--out hbonds.json]

Baker & Hubbard (Prog. Biophys. Mol. Biol. 44, 97 (1984)) as MDTraj baker_hubbard: a donor D-H (D = N or O bonded to
H) and an acceptor A (N or O, A != D) are H-bonded in a frame when |H-A| < 0.25 nm and the D-H...A angle > 120 deg
(minimum image when the trajectory has a box). Candidates: every D-H with D (and so H) in --sel and every A in --sel2
(default --sel); with --sel2 also the reverse direction (D in --sel2, A in --sel). Output per H-bond with occupancy
>= --min-occ: donor / hydrogen / acceptor atoms (index + residue:name), occupancy (fraction of frames); plus the
number of H-bonds per frame (all candidates). Needs bonds in the topology (PDB CONECT or standard residues). No
conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

HA_CUT, ANGLE_CUT = 0.25, 2.0 * np.pi / 3.0           # MDTraj baker_hubbard defaults (nm, rad)


def _sel(t, s):
    if s is None:
        return set(range(t.n_atoms))
    from ..cv.selection import resolve_entry
    g = resolve_entry(s, t.topology.to_openmm())
    return set(int(x) for x in (g if isinstance(g, tuple) else (g,)))


def candidates(top, donors_from, acceptors_from):
    """[(D, H, A)] with D-H a polar bond (D in N / O) and A an N / O != D."""
    polar = {"N", "O"}
    dh = []
    for b in top.bonds:
        a1, a2 = b[0], b[1]
        for d, h in ((a1, a2), (a2, a1)):
            if h.element is not None and h.element.symbol == "H" and d.element is not None \
                    and d.element.symbol in polar and d.index in donors_from:
                dh.append((d.index, h.index))
    acc = [a.index for a in top.atoms if a.element is not None and a.element.symbol in polar
           and a.index in acceptors_from]
    return [(d, h, a) for d, h in dh for a in acc if a != d]


def occupancy(t, trip):
    """(n_frames, n_triplets) bool: H-bond present."""
    import mdtraj as md
    if not trip:
        return np.zeros((t.n_frames, 0), dtype=bool)
    trip = np.asarray(trip)
    pbc = t.unitcell_vectors is not None
    ha = md.compute_distances(t, trip[:, [1, 2]], periodic=pbc)
    ang = md.compute_angles(t, trip, periodic=pbc)
    return (ha < HA_CUT) & (ang > ANGLE_CUT)


def run(traj, top, sel=None, sel2=None, min_occ=0.1, stride=1) -> dict:
    import mdtraj as md
    t = md.load(traj, top=top, stride=stride)
    s1 = _sel(t, sel)
    s2 = _sel(t, sel2) if sel2 else s1
    trip = candidates(t.topology, s1, s2)
    if sel2:
        trip += [x for x in candidates(t.topology, s2, s1) if x not in set(trip)]
    on = occupancy(t, trip)
    occ = on.mean(axis=0) if on.shape[1] else np.zeros(0)
    order = np.argsort(-occ, kind="stable")

    def lab(i):
        a = t.topology.atom(int(i))
        return f"{a.residue.name}{a.residue.resSeq}:{a.name}"

    rows = [{"donor": int(trip[k][0]), "hydrogen": int(trip[k][1]), "acceptor": int(trip[k][2]),
             "label": f"{lab(trip[k][0])}-{lab(trip[k][1])}...{lab(trip[k][2])}", "occupancy": float(occ[k])}
            for k in order if occ[k] >= min_occ]
    return {"frames": int(t.n_frames), "candidates": len(trip), "criterion": {"h_acceptor_nm": HA_CUT,
            "angle_deg": 120.0}, "hbonds": rows, "count_per_frame": on.sum(axis=1).astype(int).tolist()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--sel", default=None)
    ap.add_argument("--sel2", default=None)
    ap.add_argument("--min-occ", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = run(a.traj, a.top, a.sel, a.sel2, a.min_occ, a.stride)
    if a.out:
        open(a.out, "w").write(json.dumps(r, indent=1) + "\n")
    else:
        for h in r["hbonds"]:
            print(f"{h['occupancy']:.3f}  {h['label']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
