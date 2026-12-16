"""Native-contact pairs for the native_q CV (spec/cv.py; Best, Hummer & Eaton, PNAS 110, 17874 (2013)); 2026-12-16,
TODOLIST 1215 H43. Plain numpy + an openmm.app Topology.

native_pairs(topology, positions_nm, residues=None, cutoff=0.45, min_separation=4, box=None) -> (pairs, r0): heavy
atoms (element not hydrogen) of residues i, j with |i - j| >= min_separation (the paper's "more than three residues
apart") closer than cutoff nm in the reference positions (minimum image when box, a (3,3) nm array, is given);
`residues` restricts to those Residue.index values. Returns the pairs as ((a, b), ...) with a < b and their distances,
ready for CVSpec(name, "native_q", pairs, pbc, {"reference": r0}).
"""
from __future__ import annotations

import numpy as np


def native_pairs(topology, positions_nm, residues=None, cutoff: float = 0.45, min_separation: int = 4, box=None):
    from .reference import mic
    x = np.asarray(positions_nm, dtype=np.float64)
    keep = None if residues is None else set(int(r) for r in residues)
    heavy = [(a.index, a.residue.index) for a in topology.atoms()
             if (a.element is None or a.element.symbol != "H") and (keep is None or a.residue.index in keep)]
    pairs, r0 = [], []
    for i in range(len(heavy)):
        a, ra = heavy[i]
        for b, rb in heavy[i + 1:]:
            if abs(ra - rb) < min_separation:
                continue
            d = x[b] - x[a]
            r = float(np.linalg.norm(mic(d, np.asarray(box, dtype=np.float64)) if box is not None else d))
            if r < cutoff:
                pairs.append((min(a, b), max(a, b)))
                r0.append(r)
    return tuple(pairs), tuple(r0)
