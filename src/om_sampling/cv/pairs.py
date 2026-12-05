"""Construction-time pair expansion. There is no coordinate-dependent neighbour pruning."""
from itertools import product

from ..spec.cv import CVSpec


def pair_indices(cv):
    """Unique unordered resolved pairs; coordination excludes self pairs, contacts refuses them."""
    if cv.kind == "coordination":
        a, b = (e if isinstance(e, tuple) else (e,) for e in cv.atoms)
        return sorted({tuple(sorted((i, j))) for i, j in product(a, b) if i != j})
    pairs = [tuple(sorted(e)) for e in cv.atoms]
    if any(i == j for i, j in pairs) or len(set(pairs)) != len(pairs):
        raise ValueError(f"CV {cv.name}: {cv.kind} must have unique unordered pairs without self pairs")
    return pairs  # preserve order: weights belong to the declared pairs


def contact_map(name, pairs, *, r0, pbc=True, **switch):
    """One scalar contacts CV per pair, in declaration order (names name0, name1, ...).

    CVSet and biases use scalar slots; these components expose a contact map without changing that ABI.
    """
    pairs = tuple(tuple(p) for p in pairs)
    whole = CVSpec(name, "contacts", pairs, pbc, {"r0": r0, **switch})
    # Validation of resolved duplicate/self pairs also happens in resolve() for selection strings.
    if whole.resolved:
        pair_indices(whole)
    return [CVSpec(f"{name}{i}", "contacts", (p,), pbc, {"r0": r0, **switch}) for i, p in enumerate(pairs)]


def drmsd_cv(name, group_a, group_b, ref_a, ref_b, *, pbc=True, squared=False):
    """docs/design_drmsd.md D1: a drmsd CV over every pair (a, b), a in group_a, b in group_b (PLUMED TYPE=INTER-DRMSD
    with the two groups as the reference's two blocks), the reference distance of each pair taken from reference
    coordinates ref_a[i] / ref_b[j] (nm, rows matching the groups' entries). Pairs in group_a-major order."""
    import numpy as np
    A, B = np.asarray(ref_a, dtype=np.float64), np.asarray(ref_b, dtype=np.float64)
    if A.shape != (len(group_a), 3) or B.shape != (len(group_b), 3):
        raise ValueError(f"drmsd_cv {name}: reference coordinates must be ({len(group_a)}, 3) and ({len(group_b)}, 3)")
    pairs = tuple((a, b) for a in group_a for b in group_b)
    d0 = [float(np.linalg.norm(B[j] - A[i])) for i in range(len(group_a)) for j in range(len(group_b))]
    return CVSpec(name, "drmsd", pairs, pbc, {"reference": d0, "squared": bool(squared)})
