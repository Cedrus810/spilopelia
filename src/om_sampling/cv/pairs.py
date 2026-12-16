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


def drmsd_reference(name, atoms, ref_xyz, *, lower=0.0, upper=float("inf"), type="drmsd", blocks=None, pbc=True,
                    squared=False):
    """PLUMED DRMSD REFERENCE=pdb LOWER_CUTOFF UPPER_CUTOFF TYPE=DRMSD | INTRA-DRMSD | INTER-DRMSD as an explicit
    drmsd CV (2026-12-16, TODOLIST 1215 H117). atoms: the System indices of the reference's atoms (PDB order); ref_xyz
    (n, 3) nm; blocks: the end indices (exclusive, increasing, last = n) of the reference's molecules (PLUMED: the
    TER-separated atom blocks; None = one block). Pairs as PLUMED (colvar/DRMSD.cpp): drmsd every i < j; intra-drmsd
    within each block; inter-drmsd between every two blocks; kept when lower < d0 < upper (strict, d0 the plain
    reference distance, no periodic image)."""
    import numpy as np
    X = np.asarray(ref_xyz, dtype=np.float64)
    n = len(atoms)
    if X.shape != (n, 3):
        raise ValueError(f"drmsd_reference {name}: ref_xyz must be ({n}, 3)")
    ends = list(blocks) if blocks is not None else [n]
    if not ends or ends[-1] != n or any(b <= a for a, b in zip([0] + ends[:-1], ends)):
        raise ValueError(f"drmsd_reference {name}: blocks are increasing end indices ending at {n}")
    starts = [0] + ends[:-1]
    t = str(type).lower()
    cand = []
    if t == "drmsd":
        cand = [(i, j) for i in range(n - 1) for j in range(i + 1, n)]
    elif t == "intra-drmsd":
        cand = [(i, j) for a, b in zip(starts, ends) for i in range(a + 1, b) for j in range(a, i)]
    elif t == "inter-drmsd":
        cand = [(i, j) for bi in range(1, len(ends)) for bj in range(bi)
                for i in range(starts[bi], ends[bi]) for j in range(starts[bj], ends[bj])]
    else:
        raise ValueError(f"drmsd_reference {name}: type must be drmsd, intra-drmsd or inter-drmsd")
    pairs, d0 = [], []
    for i, j in cand:
        d = float(np.linalg.norm(X[i] - X[j]))
        if lower < d < upper:
            pairs.append((atoms[i], atoms[j]))
            d0.append(d)
    if not pairs:
        raise ValueError(f"drmsd_reference {name}: no pair with {lower} < d0 < {upper}")
    return CVSpec(name, "drmsd", tuple(pairs), pbc, {"reference": d0, "squared": bool(squared)})
