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
        raise ValueError(f"CV {cv.name}: contacts must have unique unordered pairs without self pairs")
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
