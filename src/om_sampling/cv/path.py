"""PATHMSD components as scalar CVs (docs/rmsd_path.md)."""
from ..spec.cv import CVSpec


def path_cv(name, atoms=(), *, lam, frames=None, reference_pdb=None, align=None, displace=None, pbc=True):
    """[<name>s, <name>z]: PLUMED PATHMSD progress s (1..N) and distance z (nm^2) for the same frames.

    The CV ABI holds one scalar per CV; CVSet computes the frames' MSDs once for both components.
    """
    p = {"lambda": lam}
    if frames is not None:
        p["frames"] = frames
    if reference_pdb is not None:
        p["reference_pdb"] = reference_pdb
    if align is not None:
        p["align"] = align
    if displace is not None:
        p["displace"] = displace
    return [CVSpec(f"{name}{c}", "pathmsd", tuple(atoms), pbc, dict(p, component=c)) for c in ("s", "z")]
