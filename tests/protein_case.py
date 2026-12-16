"""Synthetic two-chain protein for the gyrate / position / secondary-structure CV tests (no external system,
no GPU): chain A = 10 ALA + GLY + 3 SER, chain B = 8 VAL, five atoms per residue (N CA CB C O; the GLY residue
carries HA2 in the CB slot, as PLUMED MOLINFO). Frames are clustered random coils inside a 6 nm orthorhombic box,
so every chain and every pair stays far inside half a box and the minimum-image / chaining semantics are
unambiguous."""
from types import SimpleNamespace

import numpy as np

BOX = np.eye(3) * 6.0
N_RES_A, N_RES_B = 14, 8


def topology():
    import openmm.app as app

    top = app.Topology()

    def add_chain(resnames):
        chain = top.addChain()
        for resname in resnames:
            res = top.addResidue(resname, chain)
            for name, el in (("N", 7), ("CA", 6), ("CB", 6), ("C", 6), ("O", 8)):
                top.addAtom(name, app.Element.getByAtomicNumber(el), res)

    add_chain(["ALA"] * 10 + ["GLY"] + ["SER"] * 3)
    for a in list(top.residues())[10].atoms():
        if a.name == "CB":
            a.name = "HA2"        # GLY: HA2 stands in the CB position
    add_chain(["VAL"] * 8)
    return top


def load(seed: int = 0, n_frames: int = 4):
    from openmm import unit

    top = topology()
    masses = np.array([a.element.mass.value_in_unit(unit.dalton) for a in top.atoms()])
    rng = np.random.default_rng(seed)
    frames = rng.normal(scale=0.35, size=(n_frames, top.getNumAtoms(), 3))
    return SimpleNamespace(topology=top, masses=masses, frames=frames, box=BOX,
                           n_atoms=top.getNumAtoms())


def cvs():
    """The battery: both gyrate weightings, atom and group positions, alpharmsd of every type and both residue
    selections, antibetarmsd styles with / without the strands cutoff, parabetarmsd (three types, both styles)."""
    from om_sampling.cv import position_cv, resolve
    from om_sampling.spec import CVSpec

    specs = [
        CVSpec("rg", "gyrate", tuple(range(0, 55, 2)), True, {}),
        CVSpec("rgm", "gyrate", tuple(range(1, 40)), True, {"center": "mass"}),
        *position_cv("p", 3),
        CVSpec("pg", "position", ((0, 1, 2),), True, {"component": "z"}),
        CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"}),
        CVSpec("ao", "alpharmsd", (), True, {"type": "optimal", "residues": "all"}),
        CVSpec("as", "alpharmsd", (), True, {"type": "simple", "residues": "all"}),
        CVSpec("ae", "alpharmsd", (), True, {"type": "drmsd", "residues": tuple(range(10))}),
        CVSpec("ab", "antibetarmsd", (), True, {"type": "drmsd", "residues": "all"}),
        CVSpec("abo", "antibetarmsd", (), True, {"type": "optimal", "residues": "all", "strands_cutoff": 1.0}),
        CVSpec("abi", "antibetarmsd", (), True, {"type": "drmsd", "residues": "all", "style": "intra"}),
        # parabetarmsd 2026-12-16 (TODOLIST 1215 H98)
        CVSpec("pb", "parabetarmsd", (), True, {"type": "drmsd", "residues": "all"}),
        CVSpec("pbo", "parabetarmsd", (), True, {"type": "optimal", "residues": "all", "strands_cutoff": 1.0}),
        CVSpec("pbi", "parabetarmsd", (), True, {"type": "simple", "residues": "all", "style": "intra"}),
    ]
    return specs


def resolved(protein):
    from om_sampling.cv import resolve

    return resolve(cvs(), protein.topology, protein.n_atoms)
