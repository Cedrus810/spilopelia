"""Spec validation and topology resolution of the gyrate / position / secondary-structure CVs
(docs/cv_gyrate_position_secondary.md): segment construction against PLUMED's rules (windows, styles, GLY HA2,
terminal groups, short runs), and fail-closed spec errors."""


import pytest

import protein_case
from om_sampling.cv.selection import resolve, resolve_cv
from om_sampling.spec import CVSpec

pytestmark = [pytest.mark.cpu]

def test_segments_match_plumed_construction(protein):
    """A: 14 residues -> 9 alpha windows; B: 8 -> 3. Antibeta intra: sum(14-7..1) + 1 = 29; inter: 12 * 6 = 72."""
    out = resolve(protein_case.cvs(), protein.topology, protein.n_atoms)
    segs = {c.name: len(c.parameters["segments"]) for c in out if c.kind in ("alpharmsd", "antibetarmsd")}
    assert segs == {"a": 12, "ao": 12, "as": 12, "ae": 5, "ab": 101, "abo": 101, "abi": 29}
    for c in out:
        if c.kind in ("alpharmsd", "antibetarmsd"):
            assert all(len(seg) == 30 and len(set(seg)) == 30 for seg in c.parameters["segments"])


def test_gly_uses_ha2_and_explicit_runs_split(protein):
    top = protein.topology
    gl = list(top.residues())[10]
    out = resolve_cv(CVSpec("g", "alpharmsd", (), True, {"type": "drmsd", "residues": tuple(range(12))}), top)
    # residues 0..11 = 12 residues -> 7 windows; window 5 covers residues 5..10 and contains GLY's atoms
    assert len(out.parameters["segments"]) == 7
    seg = out.parameters["segments"][5]
    gl_atoms = [a.index for a in gl.atoms()]
    assert [a for a in seg if a in gl_atoms] == gl_atoms
    # a gap (residues 0 and 2) splits into two runs, each too short for alpharmsd
    with pytest.raises(ValueError, match="run starting at residue 0 has 1 residues"):
        resolve_cv(CVSpec("g", "alpharmsd", (), True, {"type": "drmsd", "residues": (0, 2)}), top)


def test_terminal_groups_and_unknown_residues():
    import openmm.app as app

    top = app.Topology()
    chain = top.addChain()
    for resname in ("ACE", "ALA", "SER", "VAL", "ILE", "LEU", "LYS", "NME"):
        res = top.addResidue(resname, chain)
        for name, el in (("N", 7), ("CA", 6), ("CB", 6), ("C", 6), ("O", 8)):
            top.addAtom(name, app.Element.getByAtomicNumber(el), res)
    water = top.addResidue("HOH", chain)
    top.addAtom("O", app.Element.getByAtomicNumber(8), water)
    # "all" trims ACE/NME at the ends and ignores the trailing water -> 6 residues -> 1 window
    out = resolve_cv(CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"}), top)
    assert len(out.parameters["segments"]) == 1
    with pytest.raises(ValueError, match="residue 0 appears to be a terminal group"):
        resolve_cv(CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": (0, 2, 4)}), top)
    with pytest.raises(ValueError, match="residue 8 \\(HOH\\) is not recognized as protein"):
        resolve_cv(CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": (8, 1, 2, 3, 4, 5, 6)}), top)


def test_missing_backbone_atom():
    """Its own topology: the mutation must not leak into the shared session fixture."""
    import openmm.app as app

    top = app.Topology()
    chain = top.addChain()
    for _ in range(6):
        res = top.addResidue("ALA", chain)
        for name, el in (("N", 7), ("CA", 6), ("CB", 6), ("C", 6), ("O", 8)):
            top.addAtom(name, app.Element.getByAtomicNumber(el), res)
    res = list(top.residues())[3]
    for a in list(res.atoms()):
        if a.name == "CB":
            res._atoms.remove(a)          # openmm Topology has no public atom removal
            break
    with pytest.raises(ValueError, match="residue 3.*atoms named 'CB'"):
        resolve_cv(CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"}), top)


@pytest.mark.parametrize("kwargs,match", [
    (dict(kind="gyrate", atoms=(0, 1), parameters={"center": "bogus"}), "center must be"),
    (dict(kind="gyrate", atoms=(), parameters={}), "list of single atoms"),
    (dict(kind="gyrate", atoms=((0, 1), 2), parameters={}), "not groups"),
    (dict(kind="gyrate", atoms=(0, 1), parameters={"r0": 1.0}), "unknown parameters"),
    (dict(kind="position", atoms=(0,), parameters={}), "component"),
    (dict(kind="position", atoms=(0, 1), parameters={"component": "x"}), "exactly one atom"),
    (dict(kind="alpharmsd", atoms=(), parameters={}), "type must be given explicitly"),
    (dict(kind="alpharmsd", atoms=(), parameters={"type": "bogus", "residues": "all"}), "type must be"),
    (dict(kind="alpharmsd", atoms=(), parameters={"type": "drmsd"}), "residues"),
    (dict(kind="alpharmsd", atoms=(), parameters={"type": "drmsd", "residues": (2, 2)}), "unique"),
    (dict(kind="alpharmsd", atoms=(), parameters={"type": "drmsd", "residues": "all", "style": "intra"}),
     "unknown parameters"),
    (dict(kind="alpharmsd", atoms=(), parameters={"type": "drmsd", "residues": "all", "r_0": 0.0}), "r_0"),
    (dict(kind="alpharmsd", atoms=(), parameters={"type": "drmsd", "residues": "all", "nn": 12, "mm": 12}),
     "nn < mm"),
    (dict(kind="antibetarmsd", atoms=(), parameters={"type": "drmsd", "residues": "all", "style": "bogus"}),
     "style"),
    (dict(kind="antibetarmsd", atoms=(), parameters={"type": "drmsd", "residues": "all", "strands_cutoff": -1}),
     "strands_cutoff"),
])
def test_spec_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        CVSpec("x", pbc=True, **kwargs)


def test_out_of_range_atoms_and_topology_required(protein):
    bad = CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"})
    with pytest.raises(ValueError, match="needs a topology"):
        resolve_cv(bad, None)
    with pytest.raises(ValueError, match="out of range"):
        resolve_cv(bad, protein.topology, n_atoms=10)


def test_to_dict_roundtrip(protein):
    out = resolve(protein_case.cvs(), protein.topology, protein.n_atoms)
    from om_sampling.spec import config_from_dict

    d = {"cvs": [c.to_dict() for c in out]}
    again = config_from_dict(d)
    assert [c.name for c in again.cvs] == [c.name for c in out]
    ss = [c for c in again.cvs if c.kind in ("alpharmsd", "antibetarmsd")]
    assert all(c.parameters["segments"] and c.resolved for c in ss)
