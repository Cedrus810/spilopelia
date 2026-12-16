""""sel:" atom selections (2026-12-16, TODOLIST 1215 H84) on the ala2 topology.

Each selection equals the same atoms picked by hand from the topology; "sel:" inside a group list is spliced in; a
flat-list CV (gyrate) takes a selection as its whole atom list; a bridge CV's K group from "sel:water name=O"; an
empty selection and an unknown key are refused.
"""
import os

import pytest

pytestmark = [pytest.mark.cpu]


@pytest.fixture(scope="module")
def top():
    import openmm.app as app
    from om_sampling.runtime.api import ala2_data_dir
    return app.AmberPrmtopFile(os.path.join(ala2_data_dir(None), "alanine-dipeptide.prmtop")).topology


def test_select(top):
    from om_sampling.cv.selection import resolve_entry, select
    atoms = list(top.atoms())
    wat_o = tuple(a.index for a in atoms if a.residue.name == "HOH" and a.name == "O")
    assert select(top, "resname=HOH,WAT name=O") == wat_o == select(top, "water name=O")
    heavy_solute = tuple(a.index for a in atoms if a.residue.index <= 2 and a.element.symbol != "H")
    assert select(top, "resid=0-2 heavy") == heavy_solute == select(top, "not_water element=C,N,O")
    assert resolve_entry("sel:index=4", top) == 4
    assert resolve_entry([0, "sel:index=5-6"], top) == (0, 5, 6)
    with pytest.raises(ValueError, match="selects no atom"):
        select(top, "resname=XYZ")
    with pytest.raises(ValueError, match="unknown key"):
        select(top, "chain=A")


def test_in_cvs(top):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    cvs = resolve([CVSpec("rg", "gyrate", ("sel:resid=0-2 heavy",), True, {}),
                   CVSpec("br", "bridge", ("sel:resid=0 name=O", "sel:resid=2 name=N", "sel:water name=O"), True,
                          {"r0": 0.35})], top, top.getNumAtoms())
    heavy = tuple(a.index for a in top.atoms() if a.residue.index <= 2 and a.element.symbol != "H")
    assert cvs[0].atoms == heavy
    A, B, K = cvs[1].atoms
    assert len(A) == 1 and len(B) == 1 and len(K) == sum(1 for r in top.residues() if r.name == "HOH")


def test_rest2_alchemy_sel(tmp_path, top):
    """H85: rest2 solute_atoms / alchemy ligand_atoms as "sel:" strings select the same atoms as the residue form."""
    from om_sampling.cv.selection import select
    from om_sampling.runtime.rest2 import _ladder
    from om_sampling.spec import config_from_dict
    base = {"cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}], "biases": []}
    c1 = config_from_dict(dict(base, rest2={"lambdas": [1.0, 0.8], "solute_residues": [0, 1, 2], "exchange_every": 10}))
    c2 = config_from_dict(dict(base, rest2={"lambdas": [1.0, 0.8], "solute_atoms": "sel:not_water", "exchange_every": 10}))
    assert _ladder(c1, top)[1] == _ladder(c2, top)[1] == list(select(top, "resid=0-2"))


def test_prep_restrain_sel(top):
    """H86: prep.restrain as a "sel:" string; "sel:not_water heavy" = the default heavy mode on ala2."""
    from om_sampling.runtime.prep import _restrained
    assert _restrained(top, "sel:not_water heavy") == _restrained(top, "heavy") and len(_restrained(top, "heavy")) == 10
    assert _restrained(top, "sel:resid=1 name=CA") == [a.index for a in top.atoms() if a.residue.index == 1 and a.name == "CA"]
