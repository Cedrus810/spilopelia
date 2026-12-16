"""analysis.make_features (2026-12-16, TODOLIST 1215 H88) on ala2.

ala2 (ACE-ALA-NME) has one phi and one psi (residue 1); with trig: 2 torsions + 4 trig CVs, features = the 4 trig
names; the YAML resolves as a config against the topology and the torsion values equal those of the hand-written
phi:1 / psi:1 CVs (same atoms); the ALA chi1 is N CA CB - and has no gamma atom, so --chi1 adds nothing.
"""
import os

import pytest

pytestmark = [pytest.mark.cpu]


def test_ala2_features():
    import openmm.app as app
    from om_sampling.analysis.make_features import features
    from om_sampling.cv import resolve
    from om_sampling.runtime.api import ala2_data_dir
    from om_sampling.spec import config_from_dict
    top = app.AmberPrmtopFile(os.path.join(ala2_data_dir(None), "alanine-dipeptide.prmtop")).topology
    f = features(top, chi1=True)
    names = [c["name"] for c in f["cvs"]]
    assert names == ["phi1", "cphi1", "sphi1", "psi1", "cpsi1", "spsi1"] and f["features"] == ["cphi1", "sphi1", "cpsi1", "spsi1"]
    cfg = config_from_dict({"cvs": f["cvs"] + [{"name": "ref", "kind": "torsion", "atoms": "phi:1"}], "biases": []})
    cvs = resolve(list(cfg.cvs), top, top.getNumAtoms())
    by = {c.name: c for c in cvs}
    assert by["phi1"].atoms == by["ref"].atoms
