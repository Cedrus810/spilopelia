"""runtime.build (2026-12-16, TODOLIST 1215 H92): Modeller solvation from a raw PDB.

ala2 solute only (ACE-ALA-NME, 22 atoms, waters stripped) -> a 2.5 nm cubic box of tip3p with 0.15 M NaCl: the
solvated PDB holds the 22 solute atoms first, waters and ions were added (equal Na+ / Cl- for a neutral solute), the
box is 2.5 nm, system.xml has one particle per atom; the outputs load through the openmm_xml loader into an api Job
that runs 10 steps (Reference, no minimization: an unbounded Reference minimization of 1449 atoms takes minutes);
a second build with the same seed gives the same PDB (Modeller's ion placement is seeded).
"""
import json
import os

import pytest

pytestmark = [pytest.mark.cpu]


def _solute_pdb(tmp_path):
    import openmm.app as app
    from om_sampling.runtime.api import ala2_data_dir
    d = ala2_data_dir(None)
    prm = app.AmberPrmtopFile(os.path.join(d, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "alanine-dipeptide.crd"))
    m = app.Modeller(prm.topology, crd.positions)
    m.delete([r for r in m.topology.residues() if r.name == "HOH"])
    p = tmp_path / "solute.pdb"
    with open(p, "w") as fh:
        app.PDBFile.writeFile(m.topology, m.positions, fh)
    return str(p)


def test_build(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.build import run
    from om_sampling.spec import config_from_dict
    pdb = _solute_pdb(tmp_path)
    r = run(pdb, str(tmp_path / "b"), box_nm=2.5, ionic_strength=0.15)
    print(f"  build: {json.dumps({k: r[k] for k in ('atoms', 'waters', 'ions')})}")
    assert r["waters"] > 100 and abs(r["box_nm"][0][0] - 2.5) < 1e-9
    ions = r["ions"]
    assert len(ions) == 2 and len(set(ions.values())) == 1 and list(ions.values())[0] >= 1
    raw = {"system": {"loader": "openmm_xml", "system": str(tmp_path / "b" / "system.xml"),
                      "pdb": str(tmp_path / "b" / "solvated.pdb")},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "run": {"steps": 10, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.0005, "seed": 1}}
    Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "run")).run()
    run(pdb, str(tmp_path / "b2"), box_nm=2.5, ionic_strength=0.15)
    assert open(tmp_path / "b" / "solvated.pdb").read() == open(tmp_path / "b2" / "solvated.pdb").read()
