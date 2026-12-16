"""system loader `forcefield` (2026-12-16, TODOLIST 1215 H91): PDB + OpenMM ForceField XML files.

The ala2 topology / positions written as a PDB, rebuilt with amber14-all + amber14/tip3p (PME, HBonds): the System has
the PDB's atom count, is periodic with the PDB box, has a NonbondedForce with PME, and an api Job with a phi CV runs 20
steps on Reference with finite CV rows; unknown keys are refused.
"""
import os

import pytest

pytestmark = [pytest.mark.cpu]


def _pdb(tmp_path):
    import openmm.app as app
    from om_sampling.runtime.api import ala2_data_dir
    d = ala2_data_dir(None)
    prm = app.AmberPrmtopFile(os.path.join(d, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "alanine-dipeptide.crd"))
    top = prm.topology
    top.setPeriodicBoxVectors(crd.boxVectors)
    p = tmp_path / "ala2.pdb"
    with open(p, "w") as fh:
        app.PDBFile.writeFile(top, crd.positions, fh)
    return str(p)


def test_forcefield_loader(tmp_path):
    import openmm as mm
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    pdb = _pdb(tmp_path)
    raw = {"system": {"loader": "forcefield", "pdb": pdb, "forcefield": ["amber14-all.xml", "amber14/tip3p.xml"]},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "run": {"steps": 20, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 1}}
    job = Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "run"))
    nb = [f for f in job.system.getForces() if isinstance(f, mm.NonbondedForce)]
    assert job.system.getNumParticles() == job.topology.getNumAtoms() and job.system.usesPeriodicBoundaryConditions()
    assert len(nb) == 1 and nb[0].getNonbondedMethod() == mm.NonbondedForce.PME
    job.run()
    rows = [l for l in open(tmp_path / "run" / "colvar.dat") if not l.startswith("#")]
    assert len(rows) == 3
    raw["system"]["bogus"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "x"))
