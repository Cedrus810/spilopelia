"""Hydrogen mass repartitioning (docs/design_hmr.md, 2026-12-07): the masses equal OpenMM's own
createSystem(hydrogenMass=...) bit for bit on ala2 (rigid waters untouched), energies / forces are unchanged, and the api
runs ala2 with run.hydrogen_mass_amu at 4 fs and records it in run.json."""
import json
import os

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]

H_MASS = 3.024


def _ala2(**kw):
    import openmm.app as app
    import openmm.unit as u
    from om_sampling.runtime.api import ala2_data_dir
    d = ala2_data_dir()
    prmtop = app.AmberPrmtopFile(os.path.join(d, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "alanine-dipeptide.crd"))
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                 constraints=app.HBonds, **kw)
    return system, prmtop.topology, crd


def test_masses_equal_openmm_createsystem():
    import openmm.unit as u
    from om_sampling.runtime.hmr import repartition_hydrogen_mass
    ours, topology, _ = _ala2()
    ref, _, _ = _ala2(hydrogenMass=H_MASS * u.dalton)
    rep = repartition_hydrogen_mass(ours, topology, H_MASS)
    m_ours = np.array([ours.getParticleMass(i).value_in_unit(u.dalton) for i in range(ours.getNumParticles())])
    m_ref = np.array([ref.getParticleMass(i).value_in_unit(u.dalton) for i in range(ref.getNumParticles())])
    assert np.array_equal(m_ours.view(np.uint64), m_ref.view(np.uint64))
    n_water_h = sum(1 for r in topology.residues() if r.name == "HOH" for a in r.atoms() if a.element.symbol == "H")
    assert rep["skipped_rigid"] == n_water_h > 0
    print(f"\n  {rep['hydrogens']} hydrogens repartitioned, {rep['skipped_rigid']} water hydrogens skipped, "
          f"lightest heavy atom {rep['min_heavy_mass_amu']:.3f} amu; masses == createSystem(hydrogenMass) bitwise")


def test_energy_forces_unchanged():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.hmr import repartition_hydrogen_mass
    base, topology, crd = _ala2()
    hmr = mm.XmlSerializer.clone(base)
    repartition_hydrogen_mass(hmr, topology, H_MASS)
    out = []
    for system in (base, hmr):
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        ctx.setPositions(crd.positions)
        st = ctx.getState(getEnergy=True, getForces=True)
        out.append((st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                    st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
    assert out[0][0] == out[1][0] and np.array_equal(out[0][1], out[1][1])


def test_api_ala2_hmr_4fs(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "biases": [{"name": "us", "kind": "harmonic", "cvs": ["phi"], "kappa": 60.0, "at": 0.0}],
           "run": {"steps": 20, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.004, "seed": 20261207,
                   "hydrogen_mass_amu": H_MASS, "minimize": {"tolerance": 10.0, "max_steps": 100}}}
    d = tmp_path / "ala2_hmr"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    rows = [l.split() for l in open(d / "colvar.dat") if not l.startswith("#")]
    assert len(rows) == 3 and all(np.isfinite(float(r[-1])) for r in rows)
    rec = json.load(open(d / "run.json"))["records"][0]["run"]
    assert rec["hydrogen_mass_amu"] == H_MASS and rec["hmr"]["hydrogens"] > 0
