"""runtime.alchemy (2026-12-16, TODOLIST 1215 H61): alchemical decoupling via parameter offsets + softcore LJ.

ala2 in water, no cutoffs (amber loader, NoCutoff, Reference), ligand = residues 0-2:
  * full coupling (alch_e1 0, alch_vdw 1): the energy equals the unmodified System's (exceptions for the intramolecular
    pairs are plain Coulomb / LJ, as NoCutoff is): tolerance 1e-9 relative (double precision sums in another order;
    measured difference printed);
  * fully decoupled (alch_e1 -1, alch_vdw 0): translating the ligand rigidly leaves the energy unchanged (it no longer
    interacts with the water) to 1e-9 relative; and the decoupled energy differs from the coupled one.
PME run (ala2 standard loader, Reference, three windows, short): runs through hrex with energies, every window file
has u0..u2 columns, analysis.hrex returns f_k with f_0 = 0.
"""
import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _nocutoff_job(tmp_path):
    from om_sampling.runtime.api import Job, ala2_data_dir
    from om_sampling.spec import config_from_dict
    import os
    d = ala2_data_dir(None)
    raw = {"system": {"loader": "amber", "prmtop": os.path.join(d, "alanine-dipeptide.prmtop"),
                      "crd": os.path.join(d, "alanine-dipeptide.crd"), "nonbonded_method": "NoCutoff"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1", "pbc": False}],
           "run": {"steps": 10, "segment_steps": 10, "platform": "Reference", "temperature_K": 300.0,
                   "friction_per_ps": 1.0, "timestep_ps": 0.002}}
    return Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "_j"))


def _e(system, x, params):
    import openmm as mm
    import openmm.unit as u
    c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(x)
    for k, v in params.items():
        c.setParameter(k, v)
    return c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


def test_energy_identities_nocutoff(tmp_path):
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.alchemy import apply_alchemy
    job = _nocutoff_job(tmp_path)
    lig = [a.index for r in job.topology.residues() if r.index in (0, 1, 2) for a in r.atoms()]
    x = np.asarray(job.positions.value_in_unit(u.nanometer))
    base = mm.XmlSerializer.serialize(job.system)
    e0 = _e(mm.XmlSerializer.deserialize(base), x, {})
    s = mm.XmlSerializer.deserialize(base)
    counts = apply_alchemy(s, lig)
    e1 = _e(s, x, {"alch_e1": 0.0, "alch_vdw": 1.0})
    off = {"alch_e1": -1.0, "alch_vdw": 0.0}
    ed = _e(s, x, off)
    x2 = x.copy()
    x2[lig] += np.array([0.31, -0.22, 0.17])
    ed2 = _e(s, x2, off)
    print(f"  alchemy: {counts}; coupled {e1:.6f} vs original {e0:.6f} (rel {abs(e1 - e0) / abs(e0):.1e}); "
          f"decoupled {ed:.6f}, translated {ed2:.6f}")
    assert abs(e1 - e0) <= 1e-9 * abs(e0)
    assert abs(ed2 - ed) <= 1e-9 * abs(ed) and abs(ed - e1) > 1.0


def test_alchemy_run_pme(tmp_path):
    import json
    from om_sampling.analysis import hrex as ah
    from om_sampling.runtime.alchemy import Alchemy
    raw = {"system": {"loader": "ala2"}, "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "alchemy": {"ligand_residues": [0, 1, 2], "lambdas_elec": [1.0, 0.5, 0.0], "lambdas_vdw": [1.0, 1.0, 1.0],
                       "exchange_every": 20, "seed": 2},
           "run": {"steps": 100, "segment_steps": 10, "checkpoint_every": 5, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "a.yaml"
    p.write_text(yaml.safe_dump(raw))
    r = Alchemy(str(p), str(tmp_path / "al")).run()
    assert r["ligand_atoms"] == 22 and r["rounds"] == 5
    head = open(tmp_path / "al" / "win0" / "colvar.dat").readline().split()
    assert {"u0_kJmol", "u1_kJmol", "u2_kJmol"} <= set(head)
    out = tmp_path / "f.json"
    assert ah.main([str(tmp_path / "al"), "--cv", "phi", "--bins", "6", "--discard", "0", "--blocks", "2",
                    "--out", str(out)]) == 0
    f = json.load(open(out))["f_k"]
    print("  alchemy f_k (kT):", [round(v, 2) for v in f])
    assert f[0] == 0.0 and len(f) == 3 and all(np.isfinite(f))
