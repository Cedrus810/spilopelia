"""runtime.prep (2026-12-16, TODOLIST 1215 H52): minimize, heat, NPT with restraints, release.

ala2 explicit (Reference, short stages): the minimizer lowers the energy, every stage is logged, the heavy-atom
restraint covers the 10 solute heavy atoms (ACE / ALA / NME without hydrogens), the box changes under NPT, and the
outputs load back through the openmm_xml loader into an api Job that runs.
"""
import json

import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def test_prep_ala2(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.prep import run
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "ala2"}, "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "prep": {"heat_steps": 100, "heat_stages": 4, "npt_steps": 200, "release_steps": 100, "release_stages": 2,
                    "final_steps": 20, "minimize_iterations": 50},
           "run": {"steps": 10, "segment_steps": 10, "platform": "Reference", "temperature_K": 300.0,
                   "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "prep.yaml"
    p.write_text(yaml.safe_dump(raw))
    out = tmp_path / "prep"
    r = run(str(p), str(out))
    st = {s["stage"]: s for s in r["stages"]}
    print("  prep:", json.dumps(r["stages"]))
    assert r["restrained_atoms"] == 10 and r["npt"]
    assert st["minimized"]["epot_kJmol"] < st["start"]["epot_kJmol"]
    assert list(st) == ["start", "minimized", "heated", "npt_restrained", "released", "final"]
    assert st["npt_restrained"]["volume_nm3"] != st["heated"]["volume_nm3"]
    raw2 = {"system": {"loader": "openmm_xml", "system": str(out / "system.xml"), "pdb": str(out / "final.pdb")},
            "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
            "run": raw["run"]}
    Job.from_config(config_from_dict(raw2), outdir=str(tmp_path / "after")).run()
    assert (tmp_path / "after" / "colvar.dat").exists()
