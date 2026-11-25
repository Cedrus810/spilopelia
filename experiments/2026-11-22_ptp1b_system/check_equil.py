"""dwpd / rwpd / PDFG dihedrals of the two starts after the 1 ns NVT equilibration (equil.pdb), next to the minimised
starts (start.pdb); state by the paper's committor boxes (closed d < 0.8689 nm and r < 0.0269 nm; open d > 1.0075 nm
and r > 0.0590 nm). CVs = layers C1 + C2 of ../2026-11-22_ptp1b_cv/manifest.yaml.
    PYTHONPATH=src:/home/ruigengji/molink python check_equil.py      (CPU; openmm_dev)"""
import json, math, os
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import yaml
from om_sampling.cv.reference import evaluate
from om_sampling.cv.selection import resolve
from om_sampling.spec import config_from_dict

HERE = os.path.dirname(os.path.abspath(__file__))
man = yaml.safe_load(open(os.path.join(HERE, "..", "2026-11-22_ptp1b_cv", "manifest.yaml")))["cvs"]
cvs = [{k: v for k, v in c.items() if k != "layer"} for c in man if c["layer"] in ("C1", "C2")]
cvs = [c for c in cvs if c["kind"] in ("distance", "rmsd", "torsion")]
cfg = config_from_dict({"cvs": cvs})
out = {}
for s in ("closed", "open"):
    sysx = mm.XmlSerializer.deserialize(open(os.path.join(HERE, s, "system.xml")).read())
    masses = np.array([sysx.getParticleMass(i).value_in_unit(u.dalton) for i in range(sysx.getNumParticles())])
    for f in ("start.pdb", "equil.pdb"):
        pdb = app.PDBFile(os.path.join(HERE, s, f))
        x = np.asarray(pdb.positions.value_in_unit(u.nanometer))
        box = np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
        v = evaluate(resolve(cfg.cvs, pdb.topology, len(x)), x, box, masses)
        d, r = float(v["dwpd"]), float(v["rwpd"])
        st = "closed" if d < 0.8689 and r < 0.0269 else "open" if d > 1.0075 and r > 0.0590 else "between"
        out[f"{s}/{f}"] = {"state": st, **{k: round(float(val), 4) for k, val in v.items()}}
json.dump(out, open(os.path.join(HERE, "check_equil.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
