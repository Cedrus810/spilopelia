"""1120-07 ablation configs (PLAN.md): W-share (high pair sharing: alpha3-alpha6 coordination + six sliding alpha3
windows x alpha6, every window pair also in the whole), and the full-Job configs (layer C3 + OPES_METAD on (dwpd,
rwpd), run.cv_sharing true / false). Reads ../2026-11-22_ptp1b_cv/layer_C1.yaml / layer_C3.yaml."""
import copy
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..", "2026-11-22_ptp1b_cv")
c1 = yaml.safe_load(open(os.path.join(CV, "layer_C1.yaml")))
c3 = yaml.safe_load(open(os.path.join(CV, "layer_C3.yaml")))
a3a6 = next(c for c in c3["cvs"] if c["name"] == "a3a6")
alpha6 = a3a6["atoms"][1]
alpha3 = a3a6["atoms"][0]
res = sorted({int(a.split(":")[0]) for a in alpha3})
cvs = [dict(c) for c in c1["cvs"]] + [a3a6]
for k in range(6):                                   # windows of 4 residues, step 2
    win = set(res[2 * k:2 * k + 4])
    cvs.append({"name": f"w{k}", "kind": "coordination", "atoms": [[a for a in alpha3 if int(a.split(":")[0]) in win], alpha6],
                "r0": 0.5, "nn": 6})
names = [c["name"] for c in cvs]
# centres: the CVs' values at the closed start + 0.1 max(1, |v|) (2026-11-22: hand-picked centres 20 / 4 were far
# from the coordination values, 4e4 kJ/mol of bias and NaN within 2000 steps); the C1 centres stay as in layer_C1
import numpy as np
import openmm.app as app
import openmm.unit as u
from om_sampling.cv.reference import evaluate
from om_sampling.cv.selection import resolve
from om_sampling.spec import config_from_dict
pdb = app.PDBFile(c1["system"]["pdb"])
x = np.asarray(pdb.positions.value_in_unit(u.nanometer))
box = np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
rc = resolve(config_from_dict({"cvs": cvs}).cvs, pdb.topology, len(x))
v = evaluate(rc, x, box, np.ones(len(x)))
at = c1["biases"][0]["at"] + [v[n] + 0.1 * max(1.0, abs(v[n])) for n in names[2:]]
print({n: round(v[n], 3) for n in names[2:]})
cfg = {"system": c1["system"], "cvs": cvs,
       "biases": [{"name": "frz", "kind": "harmonic", "cvs": names, "kappa": [1.0] * len(names),
                   "at": [float(a) for a in at]}], "run": c1["run"]}
yaml.safe_dump(cfg, open(os.path.join(HERE, "layer_SHARE.yaml"), "w"), sort_keys=False, width=200)
opes = {"name": "op", "kind": "opes_metad", "cvs": ["dwpd", "rwpd"], "sigma": [0.02, 0.004], "barrier": 30.0,
        "pace": 500, "temperature": 310.0, "grid_min": [0.4, 0.0], "grid_max": [2.0, 0.3], "grid_bin": [160, 150]}
for share in (True, False):
    j = copy.deepcopy(c3)
    j["biases"].append(opes)
    j["sidecar"] = {"method": "opes", "update_stride": 1}
    j["run"] = dict(j["run"], force_backend="molink", cv_sharing=share, checkpoint_every=20)
    yaml.safe_dump(j, open(os.path.join(HERE, f"job_C3_opes_share{int(share)}.yaml"), "w"), sort_keys=False, width=200)
print("ok", len(cvs), "CVs in W-share")
