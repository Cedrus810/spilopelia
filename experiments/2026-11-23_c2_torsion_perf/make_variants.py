"""C2's 20 new CVs (8 torsions + 12 trig rows; = molink experiments/2026-11-23_md2_torsion) with frozen harmonic
kappa 1 at layer_C5's centres, for an nsys split of the MOLINK leg on 181 (2080 Ti)."""
import os
import yaml
HERE = os.path.dirname(os.path.abspath(__file__))
full = yaml.safe_load(open(os.path.join(HERE, "..", "2026-11-22_ptp1b_cv", "layer_C5.yaml")))
at = dict(zip(full["biases"][0]["cvs"], full["biases"][0]["at"]))
by = {c["name"]: c for c in full["cvs"]}
TOR = ["p180psi", "d181phi", "d181psi", "f182phi", "f182psi", "g183psi", "q266chi1", "q266chi2"]
TRIG = [n for n in by if by[n]["kind"] == "trig"]
for v, keep in {"t8": TOR, "c2_20": TOR + TRIG}.items():
    cfg = dict(full, cvs=[by[n] for n in keep],
               biases=[{"name": "frz", "kind": "harmonic", "cvs": keep, "kappa": [1.0] * len(keep), "at": [at[n] for n in keep]}])
    yaml.safe_dump(cfg, open(os.path.join(HERE, f"{v}.yaml"), "w"), sort_keys=False, width=200)
    print(v, len(keep), [by[n]["kind"] for n in keep].count("trig"), "trig")
