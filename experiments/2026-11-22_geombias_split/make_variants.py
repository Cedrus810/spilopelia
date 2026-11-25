"""geomBiasKernel cost split (single-thread kernel: 72 us at PTP1B C3, 140 us at C5 on the 5090, ../2026-11-22_ablation):
config variants built from ../2026-11-22_ptp1b_cv/layer_C5.yaml by keeping subsets of its CVs (same frozen harmonic
centres for the kept CVs). Each variant is timed with nsys on fulda (run_split.sh)."""
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
full = yaml.safe_load(open(os.path.join(HERE, "..", "2026-11-22_ptp1b_cv", "layer_C5.yaml")))
at = dict(zip(full["biases"][0]["cvs"], full["biases"][0]["at"]))
by = {c["name"]: c for c in full["cvs"]}
names = list(by)
C1 = ["dwpd", "rwpd"]
TOR = ["p180psi", "d181phi", "d181psi", "f182phi", "f182psi", "g183psi"]
TRIG = [n for n in names if by[n]["kind"] == "trig"]
CHI = ["q266chi1", "q266chi2"]
C3X = ["cnet", "a3a6"]
variants = {
    "v1_C1": C1,
    "v2_tor": C1 + TOR,
    "v3_trig": C1 + TOR + TRIG,
    "v4_C2": C1 + TOR + TRIG + CHI,
    "v5_C3": C1 + TOR + TRIG + CHI + C3X,
    "v6_C3_cvpath": C1 + TOR + TRIG + CHI + C3X + ["pdfgs", "pdfgz"],
    "v7_C3_pathmsd": C1 + TOR + TRIG + CHI + C3X + ["pms", "pmz"],
    "v8_C5": names,
}
for v, keep in variants.items():
    cfg = dict(full, cvs=[by[n] for n in keep],
               biases=[{"name": "frz", "kind": "harmonic", "cvs": keep, "kappa": [1.0] * len(keep),
                        "at": [at[n] for n in keep]}])
    yaml.safe_dump(cfg, open(os.path.join(HERE, f"{v}.yaml"), "w"), sort_keys=False, width=200)
    print(v, len(keep))
