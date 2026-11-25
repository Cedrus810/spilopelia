"""Adaptive-job configs for layer 2 (PLAN.md #2): PTP1B C3 CVs + frozen harmonic + OPES_METAD(dwpd, rwpd), for
force_backend molink and torch (from ../2026-11-22_ablation/job_C3_opes_share1.yaml)."""
import copy
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
base = yaml.safe_load(open(os.path.join(HERE, "..", "2026-11-22_ablation", "job_C3_opes_share1.yaml")))
for be in ("molink", "torch"):
    j = copy.deepcopy(base)
    j["run"] = dict(j["run"], force_backend=be)
    if be == "torch":
        j["run"].pop("cv_sharing", None)
    yaml.safe_dump(j, open(os.path.join(HERE, f"job_{be}.yaml"), "w"), sort_keys=False, width=200)
print([b for b in base["biases"] if b["kind"] == "opes_metad"][0])
