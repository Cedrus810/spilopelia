"""runtime.ffs (2026-12-16, TODOLIST 1215 H29): forward flux sampling vs brute force on the analytic double well.

Barrier 8 kJ/mol (3.2 kT), A x < -0.35, B x >= 0.35. Brute force: one unbiased run of 300,000 steps (600 ps) through
the api, MFPT A -> B by analysis.kinetics (core-to-core), k_bf = 1 / MFPT with relative error se/MFPT. FFS: interfaces
-0.35, -0.2, 0, 0.2, 0.35, basin 100,000 steps, 60 trials per stage. The two rates must agree within 4 combined
standard errors in ln k (FFS: sqrt(sum_i (1 - P_i) / (P_i trials)) plus 1/sqrt(exits) for the flux; values printed).
"""
import math

import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _raw(steps):
    return {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0.0, 0.0]]},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
            "biases": [],
            "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 1000, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}


def test_ffs_vs_brute_force(tmp_path):
    from om_sampling.analysis.kinetics import run as kin
    from om_sampling.analysis.opes_dg import parse_state
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.ffs import run
    from om_sampling.spec import config_from_dict
    d = tmp_path / "bf"
    Job.from_config(config_from_dict(_raw(300000)), outdir=str(d)).run()
    m = kin([str(d)], [parse_state("A:x=-2,-0.35"), parse_state("B:x=0.35,2")])["mfpt"]["A->B"]
    k_bf, s_bf = 1 / m["mean_ps"], m["se_ps"] / m["mean_ps"]
    p = tmp_path / "f.yaml"
    p.write_text(yaml.safe_dump(_raw(1)))
    r = run(str(p), str(tmp_path / "ffs"), "x", [-0.35, -0.2, 0.0, 0.2, 0.35], basin_steps=100000, trials=60,
            check_every=10)
    s_ffs = math.sqrt(sum((1 - st["P"]) / (st["P"] * st["trials"]) for st in r["stages"]) + 1 / r["exits"])
    print(f"  FFS k {r['k_AB_per_ps']:.4f} /ps (+-{s_ffs:.0%}), brute force {k_bf:.4f} /ps (+-{s_bf:.0%}, "
          f"n {m['n']}); P {[round(s['P'], 2) for s in r['stages']]}, exits {r['exits']}")
    assert r["complete"] and abs(math.log(r["k_AB_per_ps"] / k_bf)) < 4 * math.sqrt(s_ffs ** 2 + s_bf ** 2)
