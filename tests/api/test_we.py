"""runtime.we (2026-12-16, TODOLIST 1215 H22): in-process weighted ensemble.

Analytic double well (barrier 8 kJ/mol, minima +-0.5) from x = -0.5, bins along x with edges -0.3..0.3, 4 walkers
per bin, tau 200 steps, target x > 0.4 (recycled). Checks: weights sum to 1 (the module raises otherwise), every
iteration has 4 walkers per occupied bin, the walkers reach the barrier bins (the right half gets weight) and the
target (some flux), flux per iteration is a small probability (< 0.5); a run stopped after 8 iterations and rerun to
16 keeps the first 8 log entries unchanged and completes 16.
"""
import json

import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _cfg(tmp_path):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [],
           "we": {"cv": "x", "edges": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3], "per_bin": 4, "tau": 200,
                  "iterations": 30, "target": "B:x=0.4,2", "seed": 5},
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "we.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_we_runs_and_resumes(tmp_path):
    from om_sampling.runtime.we import WE
    cfg = _cfg(tmp_path)
    r = WE(cfg, str(tmp_path / "a")).run()
    log = r["log"]
    fl = [e["flux"] for e in log]
    right = max(sum(w for b, w in e["weight_per_bin"].items() if int(b) >= 4) for e in log)
    print(f"  WE: walkers {[e['walkers'] for e in log][-5:]}, flux > 0 in {sum(f > 0 for f in fl)} of {len(fl)} "
          f"iterations, max weight right of the barrier {right:.2e}, rate {r['rate_per_ps_mean']:.2e} / ps")
    assert all(e["walkers"] == 4 * len(e["weight_per_bin"]) for e in log)
    assert right > 0 and any(f > 0 for f in fl) and max(fl) < 0.5
    b = tmp_path / "b"
    WE(cfg, str(b)).run(8)
    r2 = WE(cfg, str(b)).run(16)
    first = json.load(open(tmp_path / "a" / "we.json"))["log"][:8]
    assert r2["iterations"] == 16 and r2["log"][:8] == first
