"""runtime.aimless (2026-12-16, TODOLIST 1215 H27): aimless shooting on the analytic double well.

From the barrier top (x = 0), A x < -0.35, B x > 0.35, 30 shots, dt 10 steps: a symmetric barrier gives acceptance
~0.5 for points near the top (require > 0.2), every accepted shot ends one half in A and one in B, and the shooting
points stay in the barrier region (mean |x| < 0.25; the minima are at +-0.5).
"""
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def test_aimless(tmp_path):
    from om_sampling.analysis.opes_dg import parse_state
    from om_sampling.runtime.aimless import run
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [],
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "a.yaml"
    p.write_text(yaml.safe_dump(raw))
    r = run(str(p), str(tmp_path / "o"), parse_state("A:x=-2,-0.35")[1], parse_state("B:x=0.35,2")[1], shots=30,
            dt_steps=10, check_every=10)
    xs = [abs(e["shooting_point"]["x"]) for e in r["log"]]
    print(f"  aimless: acceptance {r['acceptance']:.2f}, mean |x_sp| {sum(xs) / len(xs):.3f}")
    assert r["acceptance"] > 0.2 and sum(xs) / len(xs) < 0.25
    assert all(set(e["outcomes"]) == {"A", "B"} for e in r["log"] if e["accepted"])
