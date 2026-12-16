"""runtime.tps (2026-12-16, TODOLIST 1215 H104): two-way shooting TPS on the analytic double well (minima +-0.5).

A x < -0.35, B x > 0.35, start at the barrier top: an initial reactive path is found; every accepted path starts in
A, ends in B and has all interior frames outside A and B; at least 3 of 40 trials accepted (measured 6, acceptance 0.15:
a smoke of the move, not a rate); the transition-path ensemble is symmetric: the mean x over interior frames of the accepted
paths is within 0.1 of 0 (the barrier region spans -0.35..0.35); 40 trials in one go = 20 + resume, log for log.
"""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _cfg(tmp_path):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [],
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_tps(tmp_path):
    from om_sampling.analysis.opes_dg import parse_state
    from om_sampling.runtime.tps import run
    A, B = parse_state("A:x=-2,-0.35")[1], parse_state("B:x=0.35,2")[1]
    cfg = _cfg(tmp_path)
    r = run(cfg, str(tmp_path / "o"), A, B, trials=40, frame_every=5)
    rows = np.loadtxt(tmp_path / "o" / "paths.dat")
    inner = []
    for t in np.unique(rows[:, 0]):
        x = rows[rows[:, 0] == t, 2]
        assert x[0] < -0.35 and x[-1] > 0.35 and np.all(np.abs(x[1:-1]) <= 0.35)
        inner += list(x[1:-1])
    print(f"  tps: acceptance {r['acceptance']:.2f}, {len(np.unique(rows[:, 0]))} paths, mean path "
          f"{r['mean_path_steps']:.0f} steps, <x>_interior {np.mean(inner):+.3f}")
    assert r["accepted"] >= 3 and abs(np.mean(inner)) < 0.1
    run(cfg, str(tmp_path / "b"), A, B, trials=20, frame_every=5)
    r2 = run(cfg, str(tmp_path / "b"), A, B, trials=40, frame_every=5)
    assert json.dumps(r2["log"]) == json.dumps(r["log"])
    assert open(tmp_path / "b" / "paths.dat").read() == open(tmp_path / "o" / "paths.dat").read()
