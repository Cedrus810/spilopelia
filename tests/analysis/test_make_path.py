"""analysis.make_path (2026-12-16, TODOLIST 1215 H15): cvpath from a reactive stretch.

Synthetic run: (x, y) along y = 0.3 sin(pi x) from A (x ~ -1) to B (x ~ +1) with noise sd 0.02, preceded and followed
by dwelling in A and B; psi a periodic column that crosses +-pi along the way (unwrapping check). The stretch found is
the A -> B passage; 10 frames equally spaced after re-spacing (neighbour D spread < 1 %); first / last frame within
0.15 of the stretch ends; the YAML loads as cvpath CVs and the reference s is ~1 at the first frame and ~10 at the last: an end node has one
neighbour of weight e^-2.3, so s = (1 + 2 e^-2.3) / (1 + e^-2.3) ~ 1.09 for equal spacing; |s - k| < 0.2 allows for the
spacing spread.
"""
import math

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def test_make_path(tmp_path):
    from om_sampling.analysis.make_path import main
    from om_sampling.cv.reference import evaluate
    from om_sampling.spec import config_from_dict
    from om_sampling.spec.config import dump_config
    rng = np.random.default_rng(4)
    xa = -1 + rng.normal(0, 0.05, 200)
    xs = np.linspace(-1, 1, 400) + rng.normal(0, 0.02, 400)
    xb = 1 + rng.normal(0, 0.05, 200)
    x = np.concatenate([xa, xs, xb])
    y = 0.3 * np.sin(np.pi * x) + rng.normal(0, 0.02, len(x))
    psi = (2.5 + 1.5 * (x + 1) + math.pi) % (2 * math.pi) - math.pi            # crosses the +-pi seam
    d = tmp_path / "r"
    d.mkdir()
    cfg = {"cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x"},
                   {"name": "y", "kind": "position", "atoms": [0], "component": "y"},
                   {"name": "psi", "kind": "torsion", "atoms": [0, 1, 2, 3]}], "biases": []}
    dump_config(config_from_dict(cfg), str(d / "config.resolved.yaml"))
    n = len(x)
    np.savetxt(d / "colvar.dat", np.column_stack([np.arange(n) * 10, np.arange(n) * 0.02, np.zeros(n), x, y, psi]),
               header="! FIELDS step time_ps bias_version x y psi", comments="#")
    out = tmp_path / "p.yaml"
    assert main([str(d), "--args", "x,y,psi", "--from", "A:x=-2,-0.85", "--to", "B:x=0.85,2", "--frames", "10",
                 "--smooth", "5", "--out", str(out)]) == 0
    r = yaml.safe_load(open(out))
    F = np.array(r["cvs"][0]["frames"])
    info = r["make_path"]
    print(f"  stretch rows {info['rows']}, neighbour D spread {info['neighbour_D_cv']:.3f}, lambda {r['cvs'][0]['lambda']:.2f}")
    assert 150 <= info["rows"][0] <= 260 and 540 <= info["rows"][1] <= 650
    assert info["neighbour_D_cv"] < 0.01                                   # re-spaced: deterministic, not noise
    assert abs(F[0, 0] + 0.9) < 0.15 and abs(F[-1, 0] - 0.9) < 0.15 and np.all(np.diff(F[:, 0]) > 0)
    assert np.all(np.abs(F[:, 2]) <= math.pi)
    full = config_from_dict({"cvs": cfg["cvs"] + r["cvs"], "biases": []})
    byname = {c.name: c for c in full.cvs}
    from om_sampling.cv.selection import cvpath_value
    per = [byname[a].period for a in ("x", "y", "psi")]
    s0 = cvpath_value(byname["paths"], list(F[0]), per)[0]
    s9 = cvpath_value(byname["paths"], list(F[-1]), per)[0]
    print(f"  s at first / last frame {s0:.3f} / {s9:.3f}")
    assert abs(s0 - 1) < 0.2 and abs(s9 - 10) < 0.2
