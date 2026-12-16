"""analysis.lmax (2026-12-16, TODOLIST 1215 H28): likelihood maximization on synthetic shooting data.

400 shooting points with CVs x (the true coordinate) and y (noise); outcomes drawn from p_B = (1 + erf(3 x)) / 2. The
best model by BIC uses x alone and its raw slope is within 30 % of 3 (400 Bernoulli samples: the slope's standard
error is ~10 %).
"""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_lmax_picks_true_coordinate(tmp_path):
    from scipy.special import erf
    from om_sampling.analysis.lmax import run
    rng = np.random.default_rng(3)
    x, y = rng.normal(0, 0.4, 400), rng.normal(0, 1.0, 400)
    pb = 0.5 * (1 + erf(3 * x))
    out = rng.random(400) < pb
    log = [{"shot": k, "shooting_point": {"x": float(x[k]), "y": float(y[k])},
            "outcomes": ["B" if out[k] else "A", "A" if out[k] else "B"], "accepted": True} for k in range(400)]
    p = tmp_path / "aimless.json"
    p.write_text(json.dumps({"log": log}))
    r = run(str(p), ["x", "y"], 2)
    best = r["models"][0]
    print(f"  lmax: best {best['cvs']} slope {best['coef_raw'][1]:.2f} (true 3), BIC {[round(m['BIC'], 1) for m in r['models']]}")
    assert best["cvs"] == ["x"] and abs(best["coef_raw"][1] / 3 - 1) < 0.3
