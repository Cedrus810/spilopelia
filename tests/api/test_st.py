"""runtime.st (2026-12-16, TODOLIST 1215 H38): simulated tempering with on-the-fly weights.

Analytic Harmonic2D (kx 40), temperatures 300 / 400 / 533 K, Reference platform. Checks: every slot is visited and
moves are accepted; a run of N steps in one go equals one stopped at N/2 and resumed, row for row; per slot <x^2> =
kT / kx within 4 block standard errors (8 blocks, rows after the first 20 % while the weights settle); fixed weights
are used as given.
"""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
T = [300.0, 400.0, 533.0]
KX = 40.0


def _cfg(tmp_path, steps, **st):
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "st": dict({"temperatures": T, "move_every": 50, "seed": 5}, **st),
           "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 3, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    p = tmp_path / f"st_{steps}_{len(st)}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def _rows(d):
    return [l for l in open(d / "colvar.dat") if not l.startswith("#")]


def test_st_visits_and_resume(tmp_path):
    from om_sampling.runtime.st import ST
    cfg = _cfg(tmp_path, 3000)
    a = tmp_path / "a"
    r = ST(cfg, str(a)).run()
    b = tmp_path / "b"
    ST(cfg, str(b)).run(1500)
    ST(cfg, str(b)).run(3000)
    assert _rows(a) == _rows(b)
    assert json.load(open(a / "st.json"))["weights"] == json.load(open(b / "st.json"))["weights"]
    print("  st visits", r["visits"], "acceptance", [round(x, 2) for x in r["acceptance"]])


def test_st_slot_distributions(tmp_path):
    from om_sampling.runtime.st import ST
    d = tmp_path / "long"
    r = ST(_cfg(tmp_path, 60000), str(d)).run()
    assert all(v > 0 for v in r["visits"]) and all(a > 0 for a in r["acceptance"])
    rows = np.array([[float(v) for v in l.split()] for l in _rows(d)])
    rows = rows[int(0.2 * len(rows)):]
    for w, t in enumerate(T):
        x = rows[rows[:, 2] == w, 4]
        exact = 0.0083144626 * t / KX
        blocks = np.array([np.mean(b ** 2) for b in np.array_split(x, 8)])
        se = blocks.std(ddof=1) / np.sqrt(8)
        print(f"  T {t}: n {len(x)} <x^2> {blocks.mean():.5f} exact {exact:.5f} se {se:.5f}")
        assert abs(blocks.mean() - exact) < 4 * se
    print("  weights", [round(g, 3) for g in r["weights"]])


def test_fixed_weights(tmp_path):
    from om_sampling.runtime.st import ST
    r = ST(_cfg(tmp_path, 500, weights=[0.0, -1.0, -2.0]), str(tmp_path / "f")).run()
    assert r["weights"] == [0.0, -1.0, -2.0] and r["weights_fixed"]
