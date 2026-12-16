"""runtime.anneal (2026-12-16, TODOLIST 1215 H103): Langevin with a piecewise-linear temperature schedule.

temperature(): the points, linear interpolation, cycles and the hold after the last cycle. Analytic Harmonic2D
(kx 40), Reference: a schedule 300 K plateau -> ramp -> 600 K plateau gives per plateau <x^2> = kT / kx within 4
block standard errors (8 blocks; the first 2000 steps of each plateau dropped: 1 / friction = 0.1 ps = 25 steps);
the T column is the schedule at the start of each segment; N steps in one go = N/2 + resume, row for row.
"""
import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
KX = 40.0


def test_temperature_schedule():
    from om_sampling.runtime.anneal import temperature
    pts = [(0, 300.0), (100, 500.0), (200, 300.0)]
    assert temperature(0, pts, 2) == 300.0
    assert temperature(50, pts, 2) == pytest.approx(400.0)
    assert temperature(100, pts, 2) == 500.0
    assert temperature(250, pts, 2) == pytest.approx(400.0)          # second cycle
    assert temperature(400, pts, 2) == 300.0 and temperature(10 ** 6, pts, 2) == 300.0


def _cfg(tmp_path, points, steps=None, name="a"):
    run = {"segment_steps": 10, "checkpoint_every": 3, "platform": "Reference", "temperature_K": 300.0,
           "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}
    if steps is not None:
        run["steps"] = steps
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "anneal": {"points": points}, "run": run}
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def _rows(d):
    return [l for l in open(d / "colvar.dat") if not l.startswith("#")]


def test_plateaus_and_resume(tmp_path):
    from om_sampling.runtime.anneal import Anneal, temperature
    pts = [[0, 300.0], [40000, 300.0], [42000, 600.0], [82000, 600.0]]
    d = tmp_path / "long"
    r = Anneal(_cfg(tmp_path, pts, name="long"), str(d)).run()
    assert r["steps"] == 82000
    rows = np.array([[float(v) for v in l.split()] for l in _rows(d)])
    tp = [tuple(p) for p in pts]
    assert all(abs(T - temperature(int(s) - 10, tp, 1)) < 1e-9 for s, T in rows[1:, [0, 2]])
    for lo, hi, t in ((2000, 40000, 300.0), (44000, 82000, 600.0)):
        x = rows[(rows[:, 0] > lo) & (rows[:, 0] <= hi), 4]
        blocks = np.array([np.mean(b ** 2) for b in np.array_split(x, 8)])
        se = blocks.std(ddof=1) / np.sqrt(8)
        exact = 0.0083144626 * t / KX
        print(f"  T {t}: <x^2> {blocks.mean():.5f} exact {exact:.5f} se {se:.5f}")
        assert abs(blocks.mean() - exact) < 4 * se
    a, b = tmp_path / "a", tmp_path / "b"
    short = [[0, 300.0], [1000, 600.0], [2000, 300.0]]
    Anneal(_cfg(tmp_path, short, name="s"), str(a)).run()
    Anneal(_cfg(tmp_path, short, name="s"), str(b)).run(1000)
    Anneal(_cfg(tmp_path, short, name="s"), str(b)).run()
    assert _rows(a) == _rows(b)
