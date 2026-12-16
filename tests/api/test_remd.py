"""runtime.remd (2026-12-16, TODOLIST 1215 H33): temperature replica exchange in one process.

Analytic Harmonic2D (kx 40), temperatures 300 / 400 / 533 K, Reference platform. Checks: exchanges happen (every
slot file gets rows from more than one replica, acceptance in (0, 1]); a run of N steps in one go equals a run stopped
at N/2 and resumed, row for row (Reference is deterministic); in each slot <x^2> matches kT_w / kx within 4 block
standard errors (8 blocks; the noise measured on the run itself, not a fixed tolerance); refusals.
"""
import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
T = [300.0, 400.0, 533.0]
KX = 40.0


def _cfg(tmp_path, steps, temps=T):
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "remd": {"temperatures": temps, "exchange_every": 50, "seed": 3},
           "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    p = tmp_path / f"remd_{steps}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def _rows(d, w):
    return [l for l in open(d / f"t{w}" / "colvar.dat") if not l.startswith("#")]


def test_remd_exchanges_and_resume(tmp_path):
    from om_sampling.runtime.remd import REMD
    cfg = _cfg(tmp_path, 2000)
    a = tmp_path / "a"
    r = REMD(cfg, str(a)).run()
    assert r["rounds"] == 40 and all(0 < x <= 1 for x in r["acceptance"])
    for w in range(len(T)):
        assert len({int(l.split()[2]) for l in _rows(a, w)}) > 1
    b = tmp_path / "b"
    REMD(cfg, str(b)).run(1000)
    REMD(cfg, str(b)).run(2000)
    for w in range(len(T)):
        assert _rows(a, w) == _rows(b, w)
    assert open(a / "replica_temps.dat").read() == open(b / "replica_temps.dat").read()
    print("  acceptance", [round(x, 2) for x in r["acceptance"]])


def test_remd_slot_distributions(tmp_path):
    from om_sampling.runtime.remd import REMD
    d = tmp_path / "long"
    REMD(_cfg(tmp_path, 40000), str(d)).run()
    for w, t in enumerate(T):
        x = np.array([float(l.split()[4]) for l in _rows(d, w)])[400:]
        exact = 0.0083144626 * t / KX
        blocks = np.array([np.mean(b ** 2) for b in np.array_split(x, 8)])
        se = blocks.std(ddof=1) / np.sqrt(len(blocks))
        print(f"  T {t}: <x^2> {blocks.mean():.5f} exact {exact:.5f} se {se:.5f}")
        assert abs(blocks.mean() - exact) < 4 * se


def test_refusals(tmp_path):
    from om_sampling.runtime.remd import REMD
    with pytest.raises(ValueError, match="strictly increasing"):
        REMD(_cfg(tmp_path, 100, [300.0, 300.0]), str(tmp_path / "x"))


def test_ladders(tmp_path):
    """Range forms (TODOLIST 1215 H75): remd.temperatures {min, max, n} is the geometric ladder; reus.at
    {start, stop, num} the evenly spaced windows (both checked through the parsed configs, no run)."""
    import math
    from om_sampling.runtime.remd import REMD
    from om_sampling.runtime.reus import REUS
    r = REMD(_cfg(tmp_path, 100, {"min": 300.0, "max": 600.0, "n": 4}), str(tmp_path / "g"))
    assert all(abs(a - b) < 1e-9 for a, b in zip(r.T, [300 * 2 ** (k / 3) for k in range(4)]))
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": 200.0, "at": 0.0}],
           "reus": {"bias": "us", "at": {"start": -0.3, "stop": 0.3, "num": 5}, "exchange_every": 50},
           "run": {"steps": 100, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 1}}
    p = tmp_path / "reus.yaml"
    p.write_text(yaml.safe_dump(raw))
    u = REUS(str(p), str(tmp_path / "u"))
    assert [a[0] for a in u.at] == pytest.approx([-0.3, -0.15, 0.0, 0.15, 0.3], abs=1e-15)
    assert math.isclose(u.at[-1][0], 0.3)
