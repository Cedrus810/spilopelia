"""runtime.reus (2026-12-15, TODOLIST 1215 H5): replica-exchange umbrella sampling in one process.

Analytic Harmonic2D (kx 40) on x with 5 harmonic windows (kappa 200, at -0.3..0.3), Reference platform. Checks:
every window file gets rows from more than one replica (exchanges happen) and acceptance in (0, 1]; a run of N steps
in one go equals a run stopped at N/2 and resumed (same command) row for row (OpenMM checkpoints + saved RNG state;
Reference platform is deterministic); analysis.umbrella reads the window directories and gives F close to
0.5 kx x^2 (tolerance 1.5 kJ/mol over the central bins: ~5 x the block error printed for these lengths).
"""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
AT = [-0.3, -0.15, 0.0, 0.15, 0.3]


def _cfg(tmp_path, steps, **extra):
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": 40.0, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": 200.0, "at": 0.0}],
           "reus": dict({"bias": "us", "at": AT, "exchange_every": 50, "seed": 3}, **extra),
           "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261215}}
    p = tmp_path / f"reus{'_' + '_'.join(extra) if extra else ''}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def _rows(d, w):
    return [l for l in open(d / f"win{w}" / "colvar.dat") if not l.startswith("#")]


def test_reus_exchanges_and_resume(tmp_path):
    from om_sampling.runtime.reus import REUS
    cfg = _cfg(tmp_path, 2000)
    a = tmp_path / "a"
    r = REUS(cfg, str(a)).run()
    assert r["rounds"] == 40 and all(0 < x <= 1 for x in r["acceptance"])
    for w in range(len(AT)):
        reps = {int(l.split()[2]) for l in _rows(a, w)}
        assert len(reps) > 1, f"window {w} only ever held by replica {reps}"
    b = tmp_path / "b"
    REUS(cfg, str(b)).run(1000)
    REUS(cfg, str(b)).run(2000)
    for w in range(len(AT)):
        assert _rows(a, w) == _rows(b, w)
    assert open(a / "replica_windows.dat").read() == open(b / "replica_windows.dat").read()
    print("  acceptance", [round(x, 2) for x in r["acceptance"]])


def test_reus_windows_feed_umbrella(tmp_path):
    from om_sampling.analysis.umbrella import main
    from om_sampling.runtime.reus import REUS
    d = tmp_path / "u"
    REUS(_cfg(tmp_path, 20000), str(d)).run()
    out = tmp_path / "fes.json"
    assert main([str(d / f"win{w}") for w in range(len(AT))] + ["--cv", "x", "--bins", "16", "--range=-0.32,0.32",
                                                                "--out", str(out)]) == 0
    res = json.load(open(out))
    x = np.array(res["bins"])
    F = np.array([np.nan if v is None else v for v in res["F"]])
    err = np.array([np.nan if v is None else v for v in res["F_err"]])
    ok = np.isfinite(F)
    ex = 0.5 * 40.0 * x ** 2
    dF = (F - ex)[ok] - np.mean((F - ex)[ok])
    print(f"  REUS -> MBAR: max|F - exact| {np.abs(dF).max():.2f} kJ/mol on {ok.sum()} bins; max block err {np.nanmax(err):.2f}")
    assert ok.sum() >= 14 and np.abs(dF).max() < 1.5


def test_reus_threads_equal_serial(tmp_path):
    """reus.threads (2026-12-16, TODOLIST 1215 H19): on CUDA, replicas stepped by a thread pool give the serial rows
    exactly (each Context has its own random stream); on Reference threads are refused (one process-wide RNG)."""
    import yaml
    from om_sampling.runtime.reus import REUS
    with pytest.raises(ValueError, match="CUDA / OpenCL"):
        REUS(_cfg(tmp_path, 1000, threads=3), str(tmp_path / "ref"))
    import openmm as mm
    if "CUDA" not in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]:
        pytest.skip("no CUDA platform")
    def cuda(extra, name):
        p = _cfg(tmp_path, 1000, **extra)
        raw = yaml.safe_load(open(p))
        raw["run"]["platform"] = "CUDA"
        q = tmp_path / f"{name}.yaml"
        q.write_text(yaml.safe_dump(raw))
        return str(q)
    a, b = tmp_path / "ser", tmp_path / "thr"
    REUS(cuda({}, "c_ser"), str(a)).run()
    REUS(cuda({"threads": 3, "devices": [0]}, "c_thr"), str(b)).run()
    for w in range(len(AT)):
        assert _rows(a, w) == _rows(b, w)
    assert open(a / "replica_windows.dat").read() == open(b / "replica_windows.dat").read()
