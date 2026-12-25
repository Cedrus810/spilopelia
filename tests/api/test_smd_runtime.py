"""runtime.smd (2026-12-16, TODOLIST 1215 H127): the dragged-trap case of tests/analysis/test_smd_work.py through the
runtime wrapper: Harmonic2D (kx 40) + harmonic trap (kappa 500) on x pulled 0 -> 0.3 nm over 4000 steps, 8 replicas
(seeds seed + k); exact dF = 0.5 k_eff L^2, k_eff = kx kappa / (kx + kappa) = 1.667 kJ/mol; the Jarzynski dF within
4 bootstrap se + 0.1 kJ/mol of it and <W> >= dF - 4 se (the criteria of test_smd_work); replica k equals a plain Job
with that seed and the same schedule (row for row); a rerun returns the same result without running."""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
KX, KAPPA, L = 40.0, 500.0, 0.3


def _raw():
    return {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
            "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": KAPPA, "at": 0.0}],
            "smd": {"bias": "us", "at_to": L, "steps": 4000, "replicas": 8},
            "run": {"steps": 4000, "segment_steps": 20, "checkpoint_every": 50, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 100}}


def test_smd_runtime(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.smd import run
    from om_sampling.spec import config_from_dict
    p = tmp_path / "smd.yaml"
    p.write_text(yaml.safe_dump(_raw()))
    r = run(str(p), str(tmp_path / "o"))
    keff = KX * KAPPA / (KX + KAPPA)
    exact = 0.5 * keff * L * L
    print(f"  smd: dF_J {r['dF_jarzynski']:.3f} +- {r['dF_jarzynski_se']:.3f} (exact {exact:.3f}), <W> {r['W_mean']:.3f}")
    assert abs(r["dF_jarzynski"] - exact) <= 4 * r["dF_jarzynski_se"] + 0.1
    assert r["W_mean"] >= r["dF_jarzynski"] - 4 * r["dF_jarzynski_se"]
    raw = _raw()
    raw.pop("smd")
    raw["biases"][0]["update_schedule"] = [{"step": 0, "at": [0.0]}, {"step": 4000, "at": [L]}]
    raw["run"]["seed"] = 103
    Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "plain3")).run()
    rows = lambda d: [l for l in open(d / "colvar.dat") if not l.startswith("#")]
    assert rows(tmp_path / "plain3") == rows(tmp_path / "o" / "rep3")
    assert run(str(p), str(tmp_path / "o"))["work_final"] == r["work_final"]


def test_smd_reverse_bar(tmp_path):
    """H128: reverse: true with equil_steps 2000 (1 / friction = 0.1 ps = 50 steps, so 40 relaxation times at the
    pulled end): 8 reverse replicas pull 0.3 -> 0 from equilibrated starts; the Crooks / BAR dF (forward direction)
    within 4 bootstrap se + 0.1 kJ/mol of the exact 1.667, and the reverse final works are on average >= -dF - 4 se
    (second law for the reverse direction)."""
    from om_sampling.runtime.smd import run
    raw = _raw()
    raw["smd"].update(reverse=True, equil_steps=2000)
    p = tmp_path / "smd_rev.yaml"
    p.write_text(yaml.safe_dump(raw))
    r = run(str(p), str(tmp_path / "o"))
    exact = 0.5 * KX * KAPPA / (KX + KAPPA) * L * L
    b = r["bar"]
    wr = np.array(b["work_reverse"])
    print(f"  bar dF {b['dF']:.3f} +- {b['dF_se']:.3f} (exact {exact:.3f}); <W_R> {wr.mean():.3f}")
    assert abs(b["dF"] - exact) <= 4 * b["dF_se"] + 0.1
    assert wr.mean() >= -b["dF"] - 4 * b["dF_se"]
    assert all((tmp_path / "o" / f"rev{k}" / "equil.npz").exists() for k in range(8))
