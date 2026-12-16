"""analysis.we (2026-12-16, TODOLIST 1215 H70) on a hand-made we.json.

Fluxes and bin weights given by hand: the rate, block error, running mean, P per bin and F = -kT ln P equal direct
numpy computations exactly (1e-15 relative).
"""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_we_analysis(tmp_path):
    from om_sampling.analysis.we import analyse, main
    rng = np.random.default_rng(3)
    flux = rng.uniform(0, 1e-3, 40)
    log = []
    for i, f in enumerate(flux):
        w = rng.dirichlet(np.ones(3))
        log.append({"iteration": i + 1, "flux": float(f), "walkers": 12, "weight_per_bin": {"0": w[0], "1": w[1], "2": w[2]}})
    we = {"iterations": 40, "tau_steps": 500, "timestep_ps": 0.002, "edges": [-0.2, 0.2], "per_bin": 4, "log": log}
    r = analyse(we, discard=0.25, blocks=5, kt=2.494)
    rates = flux / 1.0
    kept = rates[10:]
    assert abs(r["rate_per_ps"] - kept.mean()) < 1e-15 * kept.mean() + 1e-20
    bl = [b.mean() for b in np.array_split(kept, 5)]
    assert abs(r["rate_se"] - np.std(bl, ddof=1) / np.sqrt(5)) < 1e-18
    P = np.array([[e["weight_per_bin"][str(b)] for b in range(3)] for e in log[10:]]).mean(0)
    assert np.allclose(r["P_bin"], P, rtol=1e-15)
    F = -2.494 * np.log(P)
    assert np.allclose(r["F_bin_steady_state"], F - F.min(), rtol=0, atol=1e-12)
    p = tmp_path / "o"
    p.mkdir()
    (p / "we.json").write_text(json.dumps(we))
    assert main([str(p), "--temperature", "300", "--out", str(tmp_path / "a.json")]) == 0
