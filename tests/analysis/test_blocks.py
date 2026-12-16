"""analysis.blocks (2026-12-16, TODOLIST 1215 H13): block averaging.

AR(1) series (phi = exp(-1/50), 65,536 rows, unit variance): exact standard error of the mean
sqrt((1 + phi) / (1 - phi) / N); the summary se (largest over >= 16 blocks) within a factor 0.6-1.6 of it (the se of
16 blocks scatters by ~18 % and the max over a few block sizes leans high), integrated time ~ 50 rows within the same
factor; static weights all equal (no bias in the config) give the same mean as unweighted to 1e-12.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_ar1_block_error(tmp_path):
    from om_sampling.analysis.blocks import run
    from om_sampling.spec import config_from_dict
    from om_sampling.spec.config import dump_config
    rng = np.random.default_rng(21)
    n, phi = 65536, np.exp(-1 / 50)
    e = rng.standard_normal(n) * np.sqrt(1 - phi * phi)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    d = tmp_path / "r"
    d.mkdir()
    dump_config(config_from_dict({"cvs": [{"name": "x", "kind": "distance", "atoms": [0, 1]}], "biases": [],
                                  "run": {"temperature_K": 300.0}}), str(d / "config.resolved.yaml"))
    np.savetxt(d / "colvar.dat", np.column_stack([np.arange(n), np.arange(n) * 0.1, np.zeros(n), x]),
               header="! FIELDS step time_ps bias_version x", comments="#")
    r = run(str(d), ["x"], discard=0.0)["cvs"]["x"]
    exact = np.sqrt((1 + phi) / (1 - phi) / n)
    print(f"  se {r['se']:.4f} vs exact {exact:.4f}; tau {r['tau_rows']:.1f} rows (exact {(1 + phi) / (1 - phi) / 2:.1f})")
    assert 0.6 < r["se"] / exact < 1.6
    assert 0.6 ** 2 < r["tau_rows"] / ((1 + phi) / (1 - phi) / 2) < 1.6 ** 2
    rw = run(str(d), ["x"], discard=0.0, weights="static")["cvs"]["x"]
    assert abs(rw["mean"] - r["mean"]) < 1e-12
