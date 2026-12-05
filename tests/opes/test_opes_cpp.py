"""OPES per-kernel loops in C++ (1126-03, 2026-11-27, user "如果c++快 那就c++"; sidecar/methods/opes.py,
backends/molink/ost_opes_host.cpp): bitwise the Python loops (OM_ES_OPES_IMPL=python), on periodic / non-periodic / mixed
1-3 D OPES and OPES_EXPLORE, one walker and rounds of several walkers, recursive merging on and off, few-kernel and
incremental Zed branches: after every deposition every kernel, zed, counter, sums, the bias of the sample and (every
10th) the table are compared as uint64. The real 50 ns PTP1B states: experiments/2026-11-27_boundary_perf
verify_onsample.py (G0-G2, 60 updates each, bitwise)."""
import math

import numpy as np
import pytest

from om_sampling.sidecar.methods.opes import OPESMethod
from om_sampling.sidecar.methods.opes_explore import OPESExploreMethod
from om_sampling.spec import config_from_dict

CVS = [{"name": "phi", "kind": "torsion", "atoms": [0, 1, 2, 3]},
       {"name": "psi", "kind": "torsion", "atoms": [1, 2, 3, 4]},
       {"name": "d", "kind": "distance", "atoms": [0, 4]},
       {"name": "e", "kind": "distance", "atoms": [1, 4]}]
CASES = {  # name: (kind, cvs, grid_min, grid_max, grid_bin, sigma, extra)
    "1d_periodic": ("opes_metad", ["phi"], ["-pi"], ["pi"], [60], [0.25], {}),
    "2d_periodic": ("opes_metad", ["phi", "psi"], ["-pi", "-pi"], ["pi", "pi"], [40, 40], [0.3, 0.3], {}),
    "2d_mixed": ("opes_metad", ["phi", "d"], ["-pi", 0.2], ["pi", 2.2], [40, 30], [0.3, 0.1], {}),
    "3d_nonperiodic_nomerge": ("opes_metad", ["d", "e", "psi"], [0.2, 0.2, "-pi"], [2.2, 2.2, "pi"], [12, 12, 12],
                               [0.15, 0.15, 0.4], {"recursive_merge_off": True}),
    "2d_explore": ("opes_explore", ["phi", "psi"], ["-pi", "-pi"], ["pi", "pi"], [40, 40], [0.3, 0.3], {}),
}


def _method(case, impl, monkeypatch, walkers):
    kind, cvs, gmin, gmax, gbin, sigma, extra = CASES[case]
    b = dict({"name": "b", "kind": kind, "cvs": cvs, "sigma": sigma, "pace": 100, "barrier": 30.0,
              "temperature": 300.0, "grid_min": gmin, "grid_max": gmax, "grid_bin": gbin}, **extra)
    cfg = config_from_dict({"cvs": CVS, "biases": [b]})
    monkeypatch.setenv("OM_ES_OPES_IMPL", impl)
    cls = OPESExploreMethod if kind == "opes_explore" else OPESMethod
    return cls(cfg, {"walkers": walkers} if kind != "opes_explore" else {})


def _snapshot(m):
    k = np.array([x for kk in m.kernels for x in (kk[0], *kk[1], *kk[2])], dtype=np.float64)
    s = np.array([m.zed, float(m.counter), m.sum_weights, m.sum_weights2, m.kdenorm], dtype=np.float64)
    b = np.array(np.ravel(m.last["bias"]) if m.last else [], dtype=np.float64)
    return k, s, b


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("walkers", [1, 3])
def test_cpp_equals_python(case, walkers, monkeypatch):
    if walkers > 1 and CASES[case][0] == "opes_explore":
        pytest.skip("opes_explore: one walker only")
    runs = {}
    for impl in ("python", "c"):
        m = _method(case, impl, monkeypatch, walkers)
        rng = np.random.default_rng(1127)
        x = rng.uniform(-1.0, 1.0, (walkers, len(CVS)))
        out = []
        for r in range(150):
            x += rng.normal(0, 0.25, x.shape)
            x[:, 2:] = np.abs(x[:, 2:]) % 1.8 + 0.3          # distances inside their grid
            samples = [{"step": 100 * (r + 1), "sim_time_ps": 0.2 * (r + 1), "cv": [float(v) for v in x[w]],
                        "update": True, "initial": False, "walker_id": w} for w in range(walkers)]
            if walkers == 1:
                m.on_sample(samples[0])
            else:
                m.on_round(samples)
            out.append(_snapshot(m))
            if r % 10 == 9:
                out.append((m.grid_values(),))
        runs[impl] = (out, len(m.kernels))
    (py, nk_py), (c, nk_c) = runs["python"], runs["c"]
    assert nk_py == nk_c
    for a, b in zip(py, c):
        for u, v in zip(a, b):
            assert u.shape == v.shape and np.array_equal(u.view(np.uint64), v.view(np.uint64))
    print(f"\n  {case} walkers {walkers}: {len(py)} snapshots bitwise equal, {nk_c} kernels at the end")
    assert nk_c > 5 and math.isfinite(float(py[-2][1][0]))
