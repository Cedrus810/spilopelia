"""opes_metad excluded_region (OPES flooding; 2026-12-16, TODOLIST 1215 H18).

Method level: a stream of samples, some inside the box: the state after the stream equals the state after the same
stream with the in-box samples removed (kernels, counter, sum_weights, zed: exact equality, the same operations);
in-box samples deposit nothing. Spec: bad entries refused; an unknown CV refused by the method; still refused for
opes_explore (not implemented there).
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _cfg(excl):
    from om_sampling.spec import config_from_dict
    b = {"name": "o", "kind": "opes_metad", "cvs": ["x"], "sigma": [0.05], "barrier": 20.0, "pace": 10,
         "temperature": 300.0, "grid_min": [-2.0], "grid_max": [2.0], "grid_bin": [200]}
    if excl is not None:
        b["excluded_region"] = excl
    return config_from_dict({"cvs": [{"name": "x", "kind": "distance", "atoms": [0, 1]},
                                     {"name": "y", "kind": "distance", "atoms": [1, 2]}], "biases": [b]})


def test_excluded_samples_change_nothing():
    from om_sampling.sidecar.methods import make_method
    rng = np.random.default_rng(2)
    xs, ys = rng.uniform(-1.5, 1.5, 300), rng.uniform(0, 1, 300)
    inside = (xs >= 0.5) & (ys <= 0.6)
    a = make_method("opes", _cfg([["x", 0.5, 2.0], ["y", 0.0, 0.6]]), {})
    b = make_method("opes", _cfg(None), {})
    for k, (x, y) in enumerate(zip(xs, ys)):
        smp = {"step": 10 * (k + 1), "sim_time_ps": 0.02 * (k + 1), "cv": [x, y], "update": True, "initial": False}
        a.on_sample(smp)
        if not inside[k]:
            b.on_sample(smp)
    sa, sb = a.state(), b.state()
    print(f"  {inside.sum()} of 300 samples inside the box; kernels {len(a.kernels)}")
    assert 30 < inside.sum() < 270
    assert a.kernels == b.kernels and a.counter == b.counter and a.sum_weights == b.sum_weights and a.zed == b.zed
    assert sa.keys() == sb.keys()


def test_refusals():
    from om_sampling.sidecar.methods import make_method
    with pytest.raises(ValueError, match="excluded_region"):
        _cfg([["x", 1.0, 0.5]])
    with pytest.raises(ValueError, match="not CVs"):
        make_method("opes", _cfg([["z", 0.0, 1.0]]), {})
    from om_sampling.spec import config_from_dict
    with pytest.raises(ValueError, match="not supported|unknown"):
        config_from_dict({"cvs": [{"name": "x", "kind": "distance", "atoms": [0, 1]}],
                          "biases": [{"name": "o", "kind": "opes_explore", "cvs": ["x"], "sigma": [0.05],
                                      "barrier": 20.0, "pace": 10, "temperature": 300.0, "grid_min": [-2.0],
                                      "grid_max": [2.0], "grid_bin": [200], "excluded_region": [["x", 0.0, 1.0]]}]})
