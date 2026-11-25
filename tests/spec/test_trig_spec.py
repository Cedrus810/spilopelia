"""kind trig (docs/design_ptp1b_base.md §1, B1): spec validation, the numpy reference, nesting with combine. CPU only.
Reference values are written out by hand (c * cos / sin(n * wrap(x - x0)), wrap into [-pi, pi) for a torsion)."""
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _cfg(extra_cvs, base=None):
    from om_sampling.spec import config_from_dict
    base = base or [{"name": "a", "kind": "distance", "atoms": [0, 1], "pbc": False},
                    {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3], "pbc": False}]
    return config_from_dict({"cvs": base + extra_cvs})


@pytest.mark.parametrize("cv, msg", [
    ({"name": "x", "kind": "trig", "args": ["a", "t"], "function": "cos"}, "exactly one argument"),
    ({"name": "x", "kind": "trig", "args": ["a"], "function": "tan"}, "function must be one of"),
    ({"name": "x", "kind": "trig", "args": ["a"], "function": "cos", "atoms": [0]}, "takes no atoms"),
    ({"name": "x", "kind": "trig", "args": ["a"], "function": "cos", "multiplier": float("inf")}, "finite"),
    ({"name": "x", "kind": "trig", "args": ["a"], "function": "cos", "phase": 1.0}, "unknown"),
])
def test_spec_errors(cv, msg):
    with pytest.raises(ValueError, match=msg):
        _cfg([cv])


def test_resolve_errors():
    from om_sampling.cv.selection import resolve
    cfg = _cfg([{"name": "x", "kind": "trig", "args": ["t"], "function": "sin", "multiplier": 1.5}])
    with pytest.raises(ValueError, match="integer multiplier"):
        resolve(cfg.cvs, None, 4)
    cfg = _cfg([{"name": "x", "kind": "trig", "args": ["x"], "function": "sin"}])
    with pytest.raises(ValueError, match="cannot use itself"):
        resolve(cfg.cvs, None, 4)
    cfg = _cfg([{"name": "x", "kind": "trig", "args": ["nope"], "function": "sin"}])
    with pytest.raises(ValueError, match="not CVs of this config"):
        resolve(cfg.cvs, None, 4)
    # a non-integer multiplier of a non-periodic CV is fine
    resolve(_cfg([{"name": "x", "kind": "trig", "args": ["a"], "function": "sin", "multiplier": 1.5}]).cvs, None, 4)


def test_reference_values_and_nesting():
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import combine_depth, resolve
    from om_sampling.spec import config_from_dict
    cvs = [
        # outer first: a combine of a trig, and a trig of a combine
        {"name": "outer", "kind": "combine", "args": ["ct", "sa"], "coefficients": [2.0, -1.0], "powers": [2, 1]},
        {"name": "a", "kind": "distance", "atoms": [0, 1], "pbc": False},
        {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3], "pbc": False},
        {"name": "ct", "kind": "trig", "args": ["t"], "function": "cos", "offset": 3.0, "multiplier": 2},
        {"name": "st", "kind": "trig", "args": ["t"], "function": "sin", "coefficient": 0.5},
        {"name": "ca", "kind": "combine", "args": ["a", "t"], "coefficients": [1.0, 0.3], "offsets": [0.1, 0.0],
         "powers": [2, 1]},
        {"name": "sa", "kind": "trig", "args": ["ca"], "function": "sin", "coefficient": 1.5, "offset": -0.2,
         "multiplier": 0.7},
    ]
    cfg = config_from_dict({"cvs": cvs})
    rc = resolve(cfg.cvs, None, 4)
    depth = combine_depth(rc)
    assert depth == {"outer": 2, "ct": 0, "st": 0, "ca": 0, "sa": 1}
    x = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.2, 0.12, 0.0], [0.3, 0.1, -0.11]])
    v = evaluate(rc, x, None, np.ones(4), use_pbc=False)
    t, a = v["t"], v["a"]

    def wrap(d):
        return d - 2 * math.pi * math.floor((d + math.pi) / (2 * math.pi))
    ct = math.cos(2 * wrap(t - 3.0))
    st = 0.5 * math.sin(t)
    ca = (a - 0.1) ** 2 + 0.3 * t
    sa = 1.5 * math.sin(0.7 * (ca + 0.2))
    outer = 2.0 * ct ** 2 - sa
    for k, ref in (("ct", ct), ("st", st), ("ca", ca), ("sa", sa), ("outer", outer)):
        print(f"  {k}: {v[k]:.15f} vs {ref:.15f}")
        assert abs(v[k] - ref) <= 64 * np.finfo(float).eps * max(1.0, abs(ref))
    # wrap: cos(2 (t - 3)) with t near -3 (difference beyond -pi) equals the unwrapped value for an integer n
    assert abs(math.cos(2 * (t - 3.0)) - ct) < 1e-12


def test_to_dict_roundtrip():
    from om_sampling.spec import config_from_dict
    cfg = _cfg([{"name": "x", "kind": "trig", "args": ["t"], "function": "cos", "coefficient": 2.0, "offset": 0.5,
                 "multiplier": 3}])
    d = cfg.to_dict()
    x = [c for c in d["cvs"] if c["name"] == "x"][0]
    assert x == {"name": "x", "kind": "trig", "args": ["t"], "function": "cos", "coefficient": 2.0, "offset": 0.5,
                 "multiplier": 3.0, "units": ""}
    assert config_from_dict(d).cvs[-1] == cfg.cvs[-1]
