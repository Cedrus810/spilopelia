"""C3 (docs/design_boundary_binary.md, 2026-11-27): OPESMethod.state() gives the kernels as one float64 array n x (1+2d);
load() takes it and the former list form. Round trips are bitwise, and a method loaded from either form continues
bitwise the same (every kernel, zed, counter, sums after further depositions)."""
import numpy as np

from om_sampling.sidecar.methods.opes import OPESMethod
from om_sampling.spec import config_from_dict

CVS = [{"name": "a", "kind": "distance", "atoms": [0, 1]}, {"name": "b", "kind": "torsion", "atoms": [0, 1, 2, 3]}]


def _method():
    b = {"name": "op", "kind": "opes_metad", "cvs": ["a", "b"], "sigma": [0.1, 0.3], "pace": 10, "barrier": 20.0,
         "temperature": 300.0, "grid_min": [0.2, "-pi"], "grid_max": [2.2, "pi"], "grid_bin": [40, 40]}
    return OPESMethod(config_from_dict({"cvs": CVS, "biases": [b]}), {})


def _walk(m, k0, n, seed):
    rng = np.random.default_rng(seed)
    x = np.array([1.0, 0.0])
    for k in range(n):
        x = x + rng.normal(0, 0.2, 2)
        x[0] = abs(x[0]) % 1.8 + 0.3
        x[1] = (x[1] + np.pi) % (2 * np.pi) - np.pi
        m.on_sample({"step": 10 * (k0 + k + 1), "sim_time_ps": 0.02 * (k0 + k + 1), "cv": [float(x[0]), float(x[1])],
                     "update": True, "initial": False})


def _snap(m):
    return (np.array([v for kk in m.kernels for v in (kk[0], *kk[1], *kk[2])]),
            np.array([m.zed, m.counter, m.sum_weights, m.sum_weights2]))


def test_state_roundtrip_and_continuation():
    m = _method()
    _walk(m, 0, 120, 1)
    st = m.state()
    assert isinstance(st["kernels"], np.ndarray) and st["kernels"].shape == (len(m.kernels), 5)
    old = dict(st, kernels=[[k[0], list(k[1]), list(k[2])] for k in m.kernels])   # the former list form
    flat = dict(st, kernels=st["kernels"].tolist())                                  # the C3 form through JSON
    a, b, c = _method(), _method(), _method()
    a.load(st)
    b.load(old)
    c.load(flat)
    for x in (a, b, c):
        for u, v in zip(_snap(m), _snap(x)):
            assert np.array_equal(u.view(np.uint64), v.view(np.uint64))
        assert np.array_equal(x._K.view(np.uint64), m._K.view(np.uint64))
    for x in (m, a, b, c):
        _walk(x, 120, 60, 2)
    for x in (a, b, c):
        for u, v in zip(_snap(m), _snap(x)):
            assert np.array_equal(u.view(np.uint64), v.view(np.uint64))
    print(f"\n  {len(m.kernels)} kernels: state() / load() of both forms bitwise, continuation bitwise")
