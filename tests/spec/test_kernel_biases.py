"""Kernel table format, the opes_kernels spec and its Sidecar method, no OpenMM and no GPU (2026-12-22, plan 12-16
tickets T131-T133)."""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
EPS = float(np.finfo(np.float64).eps)


def _cfg(n=6, d=None, **over):
    from om_sampling.spec import config_from_dict
    cvs = [{"name": f"r{i}", "kind": "distance", "atoms": [i, i + 7]} for i in range(n)]
    b = {"name": "k", "kind": "opes_kernels", "cvs": [f"r{i}" for i in range(n)], "sigma": 0.3, "barrier": 20.0,
         "pace": 10, "temperature": 300.0, "capacity": 64}
    if d is not None:
        rng = np.random.default_rng(1)
        b["projection"], b["projection_offset"] = rng.normal(size=(d, n)).tolist(), rng.normal(size=d).tolist()
    b.update(over)
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "opes_kernels"}})


def _run(m, n, steps=200, seed=0, start=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(start + steps, n))
    for k in range(start, start + steps):
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.02 * k, "cv": x[k].tolist(), "update": True, "initial": False})
    return x


@pytest.mark.parametrize("d", [None, 3])
def test_table_gradient_and_file(tmp_path, d):
    from om_sampling.bias.kernel_table import KernelTable
    rng = np.random.default_rng(3)
    k = d or 5
    A, b = (None, None) if d is None else (rng.normal(size=(d, 5)), rng.normal(size=d))
    r0 = rng.normal(size=5)
    y0 = r0 if d is None else A @ r0 + b
    t = KernelTable(cvs=tuple("abcde"), units=("nm",) * 5, centers=y0 + rng.normal(0, .5, (40, k)),
                    sigma=rng.uniform(.4, .9, (40, k)), logw=rng.normal(size=40), log_z=-1.0, log_eps=-6.0, pref=15.0,
                    A=A, b=b, version=7)
    e, g = t.energy(r0)
    h = 1e-5
    fd = [(t.energy(r0 + h * u)[0][0] - t.energy(r0 - h * u)[0][0]) / (2 * h) for u in np.eye(5)]
    # central differences: rounding eps |B| / h plus the h^2 term (measured below 1e-7 of the gradient here)
    assert np.abs(g[0] - fd).max() < 1e-6 * max(1.0, np.abs(g).max())
    t.save(str(tmp_path / "t.npz"))
    u = KernelTable.load(str(tmp_path / "t.npz"))
    assert u.differences(t) == [] and u.version == 7
    import dataclasses
    assert dataclasses.replace(t, cvs=tuple("bacde")).differences(t) == ["cvs"]
    if d is not None:
        assert dataclasses.replace(t, A=A * 1.5).differences(t) == ["A"]
    empty = KernelTable(cvs=("a",), units=("nm",), centers=[], sigma=[], logw=[], log_z=0.0, log_eps=-6.0, pref=15.0)
    assert empty.energy([0.3])[0][0] == -90.0 and empty.energy([0.3])[1][0, 0] == 0.0


def test_spec_limits():
    assert _cfg(9, 7).biases[0].parameters["sigma"] == (0.3,) * 7
    with pytest.raises(ValueError, match="1-8 kernel dimensions, got 9"):
        _cfg(9)
    with pytest.raises(ValueError, match="projection row"):
        _cfg(6, projection=[[1.0] * 5])
    with pytest.raises(ValueError, match="sigma has 6 values for 2"):
        _cfg(6, 2, sigma=[0.1] * 6)
    from om_sampling.spec import config_from_dict
    c = _cfg(9, 7)
    assert config_from_dict(c.to_dict()).biases[0].parameters == c.biases[0].parameters
    import json
    assert json.loads(json.dumps(c.biases[0].to_dict())) == c.biases[0].to_dict()      # as identity.json compares it


@pytest.mark.parametrize("n,d", [(6, None), (9, 7), (2, None)])
def test_method_weights_use_the_table_function(n, d):
    """V used for the weights (the parent's loops) = the frozen table's formula, at every deposition."""
    from om_sampling.bias.kernel_table import KernelTable
    from om_sampling.sidecar.methods import make_method
    m = make_method("opes_kernels", _cfg(n, d, capacity=500), {})
    x = _run(m, n)
    t = KernelTable.from_method(m, ["nm"] * n)
    pts = x[::7]
    v = np.array([m.bias_and_derivatives(m.project(p).tolist())[0] for p in pts])
    e = t.energy(pts)[0]
    assert np.abs(e - v).max() <= 1e3 * EPS * max(1.0, np.abs(v).max())
    assert m.forced == 0 and len(m.kernels) <= 200
    # normalisation: Zed = mean over the kernel centres of the density, recomputed from the final list
    K = m._K
    p = np.array([(K[:, 0] * np.exp(-0.5 * (((K[:, 1:1 + m.d] - c) / K[:, 1 + m.d:]) ** 2).sum(1))).sum() for c in K[:, 1:1 + m.d]])
    assert m.zed == pytest.approx(p.mean() / m.kdenorm, rel=1e-9)


def test_method_capacity_and_state():
    from om_sampling.sidecar.methods import make_method
    cfg = _cfg(6, capacity=32)
    a = make_method("opes_kernels", cfg, {})
    _run(a, 6)
    assert len(a.kernels) == 32 and a.forced > 0
    b = make_method("opes_kernels", cfg, {})
    _run(b, 6, steps=100)
    st = b.state()
    c = make_method("opes_kernels", cfg, {})
    c.load(st)
    _run(c, 6, steps=100, start=100)
    assert np.array_equal(c._K, a._K) and c.zed == a.zed and c.sum_weights == a.sum_weights and c.forced == a.forced


def test_python_and_c_loops_agree(monkeypatch):
    from om_sampling.sidecar.methods import make_method
    out = []
    for impl in ("c", "python"):
        monkeypatch.setenv("OM_ES_OPES_IMPL", impl)
        m = make_method("opes_kernels", _cfg(6, 3, capacity=40), {})
        _run(m, 6, steps=120)
        out.append((m._K.copy(), m.zed))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1] == out[1][1]


# ---- angles (T145)
def _mixed(**over):
    from om_sampling.spec import config_from_dict
    cvs = [{"name": "p", "kind": "torsion", "atoms": [0, 1, 2, 3]}, {"name": "r", "kind": "distance", "atoms": [4, 5]},
           {"name": "q", "kind": "torsion", "atoms": [6, 7, 8, 9]}]
    b = {"name": "k", "kind": "opes_kernels", "cvs": ["p", "r", "q"], "sigma": [0.4, 0.05, 0.4], "barrier": 20.0, "pace": 10,
         "temperature": 300.0, "capacity": 300, **over}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "opes_kernels"}})


def test_angle_kernels_are_smooth_across_pi_and_match_gaussians_when_narrow():
    from om_sampling.bias.kernel_table import KernelTable
    rng = np.random.default_rng(2)
    c = np.column_stack([rng.uniform(-np.pi, np.pi, 30), rng.normal(0.5, 0.05, 30)])
    kw = dict(cvs=("p", "r"), units=("rad", "nm"), centers=c, logw=rng.normal(size=30), log_z=0.0, log_eps=-7.0, pref=15.0)
    t = KernelTable(sigma=np.full((30, 2), [0.7, 0.05]), periodic=(True, False), **kw)
    d = 1e-7
    (e0, g0), (e1, g1) = t.energy([np.pi - d, 0.5]), t.energy([-np.pi + d, 0.5])
    assert abs(e0[0] - e1[0]) <= 1.01 * 2 * d * abs(g0[0, 0]) + 1e-12 and np.abs(g0 - g1).max() < 1e-4   # d^2 terms and rounding
    x = np.array([[2.9, 0.52], [-3.0, 0.47]])
    ea, ga = t.energy(x)
    eb, gb = t.energy(x + [2 * np.pi, 0.0])
    assert np.allclose(ea, eb, rtol=0, atol=1e-11) and np.allclose(ga, gb, rtol=0, atol=1e-10)
    for k in range(2):
        h = np.eye(2)[k] * 1e-5
        assert np.allclose(ga[:, k], (t.energy(x + h)[0] - t.energy(x - h)[0]) / 2e-5, rtol=1e-6, atol=1e-6)
    n1 = KernelTable(sigma=np.full((30, 2), [0.01, 0.05]), periodic=(True, False), **kw)
    n2 = KernelTable(sigma=np.full((30, 2), [0.01, 0.05]), **kw)
    p = c[:5] + [0.01, 0.0]
    assert np.abs(n1.energy(p)[0] - n2.energy(p)[0]).max() < 1e-3                    # kernel of 0.01 rad: 1 - cos = d^2 / 2
    with pytest.raises(ValueError, match="projection"):
        KernelTable(sigma=np.ones((30, 1)), periodic=(True,), A=[[1.0, 1.0]], b=[0.0], **dict(kw, centers=c[:, :1]))


def test_angle_method():
    from om_sampling.bias.kernel_table import KernelTable
    from om_sampling.sidecar.methods import make_method
    m = make_method("opes_kernels", _mixed(), {})
    rng = np.random.default_rng(0)
    x = np.column_stack([(np.pi + rng.normal(0, 0.8, 250) + np.pi) % (2 * np.pi) - np.pi, rng.normal(0.4, 0.08, 250), rng.uniform(-np.pi, np.pi, 250)])
    for k, r in enumerate(x):
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.0, "cv": r.tolist(), "update": True, "initial": False})
    t = KernelTable.from_method(m, ["rad", "nm", "rad"])
    assert t.periodic == (True, False, True) and len(m.kernels) < 250                 # merging works across the boundary
    assert (np.abs(m._K[:, [1, 3]]) <= np.pi).all()
    v = [m.bias_and_derivatives(r.tolist()) for r in x[::9]]
    e, g = t.energy(x[::9])
    assert np.abs(e - [a for a, _ in v]).max() < 1e-11 and np.abs(g - [b for _, b in v]).max() < 1e-9
    P = m._vals(m._K, m._K[:, 1:4]).sum()                                             # Zed kept incrementally = from scratch
    assert m.zed == pytest.approx(P / m.kdenorm / len(m.kernels), rel=1e-9)
    n = make_method("opes_kernels", _mixed(), {})
    n.load(m.state())
    assert n.bias_and_derivatives(x[3].tolist()) == m.bias_and_derivatives(x[3].tolist())
    with pytest.raises(ValueError, match="cannot go through a projection"):
        make_method("opes_kernels", _mixed(projection=[[1.0, 1.0, 1.0]], sigma=0.3), {})
