"""site_match and sprint (backends/torch/match.py, 2026-12-23): torch vs the numpy reference (damped Newton / eigh); autograd vs
central differences; rigid motion across the cell and no net force; swapping atoms; limits; convergence of the inner solver over strengths
and crowding; too many atoms -> NaN; refusals; CUDA + graphs = Reference."""
import numpy as np
import pytest
import torch

EPS64 = np.finfo(np.float64).eps
BOX = np.diag([2.4, 2.5, 2.6])
N = 30
W = tuple(range(8, N))


def _spec(name, kind, atoms, **p):
    from om_sampling.spec.cv import CVSpec
    return CVSpec(name, kind, atoms, True, p)


def _cvs():
    from om_sampling.cv import resolve
    nodes = (0, (1, 2), 3, 4, 5, 6, 7, 8, 9)
    g = dict(r_on=0.2, r_off=0.9)
    return resolve([_spec("m", "site_match", (0, (1, 2), 3, 4, 5, W), r_on=0.15, r_off=0.5),
                    _spec("m3", "site_match", (0, (1, 2), 3, 4, 5, W), r_on=0.15, r_off=0.5, strength=1000.0),
                    _spec("lam", "sprint", nodes, **g), _spec("tot", "sprint", nodes, component="total", **g),
                    _spec("nd", "sprint", nodes, component="node", index=2, **g),
                    _spec("rk", "sprint", nodes, component="rank", index=3, **g)], None, N)


def _frame(seed, width=0.28):
    return np.random.default_rng(seed).normal(0, width, (N, 3))


def _set(cvs, script=True):
    from om_sampling.backends.torch import CVSet
    f = CVSet(cvs, [12.0] * N, True)
    return torch.jit.script(f) if script else f


def _eval(f, x):
    xt = torch.tensor(x, requires_grad=True)
    s = f(xt, torch.tensor(BOX))
    g = [torch.autograd.grad(s[i], xt, retain_graph=True)[0].numpy() for i in range(len(s))]
    return s.detach().numpy(), np.array(g)


@pytest.mark.cpu
def test_vs_reference_and_forces():
    from om_sampling.cv.reference import evaluate
    cvs = _cvs()
    f = _set(cvs)
    wv, wf = np.zeros(len(cvs)), np.zeros(len(cvs))
    for seed in (1, 2, 3):
        x = (_frame(seed) + np.array([2.35, 0.1, 2.5])) % np.diag(BOX)
        s, g = _eval(f, x)
        ref = evaluate(cvs, x, BOX, [12.0] * N)
        wv = np.maximum(wv, [abs(s[i] - ref[c.name]) / max(1.0, abs(ref[c.name])) for i, c in enumerate(cvs)])
        fd = np.zeros_like(g)
        for a in range(N):
            for k in range(3):
                e = np.zeros_like(x)
                e[a, k] = 1e-6
                v = [f(torch.tensor(x + q * e), torch.tensor(BOX)).detach().numpy() for q in (1, -1)]
                fd[:, a, k] = (v[0] - v[1]) / 2e-6
        wf = np.maximum(wf, np.abs(g - fd).max((1, 2)) / np.maximum(1.0, np.abs(fd).max((1, 2))))
        assert np.abs(g.sum(1)).max() < 1e-12 * max(1.0, np.abs(g).max())
    print("\n " + "\n ".join(f"{c.name:4s} {s[i]:.5g}: value {wv[i]:.1e}, gradient {wf[i]:.1e}" for i, c in enumerate(cvs)))
    assert (wv <= 1e4 * EPS64).all() and (wf < 1e-6).all()


@pytest.mark.cpu
def test_motion_and_swaps():
    from om_sampling.cv import resolve
    x = _frame(4)
    cvs = _cvs()
    s0, g0 = _eval(_set(cvs), x)
    q = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    s1, _ = _eval(_set(cvs), (x @ q.T + np.array([2.3, 0.0, 2.55])) % np.diag(BOX))
    assert np.abs(s1 - s0).max() <= 1e4 * EPS64 * max(1.0, np.abs(s0).max())
    y = x.copy()
    y[[8, 20, 13]] = x[[20, 13, 8]]                                                 # waters change places
    s2, g2 = _eval(_set(cvs[:2]), y)
    assert np.abs(s2 - s0[:2]).max() <= 1e4 * EPS64 * 5 and np.abs(g2[:, [8, 20, 13]] - g0[:2][:, [20, 13, 8]]).max() < 1e-10
    perm = resolve([_spec("t", "sprint", (9, 8, 3, 7, (1, 2), 0, 6, 5, 4), component="total", r_on=0.2, r_off=0.9)], None, N)
    assert abs(_eval(_set(perm), x)[0][0] - s0[3]) <= 1e4 * EPS64 * s0[3]


@pytest.mark.cpu
def test_site_match_limits():
    """one atom between two sites fills one, not two; far atoms count nothing; crowding fills every site"""
    from om_sampling.cv import resolve
    c = resolve([_spec("m", "site_match", (0, 1, W), r_on=0.2, r_off=0.5, strength=1e4)], None, N)
    f = _set(c)
    x = np.zeros((N, 3)) + [1.2, 1.2, 1.2]
    x[0], x[1] = [0.0, 0, 0], [0.2, 0, 0]
    assert abs(_eval(f, x)[0][0]) < 1e-13
    x[8] = [0.1, 0, 0]
    one = _eval(f, x)[0][0]
    x[9] = [0.1, 0.05, 0]
    two = _eval(f, x)[0][0]
    print(f"  one atom at two sites {one:.4f}, two atoms {two:.4f}")
    assert 0.95 < one < 1.0 + 1e-12 and 1.9 < two < 2.0
    s = resolve([_spec("m", "site_match", (0, W), r_on=0.2, r_off=0.5)], None, N)
    x[9] = [1.2, 1.2, 1.2]
    assert _eval(_set(s), x)[0][0] == pytest.approx(1 - (np.sqrt(1 + 400.0) - 1) / 200.0, abs=1e-12)      # a + 100 a^2 = 1


@pytest.mark.cpu
def test_solver_converges():
    """inner solver against the reference: strengths up to 1e4, loose to crowded, 12 sites"""
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import evaluate
    worst = 0.0
    for strength in (1.0, 100.0, 1e4):
        c = resolve([_spec("m", "site_match", tuple(range(12)) + (tuple(range(12, N)),), r_on=0.1, r_off=0.6, strength=strength)], None, N)
        f = _set(c, script=False)
        for width in (0.05, 0.15, 0.3, 0.6):
            for seed in range(5):
                x = _frame(seed, width)
                v, ref = float(f(torch.tensor(x), torch.tensor(BOX))[0]), evaluate(c, x, BOX, [12.0] * N)["m"]
                worst = max(worst, abs(v - ref))
                assert abs(v - ref) < 1e-9, (strength, width, seed, v, ref)
    print(f"  worst |torch - reference| {worst:.1e}")
    # sparse, periodic: here 4 Newton steps were 1e-5 off (2026-12-23)
    from om_sampling.backends.torch.match import SiteMatchBlock
    tri, n, worst = np.array([[3.0, 0, 0], [0.5, 3.0, 0], [0.3, -0.4, 3.0]]), 80, 0.0
    c = resolve([_spec("m", "site_match", tuple(range(12)) + (tuple(range(12, n)),), r_on=0.2, r_off=0.7, strength=1e4, max_atoms=68)], None, n)
    b = SiteMatchBlock([[i] for i in range(12)], list(range(12, n)), 0.2, 0.7, 1e4, 68, True)
    for seed in range(1000, 1060):
        x = np.random.default_rng(seed).uniform(0, 3, (n, 3))
        worst = max(worst, abs(float(b(torch.tensor(x), torch.tensor(tri))) - evaluate(c, x, tri, [12.0] * n)["m"]))
    print(f"  sparse: {worst:.1e}")
    assert worst < 1e-9


@pytest.mark.cpu
def test_refusals_and_nan():
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import readout_only
    ok = dict(r_on=0.2, r_off=0.5)
    for kind, atoms, p in (("site_match", (0, W), dict(ok, strength=0)), ("site_match", (0, W), dict(ok, foo=1)), ("site_match", (8, W), ok),
                           ("sprint", (0, 1, 2), dict(ok, component="x")), ("sprint", (0, 1, 2), dict(ok, component="node")),
                           ("sprint", (0, 1, 2), dict(ok, component="rank", index=4)), ("sprint", (0, 1), {"r_on": 0.5, "r_off": 0.2})):
        with pytest.raises(ValueError):
            resolve([_spec("q", kind, atoms, **p)], None, N)
    assert [readout_only(c) for c in _cvs()] == [False] * 5 + [True]
    c = resolve([_spec("m", "site_match", (0, W), max_atoms=3, **ok)], None, N)
    s, g = _eval(_set(c), np.zeros((N, 3)) + 0.01 * np.arange(N)[:, None])
    assert np.isnan(s[0]) and np.isnan(g[0]).any()


@pytest.mark.gpu
def test_cuda_graphs():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    out = {}
    for plat, graphs in (("Reference", False), ("CUDA", True)):
        s = mm.System()
        for _ in range(N):
            s.addParticle(12.0)
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        cvs = _cvs()[:5]
        pa = PathABias(cvs, [BiasSpec(f"b{c.name}", "harmonic", (c.name,), {"kappa": 20.0, "at": 0.5}) for c in cvs], s, None,
                       cuda_graphs=graphs, readout_device="cpu")
        assert pa.force_index is not None
        c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat), {"Precision": "double"} if plat == "CUDA" else {})
        c.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        for k in range(3):
            c.setPositions(_frame(k) * u.nanometer)
            st = c.getState(getEnergy=True, getForces=True)
            out[plat, k] = st.getPotentialEnergy()._value, np.array(st.getForces(asNumpy=True)._value)
    for k in range(3):
        (e0, f0), (e1, f1) = out["Reference", k], out["CUDA", k]
        print(f"  E {e1:.8f} rel {abs(e1 - e0) / abs(e0):.1e}, F rel {np.abs(f1 - f0).max() / np.abs(f0).max():.1e}")
        assert abs(e1 - e0) <= 1e-8 * abs(e0) and np.abs(f1 - f0).max() <= 1e-7 * np.abs(f0).max()
