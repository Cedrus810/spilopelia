"""cavity_volume, pocket_water (plan 12-16 T143) and graph_heat_trace, graph_fiedler, piv (T144), 2026-12-22.

torch vs the numpy loops / eigen-decomposition; autograd vs central differences (h 1e-6, rel 1e-6 as the other CV
tests); rigid motion across the cell boundary and zero net force; permutations; voxel refinement; degenerate spectra;
limits (components, broken link); too many waters -> NaN; readout-only kinds refuse a bias; CUDA + graphs = Reference."""
import numpy as np
import pytest
import torch

EPS64 = np.finfo(np.float64).eps
BOX = np.diag([2.4, 2.5, 2.6])
N = 30
POCKET, WATER = tuple(range(3, 15)), tuple(range(15, N))
GEO = {"box_min": [-0.3, -0.25, -0.2], "box_max": [0.3, 0.25, 0.3], "spacing": 0.1, "radius": 0.17, "smooth": 0.05}


def _spec(name, kind, atoms, p):
    from om_sampling.spec.cv import CVSpec
    return CVSpec(name, kind, atoms, True, p)


def _cvs(**w):
    from om_sampling.cv import resolve
    nodes = (0, (1, 2), 3, 4, 5, 15, 16, 17)
    rad = [0.15 + 0.005 * i for i in range(len(POCKET))]
    return resolve([
        _spec("vol", "cavity_volume", (0, (1, 3), 2, POCKET), GEO),
        _spec("vr", "cavity_volume", (0, 1, 2, POCKET), dict(GEO, radius=rad)),
        _spec("wat", "pocket_water", (0, 1, 2, POCKET, WATER), dict(GEO, **w)),
        _spec("heat", "graph_heat_trace", nodes, {"r_on": 0.2, "r_off": 0.6, "t": 4.0}),
        _spec("lam", "graph_fiedler", nodes, {"r_on": 0.3, "r_off": 1.2}),
        _spec("pq", "piv", (POCKET, WATER), {"r_on": 0.2, "r_off": 0.6, "power": 3}),
        _spec("rk", "piv", (POCKET, WATER), {"r_on": 0.1, "r_off": 0.9, "rank": 40})], None, N)


def _frame(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.28, (N, 3))
    x[:3] = [[0, 0, 0], [0.5, 0.02, 0], [0.05, 0.5, 0.03]]
    return x


def _eval(cvs, x, script=True):
    from om_sampling.backends.torch import CVSet
    f = CVSet(cvs, [12.0] * N, True)
    f = torch.jit.script(f) if script else f
    xt = torch.tensor(x, requires_grad=True)
    s = f(xt, torch.tensor(BOX))
    g = [torch.autograd.grad(s[i], xt, retain_graph=True)[0].numpy() for i in range(len(cvs))]
    return s.detach().numpy(), np.array(g)


@pytest.mark.cpu
def test_vs_reference_and_forces():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs()
    f = torch.jit.script(CVSet(cvs, [12.0] * N, True))
    wv, wf = np.zeros(len(cvs)), np.zeros(len(cvs))
    for seed in (1, 2):
        x = (_frame(seed) + np.array([2.35, 0.1, 2.5])) % np.diag(BOX)            # straddles the cell boundary
        s, g = _eval(cvs, x)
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
        assert np.abs(g.sum(1)).max() < 1e-12 * max(1.0, np.abs(g).max())        # no net force: the voxels push back
    print("\n " + "\n ".join(f"{c.name:5s} {s[i]:.5g}: value {wv[i]:.1e}, gradient {wf[i]:.1e}" for i, c in enumerate(cvs)))
    assert (wv <= 1e4 * EPS64).all() and (wf < 1e-6).all()


@pytest.mark.cpu
def test_rigid_motion_and_permutation():
    from om_sampling.cv import resolve
    x = _frame(3)
    cvs = _cvs()
    s0, g0 = _eval(cvs, x)
    q = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    q *= np.sign(np.linalg.det(q))
    s1, _ = _eval(cvs, (x @ q.T + np.array([2.3, 0.0, 2.55])) % np.diag(BOX))
    assert np.abs(s1 - s0).max() <= 1e4 * EPS64 * max(1.0, np.abs(s0).max())
    rng = np.random.default_rng(5)
    perm = resolve([_spec("w", "pocket_water", (0, 1, 2, tuple(rng.permutation(POCKET).tolist()), tuple(rng.permutation(WATER).tolist())), GEO),
                    _spec("h", "graph_heat_trace", (17, 5, (1, 2), 4, 16, 0, 15, 3), {"r_on": 0.2, "r_off": 0.6, "t": 4.0}),
                    _spec("p", "piv", (tuple(rng.permutation(WATER).tolist()), POCKET), {"r_on": 0.2, "r_off": 0.6, "power": 3})], None, N)
    s2, g2 = _eval(perm, x)
    for i, j in ((0, 2), (1, 3), (2, 5)):
        assert abs(s2[i] - s0[j]) <= 1e4 * EPS64 * max(1.0, abs(s0[j])) and np.abs(g2[i] - g0[j]).max() <= 1e-11 * max(1.0, np.abs(g0[j]).max())


@pytest.mark.cpu
def test_volume_limits_and_refinement():
    from om_sampling.cv import resolve
    x = _frame(3)
    x[3:] = 1.2 + 0.05 * np.arange(N - 3)[:, None] % 0.2                          # everything far from the box
    full = 0.6 * 0.5 * 0.5
    one = x.copy()
    one[3] = [0.02, 0.01, 0.03]                                                   # one atom inside: a hole of about 4/3 pi r^3
    v = {}
    for h in (0.1, 0.05, 0.025, 0.0125):
        c = resolve([_spec("v", "cavity_volume", (0, 1, 2, POCKET), dict(GEO, spacing=h, alpha=8.0))], None, N)
        s, _ = _eval(c, x, script=False)
        assert s[0] == pytest.approx(full, rel=1e-12)
        v[h] = _eval(c, one, script=False)[0][0]
    err = [abs(v[h] - v[0.0125]) for h in (0.1, 0.05, 0.025)]
    print(f"  hole {full - v[0.0125]:.5f} nm^3 (sphere of radius 0.17: {4 / 3 * np.pi * 0.17 ** 3:.5f}); voxel error {err}")
    assert err[0] > err[1] > err[2] and err[1] < 2e-3 * full                      # measured 1.6e-3 at 0.05 nm
    assert 4 / 3 * np.pi * 0.12 ** 3 < full - v[0.0125] < 4 / 3 * np.pi * 0.22 ** 3


@pytest.mark.cpu
def test_graph_limits_and_degenerate_spectrum():
    from om_sampling.cv import resolve
    p = {"r_on": 0.2, "r_off": 0.6}
    ring = np.array([[0.4 * np.cos(a), 0.4 * np.sin(a), 0] for a in 2 * np.pi * np.arange(6) / 6]) + 0.9     # pairs of equal eigenvalues
    x = np.zeros((N, 3)) + 0.9
    x[:6] = ring
    c = resolve([_spec("h", "graph_heat_trace", (0, 1, 2, 3, 4, 5), dict(p, t=2.0))], None, N)
    s, g = _eval(c, x)
    fd = np.zeros((6, 3))
    for a in range(6):
        for k in range(3):
            e = np.zeros_like(x)
            e[a, k] = 1e-6
            fd[a, k] = (_eval(c, x + e, False)[0][0] - _eval(c, x - e, False)[0][0]) / 2e-6
    assert np.abs(g[0][:6] - fd).max() < 1e-6 * max(1.0, np.abs(fd).max())
    two = np.zeros((N, 3))
    two[:3] = [[0, 0, 0], [0.15, 0, 0], [0, 0.15, 0]]
    two[3:5] = [[1.2, 0, 0], [1.2, 0.15, 0]]
    two[5] = [0.6, 1.2, 1.2]                                                      # 3 + 2 nodes and an isolated one
    c = resolve([_spec("h", "graph_heat_trace", (0, 1, 2, 3, 4, 5), dict(p, t=30.0)),
                 _spec("f", "graph_fiedler", (0, 1, 2, 3, 4, 5), p)], None, N)
    s, _ = _eval(c, two)
    assert s[0] == pytest.approx(3.0, abs=1e-10) and abs(s[1]) < 1e-12             # three components


@pytest.mark.cpu
def test_refusals():
    from om_sampling.spec import config_from_dict
    x = _frame(1)
    s, g = _eval(_cvs(max_waters=2), x)
    assert np.isnan(s[2]) and np.isnan(g[2][list(WATER)]).all() and np.isfinite(s[[0, 1, 3, 4, 5, 6]]).all()
    cvs = [{"name": "f", "kind": "graph_fiedler", "atoms": [0, 1, 2], "r_on": 0.2, "r_off": 0.5},
           {"name": "c", "kind": "combine", "args": ["f"], "coefficients": [2.0]}]
    config_from_dict({"cvs": cvs, "biases": []})
    with pytest.raises(ValueError, match=r"\['f'\] are readouts only"):
        config_from_dict({"cvs": cvs, "biases": [{"name": "h", "kind": "harmonic", "cvs": ["c"], "kappa": 1.0, "at": 0.0}]})


@pytest.mark.gpu
def test_cuda_graphs_match_reference():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    if "CUDA" not in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]:
        pytest.skip("no CUDA platform")
    res = []
    for plat, graphs in (("Reference", False), ("CUDA", True)):
        s = mm.System()
        for _ in range(N):
            s.addParticle(12.0)
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in BOX])
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        for _ in range(N):
            nb.addParticle(0.0, 0.1, 0.0)
        s.addForce(nb)
        cvs = _cvs()
        PathABias(cvs, [BiasSpec(f"b{c.name}", "harmonic", (c.name,), {"kappa": 50.0, "at": 0.1}) for c in cvs if c.name not in ("lam", "rk")],
                  s, None, cuda_graphs=graphs, readout_device="cpu")
        c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat), {"Precision": "double"} if plat == "CUDA" else {})
        for seed in (1, 2, 1):
            c.setPositions(_frame(seed) * u.nanometer)
            st = c.getState(getEnergy=True, getForces=True)
            res.append((st.getPotentialEnergy()._value, np.array(st.getForces(asNumpy=True)._value)))
            # the frozen module's force = autograd of the plain Python one (freeze must not drop a gradient)
            v, g = _eval(cvs, _frame(seed), script=False)
            keep = [i for i, q in enumerate(cvs) if q.name not in ("lam", "rk")]
            want = -sum(50.0 * (v[i] - 0.1) * g[i] for i in keep)
            assert np.abs(res[-1][1] - want).max() < 1e-7 * np.abs(want).max()
    for (e0, f0), (e1, f1) in zip(res[:3], res[3:]):
        assert abs(e1 - e0) < 1e-8 * max(1.0, abs(e0)) and np.abs(f1 - f0).max() < 1e-7 * max(1.0, np.abs(f0).max())
