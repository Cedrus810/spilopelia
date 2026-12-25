"""bridge2 CV (2026-12-22, plan 12-16 ticket T142): two-water bridges.

Hand frame A - k - l - B (the chain counts once, the one-water path not at all); torch vs the plain numpy double sum on
random periodic frames across the cell boundary, with an atom shared between A and K; invariance under renumbering the
waters; no water near A or B -> exactly 0 with zero gradient; autograd vs central differences (h 1e-6, rel 1e-6 as
test_bridge); more atoms in range than max_waters -> NaN value and gradient; CUDA + graphs = Reference."""
import numpy as np
import pytest
import torch

EPS64 = np.finfo(np.float64).eps
P = {"r_on": 0.3, "r_off": 0.5, "rw_on": 0.32, "rw_off": 0.55}
N = 14


def _cvs(pbc=True, perm=None, **over):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    k = tuple(range(3, N)) + (1,)
    k = k if perm is None else tuple(k[i] for i in perm)
    return resolve([CVSpec("b", "bridge2", ((0, 1), (2,), k), pbc, dict(P, **over))], None, N)


def _frame(rng):
    box = np.diag([1.5, 1.6, 1.7])
    return (np.array([1.45, 0.05, 0.8]) + rng.normal(0, 0.27, (N, 3))) % np.diag(box), box


@pytest.mark.cpu
def test_chain_and_empty():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(False)
    x = np.zeros((N, 3))
    x[:] = np.arange(N)[:, None] * 3.0 + 20
    x[0], x[3], x[4], x[2] = [0, 0, 0], [0.25, 0, 0], [0.5, 0, 0], [0.75, 0, 0]          # A k l B, 0.25 nm apart
    f = torch.jit.script(CVSet(cvs, [16.0] * N, False))
    v = float(f(torch.tensor(x), torch.zeros((3, 3), dtype=torch.float64))[0])
    assert v == 1.0 == evaluate(cvs, x, None, [16.0] * N, use_pbc=False)["b"]          # k = l never counted
    x[4] = [50.0, 0, 0]
    xt = torch.tensor(x, requires_grad=True)
    s = f(xt, torch.zeros((3, 3), dtype=torch.float64))[0]
    g, = torch.autograd.grad(s, xt)
    assert float(s.detach()) == 0.0 and float(g.abs().max()) == 0.0


@pytest.mark.cpu
def test_vs_numpy_forces_renumbering():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    rng = np.random.default_rng(4)
    cvs, m = _cvs(), [16.0] * N
    f, g2 = torch.jit.script(CVSet(cvs, m, True)), torch.jit.script(CVSet(_cvs(perm=rng.permutation(N - 2)), m, True))
    wv = wf = wp = 0.0
    seen = []
    for _ in range(5):
        x, box = _frame(rng)
        xt, bt = torch.tensor(x, requires_grad=True), torch.tensor(box)
        s = f(xt, bt)[0]
        ref = evaluate(cvs, x, box, m)["b"]
        seen.append(ref)
        g, = torch.autograd.grad(s, xt)
        wv = max(wv, abs(float(s.detach()) - ref) / max(1.0, abs(ref)))
        wp = max(wp, abs(float(g2(xt, bt)[0].detach()) - ref) / max(1.0, abs(ref)))
        fd = np.zeros_like(x)
        for a in range(N):
            for k in range(3):
                e = np.zeros_like(x)
                e[a, k] = 1e-6
                fd[a, k] = (evaluate(cvs, x + e, box, m)["b"] - evaluate(cvs, x - e, box, m)["b"]) / 2e-6
        wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  bridge2 values {np.round(seen, 2)}: |torch - numpy| {wv:.1e}, renumbered {wp:.1e}, |autograd - FD| {wf:.1e}")
    assert sum(v > 0 for v in seen) >= 3 and wv <= 1e4 * EPS64 and wp <= 1e4 * EPS64 and wf < 1e-6


@pytest.mark.cpu
def test_too_many_waters_is_nan():
    from om_sampling.backends.torch import CVSet
    x, box = _frame(np.random.default_rng(4))
    xt = torch.tensor(x, requires_grad=True)
    s = CVSet(_cvs(max_waters=2), [16.0] * N, True)(xt, torch.tensor(box))[0]
    g, = torch.autograd.grad(s, xt)
    assert torch.isnan(s) and torch.isnan(g[3:]).all()                      # every water: the MD cannot go on


@pytest.mark.gpu
def test_cuda_graphs_match_reference():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    if "CUDA" not in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]:
        pytest.skip("no CUDA platform")
    x, box = _frame(np.random.default_rng(4))
    res = []
    for plat, graphs in (("Reference", False), ("CUDA", True)):
        s = mm.System()
        for _ in range(N):
            s.addParticle(16.0)
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nb.setCutoffDistance(0.7)
        for _ in range(N):
            nb.addParticle(0.0, 0.1, 0.0)
        s.addForce(nb)
        PathABias(_cvs(), [BiasSpec("h", "harmonic", ("b",), {"kappa": 5.0, "at": 1.0})], s, None, cuda_graphs=graphs, readout_device="cpu")
        c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat), {"Precision": "double"} if plat == "CUDA" else {})
        for shift in (0.0, 0.03, 0.0):                    # the captured graph must follow new positions
            y = x.copy()
            y[3:] += shift
            c.setPositions(y * u.nanometer)
            st = c.getState(getEnergy=True, getForces=True)
            res.append((plat, st.getPotentialEnergy()._value, np.array(st.getForces(asNumpy=True)._value)))
    for (_, e0, f0), (_, e1, f1) in zip(res[:3], res[3:]):
        assert abs(e1 - e0) < 1e-8 * max(1.0, abs(e0)) and np.abs(f1 - f0).max() < 1e-7 * max(1.0, np.abs(f0).max())
    assert res[0][1] != res[1][1]
