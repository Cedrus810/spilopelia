"""Pocket hydration number (docs/cv_hydration.md, contract §1.4) vs the independent numpy reference.

Value floor: 1e4 eps64 * max(1, |s|), as in the other backend tests.
Gradient criterion: 10 * Richardson difference + 1e3 eps64 * max(1, |s|)/(h/2), h = 1e-4 nm (test_pairs.py).
"""
import numpy as np
import pytest
import torch

from conftest import EPS64
from om_sampling.backends.torch import CVSet
from om_sampling.cv import resolve
from om_sampling.cv.reference import evaluate, mic
from om_sampling.spec import CVSpec

pytestmark = [pytest.mark.cpu]
BOX = np.array([[2.4, 0., 0.], [.2, 2.5, 0.], [-.1, .3, 2.6]])
SOLUTE = [0, 1, 2, 3]
SOLVENT = list(range(4, 34))
N = 34


def frame(seed):
    """Solute cluster near the box centre; solvent atoms inside, across and beyond the switching window, plus random
    ones; every atom then shifted by random lattice vectors (CUDA wraps per molecule)."""
    rng = np.random.default_rng(seed)
    x = np.empty((N, 3))
    x[:4] = np.array([1.2, 1.25, 1.3]) + rng.normal(0, .08, (4, 3))
    for k, r in enumerate([.2, .26, .31, .33, .345, .35, .355, .37, .39, .45, .6, .8]):
        u = rng.normal(size=3)
        x[4 + k] = x[k % 4] + r * u / np.linalg.norm(u)
    x[16:] = rng.uniform(0, 2.4, (N - 16, 3))
    return x, x + rng.integers(-1, 2, (N, 3)) @ BOX


def specs(r_on=.325, r_off=.375, pbc=True):
    return resolve([CVSpec("h", "hydration", (tuple(SOLVENT), tuple(SOLUTE)), pbc,
                           {"r_on": r_on, "r_off": r_off})], n_atoms=N)


def test_values_images_and_gradients():
    cvs = specs()
    box = torch.tensor(BOX)
    models = [CVSet(cvs, np.ones(N), True), torch.jit.script(CVSet(cvs, np.ones(N), True)),
              torch.jit.freeze(torch.jit.script(CVSet(cvs, np.ones(N), True)).eval())]
    for seed in range(3):
        x, wrapped = frame(seed)
        ref = evaluate(cvs, x, BOX, np.ones(N))["h"]
        assert ref == pytest.approx(evaluate(cvs, wrapped, BOX, np.ones(N))["h"], abs=1e4 * EPS64 * max(1, ref))
        fd = {}
        for h in (1e-4, 5e-5):
            out = np.empty_like(x)
            for a in range(N):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += h
                    xm[a, k] -= h
                    out[a, k] = (evaluate(cvs, xp, BOX, np.ones(N))["h"] - evaluate(cvs, xm, BOX, np.ones(N))["h"]) / (2 * h)
            fd[h] = out
        bound = 10 * abs(fd[1e-4] - fd[5e-5]) + 1e3 * EPS64 * max(1, abs(ref)) / 5e-5
        for m in models:
            t = torch.tensor(wrapped, requires_grad=True)
            s = m(t, box)
            assert abs(s.item() - ref) <= 1e4 * EPS64 * max(1, abs(ref))
            grad = torch.autograd.grad(s[0], t)[0].numpy()
            assert np.all(np.isfinite(grad)) and np.all(abs(grad - fd[5e-5]) <= bound)


def test_counts_each_solvent_atom_once_and_hard_limit():
    """A solvent atom inside the window of three solute atoms counts once (not three times); with a vanishing window
    N equals the hard count of solvent atoms within 0.35 nm of any solute atom (no distance near 0.35 here)."""
    x = np.zeros((N, 3)) + 5.0
    x[:4] = [[1.0, 1.0, 1.0], [1.1, 1.0, 1.0], [1.0, 1.1, 1.0], [1.5, 1.5, 1.5]]
    x[4] = [1.05, 1.05, 1.05]                                   # within 0.1 nm of three solute atoms
    x[5] = [1.0, 1.0, 1.3]                                      # 0.30 nm from atom 0 only
    x[6:] = np.array([3.0, 3.0, 3.0]) + np.arange(N - 6)[:, None] * np.array([.5, 0, 0])
    big = np.diag([20.0, 20.0, 20.0])
    for r_on, r_off in ((.325, .375), (.3499, .3501)):
        cvs = specs(r_on, r_off)
        s = CVSet(cvs, np.ones(N), True)(torch.tensor(x), torch.tensor(big))
        assert s.item() == pytest.approx(2.0, abs=1e-12)
        assert evaluate(cvs, x, big, np.ones(N))["h"] == pytest.approx(2.0, abs=1e-12)
    rng = np.random.default_rng(5)
    for seed in range(3):
        y, _ = frame(10 + seed)
        y[4:] += rng.normal(0, .02, (N - 4, 3))
        d = np.linalg.norm(mic(y[SOLVENT][:, None, :] - y[SOLUTE][None, :, :], BOX), axis=-1).min(1)
        if np.any(abs(d - .35) < 1e-3):
            continue
        cvs = specs(.3499, .3501)
        s = CVSet(cvs, np.ones(N), True)(torch.tensor(y), torch.tensor(BOX)).item()
        assert s == pytest.approx(float((d < .35).sum()), abs=1e-9)


def test_spec_errors():
    with pytest.raises(ValueError, match="both solvent and solute"):
        resolve([CVSpec("h", "hydration", ((4, 5, 1), (0, 1)), True, {"r_on": .3, "r_off": .4})], n_atoms=N)
    with pytest.raises(ValueError, match="r_on < r_off"):
        CVSpec("h", "hydration", ((4, 5), (0, 1)), True, {"r_on": .4, "r_off": .3})
    with pytest.raises(ValueError, match="needs r_on and r_off"):
        CVSpec("h", "hydration", ((4, 5), (0, 1)), True, {"r_on": .3})
    with pytest.raises(ValueError, match="solvent atoms, solute atoms"):
        CVSpec("h", "hydration", ((4, 5),), True, {"r_on": .3, "r_off": .4})


@pytest.mark.gpu
def test_cuda_graph_replay_and_no_scalar_readback():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cvs = specs()
    model = torch.jit.freeze(torch.jit.script(CVSet(cvs, np.ones(N), True).cuda()).eval())
    x0, wrapped = frame(1)
    x = torch.tensor(wrapped, dtype=torch.float32, device="cuda", requires_grad=True)
    box = torch.tensor(BOX, dtype=torch.float32, device="cuda")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        torch.autograd.grad(model(x, box).sum(), x)
    assert not [e.name for e in prof.events() if e.name in ("aten::item", "aten::_local_scalar_dense")]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            expected = model(x, box)
            expected_grad, = torch.autograd.grad(expected.sum(), x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = model(x, box)
        actual_grad, = torch.autograd.grad(actual.sum(), x)
    graph.replay()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)
    # float32 vs the float64 reference: coordinates <= 5 nm round to ~6e-7 nm, |dS/dr| <= 1.875 * 2 r / (r_off^2 - r_on^2)
    # ~ 38 / nm per pair, ~8 solvent atoms in the window -> <= ~4e-4
    tol = 1e-3
    ref = evaluate(cvs, x0, BOX, np.ones(N))["h"]
    assert abs(actual.item() - ref) < tol
    _, moved = frame(2)                                              # replay must consume new positions
    with torch.no_grad():
        x.copy_(torch.tensor(moved, dtype=torch.float32))
    graph.replay()
    updated = model(x, box)
    updated_grad, = torch.autograd.grad(updated.sum(), x)
    torch.testing.assert_close(actual, updated)
    torch.testing.assert_close(actual_grad, updated_grad)
    assert abs(actual.item() - evaluate(cvs, frame(2)[0], BOX, np.ones(N))["h"]) < tol
