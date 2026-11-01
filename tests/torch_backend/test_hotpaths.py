"""Numerical and capture regressions for batched POSITION and uncut pair CVs."""
import numpy as np
import pytest
import torch

from om_sampling.backends.torch import CVSet
from om_sampling.cv import resolve
from om_sampling.cv.reference import evaluate
from om_sampling.spec import CVSpec

pytestmark = pytest.mark.cpu

BOX = np.array([[2., 0., 0.], [.2, 2.2, 0.], [-.1, .3, 2.4]])
X = np.array([[2.21, .18, .33], [2.35, .27, .41], [.67, -.44, .53], [.86, .82, .64]])
MASS = np.array([12., 16., 14., 1.])


def positions(flags):
    return resolve([CVSpec(f"p{i}", "position", ((0, 1) if i % 2 else 2,), flags[i % 3],
                           {"component": "xyz"[i % 3]}) for i in range(6)], n_atoms=4)


@pytest.mark.parametrize("flags", [(True,) * 3, (False,) * 3, (True, False, True)])
@pytest.mark.parametrize("use_pbc", [True, False])
def test_position_batch_values_and_forces(flags, use_pbc):
    cvs = positions(flags)
    box = BOX if use_pbc else np.zeros((3, 3))
    ref_box = box if use_pbc else None
    module = CVSet(cvs, MASS, use_pbc)
    scripted = torch.jit.script(module)
    frozen = torch.jit.freeze(scripted.eval())
    weights = np.arange(1., len(cvs) + 1.)

    def energy(x):
        return np.dot(weights, list(evaluate(cvs, x, ref_box, MASS, use_pbc).values()))

    rng = np.random.default_rng(66)
    direction = rng.normal(size=X.shape)
    h = 1e-5
    fd = (energy(X + h * direction) - energy(X - h * direction)) / (2 * h)
    ref = list(evaluate(cvs, X, ref_box, MASS, use_pbc).values())
    for model in (module, scripted, frozen):
        x = torch.tensor(X, requires_grad=True)
        value = model(x, torch.tensor(box))
        np.testing.assert_allclose(value.detach(), ref, rtol=0, atol=1e-13)
        grad, = torch.autograd.grad((value * torch.tensor(weights)).sum(), x)
        assert abs((grad.numpy() * direction).sum() - fd) < 1e-8


def test_position_has_no_scalar_readback():
    model = torch.jit.freeze(torch.jit.script(CVSet(positions((True, False, True)), MASS, True)).eval())
    x = torch.tensor(X, requires_grad=True)
    box = torch.tensor(BOX)
    for _ in range(3):
        torch.autograd.grad(model(x, box).sum(), x)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        torch.autograd.grad(model(x, box).sum(), x)
    scalar_ops = [ev.name for ev in prof.events() if ev.name in ("aten::item", "aten::_local_scalar_dense")]
    assert not scalar_ops, scalar_ops


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_uncut_pairs_values_and_forces(shared, dtype):
    specs = [CVSpec("a", "coordination", ((0, 1), (2, 3)), parameters={"r0": .4})]
    if shared:
        specs.append(CVSpec("b", "contacts", ((0, 2), (1, 3)), parameters={"r0": .6, "weights": [-1., 2.]}))
    cvs = resolve(specs, n_atoms=4)
    model = torch.jit.freeze(torch.jit.script(CVSet(cvs, MASS, True)).eval())
    x = torch.tensor(X, dtype=dtype, requires_grad=True)
    value = model(x, torch.tensor(BOX, dtype=dtype))
    grad, = torch.autograd.grad(value.sum(), x)
    assert torch.isfinite(grad).all()
    ref = list(evaluate(cvs, x.detach().double().numpy(), BOX, MASS).values())
    np.testing.assert_allclose(value.detach(), ref, rtol=1e-6 if dtype == torch.float32 else 1e-13, atol=1e-12)
    if dtype == torch.float64:
        # 5-point stencil: the central difference at h=1e-5 has a 3.9e-8 truncation error here (392 h^2,
        # experiments/2026-11-01_perf_S0/diag_failures.log); this one leaves ~1e-11 (h^4) + ~5e-13 roundoff
        h = 1e-4
        direction = np.random.default_rng(8).normal(size=X.shape)
        e = lambda k: sum(evaluate(cvs, X + k * h * direction, BOX, MASS).values())
        fd = (-e(2) + 8 * e(1) - 8 * e(-1) + e(-2)) / (12 * h)
        assert abs((grad.numpy() * direction).sum() - fd) < 1e-8


@pytest.mark.gpu
def test_position_cuda_graph_forward_backward():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = torch.jit.freeze(torch.jit.script(CVSet(positions((True, False, True)), MASS, True).cuda()).eval())
    x = torch.tensor(X, dtype=torch.float32, device="cuda", requires_grad=True)
    box = torch.tensor(BOX, dtype=torch.float32, device="cuda")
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
    # Replay must consume new positions, rather than returning a captured constant.
    with torch.no_grad():
        x.add_(.01)
    graph.replay()
    updated = model(x, box)
    updated_grad, = torch.autograd.grad(updated.sum(), x)
    torch.testing.assert_close(actual, updated)
    torch.testing.assert_close(actual_grad, updated_grad)
