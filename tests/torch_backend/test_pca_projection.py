"""pca_projection CV (2026-12-16, TODOLIST 1215 H101).

torch (quaternion + Jacobi + first-order perturbation) vs the numpy Kabsch-by-SVD reference on random periodic
frames near the reference (double: 1e4 eps64 max(1, |value|), the bound of the other new kinds); invariance under a
rigid rotation + translation of the frame (same bound); TorchScript; autograd vs central differences (h 1e-6, rel
1e-6 of the largest gradient component); the projection of the reference itself is 0; refusals.
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def _setup(rng, n=10):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    ref = rng.normal(0, 0.3, (n, 3))
    vec = rng.normal(size=(n, 3))
    vec /= np.linalg.norm(vec)
    cvs = resolve([CVSpec("p", "pca_projection", tuple(range(n)), True, {"reference": ref, "vector": vec}),
                   CVSpec("pn", "pca_projection", tuple(range(n)), False, {"reference": ref, "vector": vec})],
                  None, n)
    return cvs, ref, vec


def test_values_invariance_forces():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    rng = np.random.default_rng(11)
    cvs, ref, vec = _setup(rng)
    box = np.diag([3.0, 3.2, 3.4])
    mod = CVSet(cvs, [12.0] * 10, True)
    sc = torch.jit.script(mod)
    tb = torch.tensor(box)
    assert np.allclose(sc(torch.tensor(ref + 1.0), tb).numpy(), 0.0, atol=1e-12)
    worst_np, worst_inv, worst_fd = 0.0, 0.0, 0.0
    for _ in range(4):
        x = (ref + rng.normal(0, 0.05, ref.shape)) @ _rot(rng).T + rng.uniform(1, 2, 3)
        got = sc(torch.tensor(x), tb).numpy()
        npv = np.array(list(evaluate(cvs, x, box, np.full(10, 12.0)).values()))
        worst_np = max(worst_np, np.abs(got - npv).max() / max(1.0, np.abs(npv).max()))
        x2 = x @ _rot(rng).T + rng.uniform(0, 0.3, 3)
        worst_inv = max(worst_inv, np.abs(sc(torch.tensor(x2), tb).numpy()[1] - got[1]))
        xt = torch.tensor(x, requires_grad=True)
        mod(xt, tb)[0].backward()
        g = xt.grad.numpy()
        fd = np.zeros_like(x)
        h = 1e-6
        for a in range(10):
            for k in range(3):
                xp, xm = x.copy(), x.copy()
                xp[a, k] += h
                xm[a, k] -= h
                with torch.no_grad():
                    fd[a, k] = (float(mod(torch.tensor(xp), tb)[0]) - float(mod(torch.tensor(xm), tb)[0])) / (2 * h)
        worst_fd = max(worst_fd, np.abs(g - fd).max() / np.abs(fd).max())
    print(f"  torch-numpy {worst_np:.1e}  rigid invariance {worst_inv:.1e}  autograd-FD rel {worst_fd:.1e}")
    assert worst_np <= 1e4 * EPS64
    assert worst_inv <= 1e4 * EPS64
    assert worst_fd <= 1e-6


def test_refusals():
    from om_sampling.spec.cv import CVSpec
    with pytest.raises(ValueError, match="reference \\+ vector, or file"):
        CVSpec("p", "pca_projection", (0, 1, 2), True, {})
    with pytest.raises(ValueError, match="finite"):
        CVSpec("p", "pca_projection", (0, 1, 2), True, {"reference": np.zeros((3, 3)), "vector": np.zeros((4, 3))})
    with pytest.raises(ValueError, match="flat list"):
        CVSpec("p", "pca_projection", ((0, 1), 2, 3), True, {"reference": np.zeros((3, 3)), "vector": np.zeros((3, 3))})
