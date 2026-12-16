"""gyration_shape CV (2026-12-16, TODOLIST 1215 H20; PLUMED GYRATION types).

Torch (closed-form 3x3 eigenvalues) vs numpy reference (eigvalsh) for every type, unit and mass weights, a group
straddling the box edge (double: 1e-9 relative - the trigonometric eigenvalue formula loses a few digits against
eigvalsh, far below any physical scale; measured value printed); autograd vs central differences (rel 1e-5).
Closed forms: a straight rod has kappa2 = 1 and acylindricity 0; three atoms on an equilateral triangle have
kappa2 = 1/4.
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]


def _cvs(center):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import GYRATION_TYPES, CVSpec
    return resolve([CVSpec(f"g{k}", "gyration_shape", tuple(range(7)), True, {"type": t, "center": center})
                    for k, t in enumerate(GYRATION_TYPES)], None, 7)


@pytest.mark.parametrize("center", ["geometric", "mass"])
def test_vs_numpy_and_forces(center):
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(center)
    masses = [12.0, 14.0, 16.0, 1.0, 12.0, 32.0, 1.0]
    box = np.diag([2.0, 2.0, 2.0])
    cvset = torch.jit.script(CVSet(cvs, masses, True))
    rng = np.random.default_rng(5)
    wv, wf = 0.0, 0.0
    for _ in range(3):
        x = (rng.normal(0, 1, (7, 3)) * np.array([0.3, 0.15, 0.08]) + np.array([1.95, 1.0, 1.0])) % 2.0
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, masses)
        for i, c in enumerate(cvs):
            wv = max(wv, abs(float(s[i]) - ref[c.name]) / max(1e-3, abs(ref[c.name])))
            g, = torch.autograd.grad(s[i], xt, retain_graph=True)
            fd = np.zeros_like(x)
            for a in range(7):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += 1e-6
                    xm[a, k] -= 1e-6
                    fd[a, k] = (evaluate(cvs, xp, box, masses)[c.name] - evaluate(cvs, xm, box, masses)[c.name]) / 2e-6
            wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  gyration_shape ({center}): |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv < 1e-9 and wf < 1e-5


def test_closed_forms():
    from om_sampling.cv.reference import evaluate
    from om_sampling.spec.cv import CVSpec
    rod = np.array([[0.1 * i, 0.0, 0.0] for i in range(5)])
    tri = np.array([[math.cos(t), math.sin(t), 0.0] for t in (0, 2 * math.pi / 3, 4 * math.pi / 3)]) * 0.2
    k = lambda x, t: evaluate([CVSpec("g", "gyration_shape", tuple(range(len(x))), False, {"type": t})], x, None,  # noqa: E731
                              [1.0] * len(x), False)["g"]
    assert abs(k(rod, "kappa2") - 1.0) < 1e-12 and abs(k(rod, "acylindricity")) < 1e-9
    assert abs(k(tri, "kappa2") - 0.25) < 1e-12
