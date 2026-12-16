"""alphabeta CV (2026-12-16, TODOLIST 1215 H112): PLUMED ALPHABETA. torch vs numpy on random periodic frames (double:
1e4 eps64 max(1, |value|)); TorchScript; autograd vs central differences (h 1e-6, rel 1e-6); at the reference angles
each term is its coefficient; refusals."""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(ref_scalar=0.7):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    return resolve([CVSpec("ab", "alphabeta", ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)), True,
                           {"reference": [-1.0, 2.5, 0.3], "coefficient": [1.0, 0.5, 2.0]}),
                    CVSpec("ab1", "alphabeta", ((0, 1, 2, 3),), False, {"reference": ref_scalar})], None, 6)


def test_values_and_forces():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    rng = np.random.default_rng(12)
    box = np.diag([2.0, 2.2, 2.4])
    cvs = _cvs()
    mod = CVSet(cvs, [12.0] * 6, True)
    sc = torch.jit.script(mod)
    tb = torch.tensor(box)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = rng.uniform(0, 1, (6, 3)) * np.diag(box)
        got = sc(torch.tensor(x), tb).numpy()
        ref = np.array(list(evaluate(cvs, x, box, np.full(6, 12.0)).values()))
        wv = max(wv, np.abs(got - ref).max() / max(1.0, np.abs(ref).max()))
        for k in range(2):
            xt = torch.tensor(x, requires_grad=True)
            mod(xt, tb)[k].backward()
            fd = np.zeros_like(x)
            for a in range(6):
                for d in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, d] += 1e-6
                    xm[a, d] -= 1e-6
                    with torch.no_grad():
                        fd[a, d] = (float(mod(torch.tensor(xp), tb)[k]) - float(mod(torch.tensor(xm), tb)[k])) / 2e-6
            wf = max(wf, np.abs(xt.grad.numpy() - fd).max() / np.abs(fd).max())
    print(f"  torch-numpy {wv:.1e}  autograd-FD {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf <= 1e-6


def test_at_reference_and_refusals():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    from om_sampling.spec.cv import CVSpec
    x = np.array([[0, 0, 0], [0.15, 0, 0], [0.2, 0.14, 0], [0.1, 0.25, 0.05], [0, 0, 0], [0, 0, 0]], dtype=float) + 1
    phi = evaluate(_cvs(0.0)[1:], x, None, np.full(6, 12.0))["ab1"]          # = 0.5 + 0.5 cos(phi)
    ang = math.acos(2 * phi - 1)
    for a in (ang, -ang):
        v = float(CVSet(_cvs(a)[1:], [12.0] * 6, False)(torch.tensor(x), torch.zeros(3, 3, dtype=torch.float64))[0])
        if abs(v - 1.0) < 1e-12:
            break
    assert abs(v - 1.0) < 1e-12
    with pytest.raises(ValueError, match="reference"):
        CVSpec("a", "alphabeta", ((0, 1, 2, 3),), True, {})
    with pytest.raises(ValueError, match="one per torsion"):
        CVSpec("a", "alphabeta", ((0, 1, 2, 3),), True, {"reference": [0.1, 0.2]})
    with pytest.raises(ValueError, match="4 single atoms"):
        CVSpec("a", "alphabeta", ((0, 1, 2),), True, {"reference": 0.1})
