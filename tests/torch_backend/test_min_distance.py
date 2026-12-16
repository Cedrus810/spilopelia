"""min_distance CV (2026-12-16, TODOLIST 1215 H102): PLUMED DISTANCES GROUPA / GROUPB MIN / ALT_MIN / MAX.

torch (shifted log-sum-exp) vs the numpy reference on random periodic frames (double: 1e4 eps64 max(1, |value|));
TorchScript; autograd vs central differences (h 1e-6, rel 1e-6); large beta -> the true minimum distance within
log(n_pairs) / beta (min: b / (b / r_min + log n) and alt_min bounds); no overflow at beta 1e3 (direct sums would hit
exp(1e4)); refusals.
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(beta=50.0):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    return resolve([CVSpec("mn", "min_distance", ((0, 1, 2), (3, 4, 5, 6)), True, {"beta": beta}),
                    CVSpec("am", "min_distance", ((0, 1), (5, 6)), True, {"beta": beta, "type": "alt_min"}),
                    CVSpec("mx", "min_distance", ((0, 1, 2), (3, 4)), False, {"beta": 0.05, "type": "max"})],
                   None, 7)


def test_values_and_forces():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    rng = np.random.default_rng(4)
    box = np.diag([2.0, 2.2, 2.4])
    cvs = _cvs()
    mod = CVSet(cvs, [12.0] * 7, True)
    sc = torch.jit.script(mod)
    tb = torch.tensor(box)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = rng.uniform(0, 1, (7, 3)) * np.diag(box)
        got = sc(torch.tensor(x), tb).numpy()
        ref = np.array(list(evaluate(cvs, x, box, np.full(7, 12.0)).values()))
        wv = max(wv, np.abs(got - ref).max() / max(1.0, np.abs(ref).max()))
        for k in range(3):
            xt = torch.tensor(x, requires_grad=True)
            mod(xt, tb)[k].backward()
            fd = np.zeros_like(x)
            for a in range(7):
                for d in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, d] += 1e-6
                    xm[a, d] -= 1e-6
                    with torch.no_grad():
                        fd[a, d] = (float(mod(torch.tensor(xp), tb)[k]) - float(mod(torch.tensor(xm), tb)[k])) / 2e-6
            wf = max(wf, np.abs(xt.grad.numpy() - fd).max() / np.abs(fd).max())
    print(f"  torch-numpy {wv:.1e}  autograd-FD {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf <= 1e-6


def test_large_beta_limit_no_overflow():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import mic
    rng = np.random.default_rng(6)
    box = np.diag([2.0, 2.2, 2.4])
    x = rng.uniform(0, 1, (7, 3)) * np.diag(box)
    rmin = min(np.linalg.norm(mic(x[j] - x[i], box)) for i in (0, 1, 2) for j in (3, 4, 5, 6))
    b = 1e3
    v = CVSet(_cvs(b), [12.0] * 7, True)(torch.tensor(x), torch.tensor(box)).numpy()
    assert np.isfinite(v).all()
    assert b / (b / rmin + math.log(12)) - 1e-12 <= v[0] <= rmin + 1e-12


def test_refusals():
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    with pytest.raises(ValueError, match="beta"):
        CVSpec("m", "min_distance", ((0,), (1,)), True, {})
    with pytest.raises(ValueError, match="type"):
        CVSpec("m", "min_distance", ((0,), (1,)), True, {"beta": 1.0, "type": "mean"})
    with pytest.raises(ValueError, match="disjoint"):
        resolve([CVSpec("m", "min_distance", ((0, 1), (1, 2)), True, {"beta": 1.0})], None, 3)
