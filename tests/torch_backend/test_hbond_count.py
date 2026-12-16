"""hbond_count CV (2026-12-16, TODOLIST 1215 H89).

Closed form: a linear D-H...A (theta = pi) at r_HA = r0 gives 0.5 * logistic((pi - theta0) / w); torch vs numpy on
random periodic frames (an acceptor equal to a donor atom is skipped; double: 1e4 eps64 |value|), autograd vs central
differences (h 1e-6, rel 1e-6).
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(pbc):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    return resolve([CVSpec("hb", "hbond_count", (((0, 1), (2, 3)), (4, 5, 0)), pbc, {"width": 0.3}),
                    CVSpec("h2", "hbond_count", (((0, 1),), (4,)), pbc, {"r0": 0.3, "nn": 8, "theta0": 2.0})], None, 6)


def test_closed_form():
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(False)
    x = np.zeros((6, 3))
    x[0] = [0.0, 0, 0]
    x[1] = [0.1, 0, 0]
    x[4] = [0.4, 0, 0]                                  # H...A = 0.3 = r0 of h2, collinear (theta = pi)
    x[[2, 3, 5]] = [[5.0, 5, 5], [5.1, 5, 5], [9.0, 9, 9]]
    v = evaluate(cvs, x, None, [1.0] * 6, use_pbc=False)["h2"]
    assert abs(v - 0.5 / (1 + math.exp(-(math.pi - 2.0) / 0.1))) < 1e-12


def test_vs_numpy_and_forces_pbc():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(True)
    box = np.diag([1.4, 1.5, 1.6])
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 6, True))
    rng = np.random.default_rng(7)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = (np.array([1.35, 0.7, 0.7]) + rng.normal(0, 0.15, (6, 3))) % np.diag(box)
        x[1] = (x[0] + np.array([0.1, 0.0, 0.0])) % np.diag(box)
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, [12.0] * 6)
        for i, c in enumerate(cvs):
            wv = max(wv, abs(float(s[i]) - ref[c.name]) / max(1.0, abs(ref[c.name])))
            g, = torch.autograd.grad(s[i], xt, retain_graph=True)
            fd = np.zeros_like(x)
            for a in range(6):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += 1e-6
                    xm[a, k] -= 1e-6
                    fd[a, k] = (evaluate(cvs, xp, box, [12.0] * 6)[c.name] - evaluate(cvs, xm, box, [12.0] * 6)[c.name]) / 2e-6
            wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  hbond_count: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6
