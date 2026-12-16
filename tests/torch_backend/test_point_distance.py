"""point_distance CV (2026-12-16, TODOLIST 1215 H56; PLUMED FIXEDATOM + DISTANCE).

Closed form without PBC; torch vs numpy on random periodic frames (a group across the box edge, the fixed point near
the opposite face so the minimum image matters; double: 1e4 eps64 |value|); autograd vs central differences.
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(pbc):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    out = [CVSpec(f"p{c}", "point_distance", ((0, 1, 2),), pbc, {"point": [0.1, 1.0, 1.1], "component": c})
           for c in ("norm", "x", "y", "z")]
    out.append(CVSpec("a", "point_distance", (3,), pbc, {"point": [1.9, 0.2, 0.3], "center": "geometric"}))
    return resolve(out, None, 4)


def test_closed_form():
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(False)
    x = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [1.0, 1.0, 1.0]])
    v = evaluate(cvs, x, None, [1.0] * 4, use_pbc=False)
    assert abs(v["a"] - np.linalg.norm([1.0 - 1.9, 0.8, 0.7])) < 1e-15
    assert abs(v["px"] - 0.0) < 1e-15 and abs(v["py"] + 1.0) < 1e-15


def test_vs_numpy_and_forces_pbc():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(True)
    box = np.diag([2.0, 2.2, 2.4])
    masses = [12.0, 16.0, 1.0, 14.0]
    cvset = torch.jit.script(CVSet(cvs, masses, True))
    rng = np.random.default_rng(2)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = (np.array([1.95, 1.0, 1.0]) + rng.normal(0, 0.1, (4, 3))) % np.diag(box)
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, masses)
        for i, c in enumerate(cvs):
            wv = max(wv, abs(float(s[i]) - ref[c.name]) / max(1.0, abs(ref[c.name])))
            g, = torch.autograd.grad(s[i], xt, retain_graph=True)
            fd = np.zeros_like(x)
            for a in range(4):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += 1e-6
                    xm[a, k] -= 1e-6
                    fd[a, k] = (evaluate(cvs, xp, box, masses)[c.name] - evaluate(cvs, xm, box, masses)[c.name]) / 2e-6
            wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  point_distance: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6
