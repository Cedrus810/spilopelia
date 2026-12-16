"""cylinder_count CV (2026-12-16, TODOLIST 1215 H50).

Closed form: five atoms (two inside, two outside, one on the rim) give the logistic product formula exactly and
2.5 to the logistic tails (w = 0.005 nm); torch vs numpy on random periodic frames with the axis across the box edge and a group as one
axis end (double: 1e4 eps64 |value|), autograd vs central differences (h 1e-6, rel 1e-6).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(pbc, w=0.02):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    return resolve([CVSpec("n", "cylinder_count", (0, (1, 2), (3, 4, 5, 6, 7)), pbc, {"radius": 0.3, "width": w})],
                   None, 8)


def test_closed_form():
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(False, 0.005)
    x = np.zeros((8, 3))
    x[1], x[2] = [0, 0, 1.0], [0, 0, 1.0]                      # axis a = 0 -> b = (0, 0, 1)
    x[3] = [0.1, 0, 0.5]                                        # inside
    x[4] = [0.0, 0.2, 0.2]                                      # inside
    x[5] = [0.5, 0, 0.5]                                        # outside radially
    x[6] = [0.0, 0, 1.5]                                        # beyond b
    x[7] = [0.3, 0, 0.5]                                        # on the rim: 1/2
    v = evaluate(cvs, x, None, [1.0] * 8, use_pbc=False)["n"]
    sig = lambda t: 1 / (1 + np.exp(-t))                                        # noqa: E731
    exact = sum(sig((0.3 - r) / 0.005) * sig(z / 0.005) * sig((1 - z) / 0.005)
                for r, z in ((0.1, 0.5), (0.2, 0.2), (0.5, 0.5), (0.0, 1.5), (0.3, 0.5)))
    assert abs(v - exact) < 1e-12 and abs(v - 2.5) < 1e-8                      # ~1, ~1, ~0, ~0, 1/2


def test_vs_numpy_and_forces_pbc():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(True, 0.05)
    box = np.diag([2.0, 2.2, 2.4])
    masses = [12.0, 14.0, 16.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    cvset = torch.jit.script(CVSet(cvs, masses, True))
    rng = np.random.default_rng(9)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = np.zeros((8, 3))
        x[0] = [1.95, 1.0, 1.0]
        x[1] = [0.55, 1.05, 1.0]                                # b across the x face (mic)
        x[2] = x[1] + [0.02, -0.03, 0.01]
        x[3:] = x[0] + np.array([0.3, 0.0, 0.0]) + rng.normal(0, 0.2, (5, 3))
        x %= np.diag(box)
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, masses)["n"]
        wv = max(wv, abs(float(s[0]) - ref) / max(1.0, abs(ref)))
        g, = torch.autograd.grad(s[0], xt)
        fd = np.zeros_like(x)
        for a in range(8):
            for k in range(3):
                xp, xm = x.copy(), x.copy()
                xp[a, k] += 1e-6
                xm[a, k] -= 1e-6
                fd[a, k] = (evaluate(cvs, xp, box, masses)["n"] - evaluate(cvs, xm, box, masses)["n"]) / 2e-6
        wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  cylinder_count: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6
