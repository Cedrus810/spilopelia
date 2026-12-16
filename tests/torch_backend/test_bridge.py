"""bridge CV (2026-12-16, TODOLIST 1215 H51; PLUMED BRIDGE semantics).

Closed form on a hand frame (one bridging atom between one A and one B atom: s_A s_B); torch vs numpy reference (the
triple sum) on random periodic frames with an atom shared between A and K (its self pair counts 0) and different r0
per side (double: 1e4 eps64 |value|); autograd vs central differences (h 1e-6, rel 1e-6).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(pbc):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    return resolve([CVSpec("br", "bridge", ((0, 1), (2,), (3, 4, 5, 1)), pbc, {"r0_a": 0.3, "r0_b": 0.35}),
                    CVSpec("b2", "bridge", ((0,), (2,), (3,)), pbc, {"r0": 0.25, "nn": 8})], None, 6)


def test_closed_form():
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(False)
    x = np.zeros((6, 3))
    x[2] = [0.5, 0, 0]
    x[3] = [0.2, 0.1, 0]
    x[[1, 4, 5]] = [[5.0, 5, 5], [6.0, 6, 6], [7.0, 7, 7]]
    v = evaluate(cvs, x, None, [1.0] * 6, use_pbc=False)["b2"]
    ra, rb = np.linalg.norm(x[3]), np.linalg.norm(x[3] - x[2])
    assert abs(v - 1 / (1 + (ra / 0.25) ** 8) / (1 + (rb / 0.25) ** 8)) < 1e-15


def test_vs_numpy_and_forces_pbc():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(True)
    box = np.diag([1.5, 1.6, 1.7])
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 6, True))
    rng = np.random.default_rng(6)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = (np.array([1.45, 0.8, 0.8]) + rng.normal(0, 0.2, (6, 3))) % np.diag(box)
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
    print(f"  bridge: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6
