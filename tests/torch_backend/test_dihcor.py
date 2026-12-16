"""dihcor CV (2026-12-16, TODOLIST 1215 H14; PLUMED DIHCOR: sum 0.5 (1 + cos(phi - psi))).

Closed form: two identical torsions give 1 per term. Torch vs numpy reference on random periodic frames (two CVs,
three terms, shared atoms; double: 1e4 eps64), autograd vs central differences (h 1e-6, rel 1e-6).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(pbc=True):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    return resolve([CVSpec("c1", "dihcor", ((0, 1, 2, 3, 2, 3, 4, 5), (2, 3, 4, 5, 4, 5, 6, 7)), pbc),
                    CVSpec("d", "distance", (0, 7), pbc),
                    CVSpec("c2", "dihcor", ((0, 1, 2, 3, 0, 1, 2, 3),), pbc)], None, 8)


def test_dihcor():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs()
    box = np.diag([1.8, 1.9, 2.0])
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 8, True))
    rng = np.random.default_rng(9)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = np.cumsum(rng.normal(0, 0.12, (8, 3)), axis=0) % np.diag(box)
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, [12.0] * 8)
        assert abs(ref["c2"] - 1.0) < 1e-15
        for i, c in enumerate(cvs):
            wv = max(wv, abs(float(s[i]) - ref[c.name]) / max(1.0, abs(ref[c.name])))
            g, = torch.autograd.grad(s[i], xt, retain_graph=True)
            fd = np.zeros_like(x)
            for a in range(8):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += 1e-6
                    xm[a, k] -= 1e-6
                    fd[a, k] = (evaluate(cvs, xp, box, [12.0] * 8)[c.name] - evaluate(cvs, xm, box, [12.0] * 8)[c.name]) / 2e-6
            wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  dihcor: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6


def test_refusal():
    from om_sampling.spec.cv import CVSpec
    with pytest.raises(ValueError, match="8 single atoms"):
        CVSpec("c", "dihcor", ((0, 1, 2, 3),), True)
