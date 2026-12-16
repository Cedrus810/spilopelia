"""contactmap_dist CV (2026-12-16, TODOLIST 1215 H71; PLUMED CONTACTMAP CMDIST).

At the reference geometry (reference_distances = the frame's own distances) the value is 0; closed form for one pair;
torch vs numpy on random periodic frames (double: 1e4 eps64 |value|), autograd vs central differences.
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps
PAIRS = ((0, 1), (0, 2), (1, 3), (2, 4))


def _cvs(pbc, ref_d, box=None):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    return resolve([CVSpec("cm", "contactmap_dist", PAIRS, pbc, {"r0": 0.3, "reference_distances": ref_d,
                                                                 "weights": [1.0, 2.0, 0.5, 1.5]}),
                    CVSpec("c2", "contactmap_dist", PAIRS[:2], pbc, {"r0": 0.4, "nn": 8, "reference": [0.5, 0.2]})],
                   None, 5)


def test_zero_at_reference_and_closed_form():
    from om_sampling.cv.reference import evaluate
    x = np.random.default_rng(1).uniform(0, 1, (5, 3))
    d = [float(np.linalg.norm(x[b] - x[a])) for a, b in PAIRS]
    cvs = _cvs(False, d)
    v = evaluate(cvs, x, None, [1.0] * 5, use_pbc=False)
    assert abs(v["cm"]) < 1e-28
    s = [1 / (1 + (r / 0.4) ** 8) for r in d[:2]]
    assert abs(v["c2"] - ((s[0] - 0.5) ** 2 + (s[1] - 0.2) ** 2)) < 1e-15


def test_vs_numpy_and_forces_pbc():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    box = np.diag([1.5, 1.6, 1.7])
    cvs = _cvs(True, [0.25, 0.3, 0.35, 0.4])
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 5, True))
    rng = np.random.default_rng(4)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = (np.array([1.45, 0.8, 0.8]) + rng.normal(0, 0.2, (5, 3))) % np.diag(box)
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, [12.0] * 5)
        for i, c in enumerate(cvs):
            wv = max(wv, abs(float(s[i]) - ref[c.name]) / max(1.0, abs(ref[c.name])))
            g, = torch.autograd.grad(s[i], xt, retain_graph=True)
            fd = np.zeros_like(x)
            for a in range(5):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += 1e-6
                    xm[a, k] -= 1e-6
                    fd[a, k] = (evaluate(cvs, xp, box, [12.0] * 5)[c.name] - evaluate(cvs, xm, box, [12.0] * 5)[c.name]) / 2e-6
            wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  contactmap_dist: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6
