"""native_q CV and cv.native.native_pairs (2026-12-16, TODOLIST 1215 H43).

Closed form at the native positions (r = r0: every term 1 / (1 + exp(beta r0 (1 - lambda)))); torch vs numpy on
random periodic frames (double: 1e4 eps64 |value|) and autograd vs central differences (h 1e-6, rel 1e-6);
native_pairs on a hand-made 6-residue chain: the pairs are exactly the heavy-atom pairs >= 4 residues apart within
0.45 nm (hydrogens and near neighbours excluded); refusals.
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(x, pbc, box=None):
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import mic
    from om_sampling.spec.cv import CVSpec
    pairs = ((0, 3), (1, 4), (0, 5), (2, 5))
    r0 = [float(np.linalg.norm(mic(x[b] - x[a], box) if box is not None else x[b] - x[a])) for a, b in pairs]
    return resolve([CVSpec("q", "native_q", pairs, pbc, {"reference": r0}),
                    CVSpec("q2", "native_q", pairs[:2], pbc, {"reference": [0.5, 0.6], "beta": 20.0, "lambda": 1.2})],
                   None, 6), r0


def test_closed_form_vs_numpy_and_forces():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    rng = np.random.default_rng(3)
    box = np.diag([2.0, 2.2, 2.4])
    x0 = rng.uniform(0, 1, (6, 3)) * np.diag(box)
    cvs, r0 = _cvs(x0, True, box)
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 6, True))
    s = cvset(torch.tensor(x0), torch.tensor(box))
    exact = np.mean([1 / (1 + math.exp(50.0 * r * (1 - 1.8))) for r in r0])
    assert abs(float(s[0]) - exact) < 1e-14
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = (x0 + rng.normal(0, 0.15, x0.shape)) % np.diag(box)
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
    print(f"  native_q: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6


def test_native_pairs():
    import openmm.app as app
    from om_sampling.cv.native import native_pairs
    top = app.Topology()
    ch = top.addChain()
    x = []
    for r in range(6):
        res = top.addResidue("GLY", ch)
        top.addAtom("CA", app.element.carbon, res)
        top.addAtom("H", app.element.hydrogen, res)
        x += [[0.1 * r, 0.0, 0.0], [0.1 * r, 0.05, 0.0]]
    pairs, r0 = native_pairs(top, np.array(x))
    # CA atoms are 0, 2, 4, 6, 8, 10 at 0.1 nm spacing; residue separation >= 4 -> (0,8) 0.4, (0,10) 0.5, (2,10) 0.4
    assert pairs == ((0, 8), (2, 10)) and np.allclose(r0, [0.4, 0.4])


def test_refusals():
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    with pytest.raises(ValueError, match="reference distance"):
        CVSpec("q", "native_q", ((0, 1),), True, {})
    with pytest.raises(ValueError, match="distinct"):
        resolve([CVSpec("q", "native_q", ((1, 1),), True, {"reference": [0.4]})], None, 3)
