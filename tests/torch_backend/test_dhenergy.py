"""dhenergy CV (2026-12-16, TODOLIST 1215 H31; PLUMED DHENERGY semantics and constants).

Closed form for one pair; Debye length 1/k vs the textbook 0.304 / sqrt(I) nm (water, 25 C; 3 digits, so rel 1e-2);
torch vs numpy reference with one group (pairs i < j) and two groups sharing an atom (self pair skipped) on periodic
frames (double: 1e4 eps64 |value|); autograd vs central differences (h 1e-6, rel 1e-6); PathABias fills missing
charges from the System's NonbondedForce in A-then-B order.
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps
Q = [0.4, -0.3, -0.5, 0.2, 0.1, -0.6]


def _cvs():
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    out = [CVSpec("e1", "dhenergy", ((0, 1, 2, 3),), True, {"ionic_strength": 0.15, "charges": Q[:4]}),
           CVSpec("e2", "dhenergy", ((0, 1, 2), (2, 4, 5)), True,
                  {"ionic_strength": 0.1, "temperature": 310.0, "epsilon": 78.0,
                   "charges": [Q[0], Q[1], Q[2], Q[2], Q[4], Q[5]]})]
    return resolve(out, None, 6)


def test_closed_form_and_debye_length():
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import dh_constants
    from om_sampling.spec.cv import CVSpec
    cv = CVSpec("e", "dhenergy", ((0,), (1,)), False, {"ionic_strength": 0.1, "temperature": 298.15,
                                                      "epsilon": 78.5, "charges": [1.0, -1.0]})
    C, k = dh_constants(cv)
    assert abs(1.0 / k - 0.304 / math.sqrt(0.1)) / (1.0 / k) < 1e-2
    x = np.array([[0.0, 0, 0], [0.5, 0, 0]])
    got = evaluate([cv], x, None, [1.0, 1.0], use_pbc=False)["e"]
    assert abs(got - (-138.935458111 / 78.5 * math.exp(-0.5 * k) / 0.5)) < 1e-12


def test_vs_numpy_and_forces_pbc():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs()
    box = np.diag([2.0, 2.2, 2.5])
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 6, True))
    rng = np.random.default_rng(5)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = rng.uniform(0, 1, (6, 3)) * np.diag(box)
        x[1] = (x[0] + np.array([1.9, 0.1, -0.1])) % np.diag(box)       # a pair close only through the boundary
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
    print(f"  dhenergy: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6


def test_charges_from_system():
    import openmm as mm
    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.cv import CVSpec
    system = mm.System()
    nb = mm.NonbondedForce()
    for qq in Q:
        system.addParticle(12.0)
        nb.addParticle(qq, 0.3, 0.0)
    system.addForce(nb)
    cv = CVSpec("e2", "dhenergy", ((0, 1, 2), (2, 4, 5)), False,
                {"ionic_strength": 0.1, "temperature": 310.0, "epsilon": 78.0})
    pa = PathABias([cv], [], system, None, cuda_graphs=False, readout_device="cpu")
    assert pa.cvs[0].parameters["charges"] == (Q[0], Q[1], Q[2], Q[2], Q[4], Q[5])
    x = np.random.default_rng(1).uniform(0, 1, (6, 3))
    got = pa.evaluate_cvs(x, None)[0]
    ref = evaluate(_cvs(), x, None, [12.0] * 6, use_pbc=False)["e2"]
    assert abs(got - ref) <= 1e4 * EPS64 * max(1.0, abs(ref))


def test_refusals():
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    with pytest.raises(ValueError, match=r"\(A,\) or \(A, B\)"):
        CVSpec("e", "dhenergy", ((0,), (1,), (2,)), True, {})
    with pytest.raises(ValueError, match="epsilon"):
        CVSpec("e", "dhenergy", ((0, 1),), True, {"epsilon": 0.0})
    with pytest.raises(ValueError, match="one value per atom"):
        resolve([CVSpec("e", "dhenergy", ((0, 1),), True, {"charges": [0.1]})], None, 2)
    with pytest.raises(ValueError, match="non-self pairs"):
        resolve([CVSpec("e", "dhenergy", ((0,), (0,)), True, {"charges": [0.1, 0.1]})], None, 2)
