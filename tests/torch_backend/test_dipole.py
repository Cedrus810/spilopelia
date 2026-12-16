"""dipole CV (2026-12-16, TODOLIST 1215 H14; PLUMED DIPOLE semantics: neutralized charges, made whole by chaining).

Torch vs numpy reference on random periodic frames whose group straddles the box edge (norm and x/y/z; double:
1e4 eps64 |value|), autograd vs central differences (h 1e-6, rel 1e-6), translation invariance of the neutralized
dipole; PathABias fills missing charges from the System's NonbondedForce (readout == reference with those charges).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps
Q = [0.4, -0.3, -0.5, 0.2, 0.1]


def _cvs(charges=Q):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    out = [CVSpec(f"m{c}", "dipole", (0, 1, 2, 3, 4), True, {"component": c, "charges": charges})
           for c in ("norm", "x", "y", "z")]
    return resolve(out, None, 6)


def test_vs_numpy_forces_and_invariance():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs()
    box = np.diag([2.0, 2.0, 2.0])
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 6, True))
    rng = np.random.default_rng(3)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = np.vstack([rng.normal(0, 0.08, (5, 3)) + np.array([1.95, 1.0, 1.0]), rng.uniform(0, 2, (1, 3))])
        x[:5] %= 2.0                                       # wrap: the group straddles the x = 0 / 2 face
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, [12.0] * 6)
        x2 = x.copy()
        x2[:5] += np.array([0.3, -0.2, 0.1])
        assert abs(evaluate(cvs, x2, box, [12.0] * 6)["mnorm"] - ref["mnorm"]) < 1e-12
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
    print(f"  dipole: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6


def test_charges_from_system():
    import openmm as mm
    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.cv import CVSpec
    system = mm.System()
    nb = mm.NonbondedForce()
    for qq in Q + [0.0]:
        system.addParticle(12.0)
        nb.addParticle(qq, 0.3, 0.0)
    system.addForce(nb)
    cv = CVSpec("mu", "dipole", (0, 1, 2, 3, 4), False, {})
    pa = PathABias([cv], [], system, None, cuda_graphs=False, readout_device="cpu")
    x = np.random.default_rng(1).uniform(0, 1, (6, 3))
    got = pa.evaluate_cvs(x, None)[0]
    ref = evaluate(_cvs(), x, None, [12.0] * 6, use_pbc=False)["mnorm"]
    assert pa.cvs[0].parameters["charges"] == tuple(Q)
    assert abs(got - ref) <= 1e4 * EPS64 * max(1.0, abs(ref))


def test_refusals():
    from om_sampling.spec.cv import CVSpec
    with pytest.raises(ValueError, match="2 single atoms"):
        CVSpec("mu", "dipole", (0,), True, {})
    with pytest.raises(ValueError, match="component"):
        CVSpec("mu", "dipole", (0, 1), True, {"component": "w"})
    with pytest.raises(ValueError, match="charges"):
        CVSpec("mu", "dipole", (0, 1), True, {"charges": [0.1]})
