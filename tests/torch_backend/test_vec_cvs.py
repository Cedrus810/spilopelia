"""displacement / axis_projection CVs (2026-12-15, TODOLIST 1215 H3).

Closed form: on a hand-made frame (no PBC) displacement = p1 - p0 componentwise and axis_projection proj / ext are
the textbook values. Torch vs numpy reference on random periodic frames with single atoms and mass-weighted groups
spanning the box edge: double chain, tolerance 1e4 * eps64 * max|value| (the G0 rule of test_cvset.py). Forces:
autograd vs central finite differences of the reference (h 1e-6 nm; truncation << 1e-6 relative).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs(pbc):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    cvs = [CVSpec(f"d{c}", "displacement", (0, 1), pbc, {"component": c}) for c in "xyz"]
    cvs += [CVSpec("gx", "displacement", ((2, 3), 4), pbc, {"component": "x"}),
            CVSpec("pj", "axis_projection", (0, 1, 2), pbc, {"component": "proj"}),
            CVSpec("ex", "axis_projection", (0, 1, 2), pbc, {"component": "ext"}),
            CVSpec("gp", "axis_projection", ((2, 3), 1, 4), pbc, {"component": "proj", "center": "geometric"}),
            CVSpec("va", "vector_angle", (0, 1, 4, (2, 3)), pbc, {}),                  # H25 (2026-12-16)
            CVSpec("pl", "plane_distance", (0, 1, 4, (2, 3)), pbc, {}),                # H40 (2026-12-16)
            CVSpec("pa", "plane_distance", (0, 1, 4, 2), pbc, {"component": "abs"}),
            CVSpec("pn", "plane_angle", (0, 1, 4, 2, 3, (0, 1)), pbc, {}),                # H68 (2026-12-16)
            CVSpec("pc", "plane_angle", (0, 1, 4, 2, 3, 1), pbc, {"component": "acute"})]
    return resolve(cvs, None, 5)


def test_closed_form():
    from om_sampling.backends.torch import CVSet
    cvs = _cvs(False)
    x = np.array([[0.0, 0, 0], [2.0, 0, 0], [0.5, 0.3, -0.4], [1, 1, 1], [0.2, -0.7, 0.1]])
    s = torch.jit.script(CVSet(cvs, [1.0] * 5, False))(torch.tensor(x), torch.zeros(3, 3, dtype=torch.float64))
    v = dict(zip([c.name for c in cvs], s.tolist()))
    assert (v["dx"], v["dy"], v["dz"]) == (2.0, 0.0, 0.0)
    assert abs(v["pj"] - 0.5) < 1e-15 and abs(v["ex"] - 0.5) < 1e-15
    r1, r2 = x[1] - x[0], (x[2] + x[3]) / 2 - x[4]
    assert abs(v["va"] - np.arccos(r1 @ r2 / np.linalg.norm(r1) / np.linalg.norm(r2))) < 1e-12
    n = np.cross(x[1] - x[0], x[4] - x[0])                                       # plane through points 0, 1, 4
    assert abs(v["pl"] - ((x[2] + x[3]) / 2 - x[0]) @ n / np.linalg.norm(n)) < 1e-12
    assert abs(v["pa"] - abs((x[2] - x[0]) @ n / np.linalg.norm(n))) < 1e-12
    m = np.cross(x[3] - x[2], (x[0] + x[1]) / 2 - x[2])                         # H68: plane through 2, 3, mid(0, 1)
    assert abs(v["pn"] - np.arccos(n @ m / np.linalg.norm(n) / np.linalg.norm(m))) < 1e-12
    m2 = np.cross(x[3] - x[2], x[1] - x[2])
    c2 = abs(n @ m2) / np.linalg.norm(n) / np.linalg.norm(m2)
    assert abs(v["pc"] - np.arccos(c2)) < 1e-12


def test_vs_numpy_and_forces_pbc():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(True)
    masses = [12.0, 14.0, 16.0, 1.0, 12.0]
    box = np.diag([2.0, 2.2, 2.5])
    cvset = torch.jit.script(CVSet(cvs, masses, True))
    rng = np.random.default_rng(11)
    worst_v, worst_f = 0.0, 0.0
    for _ in range(4):
        x = rng.uniform(0, 1, (5, 3)) * np.diag(box)
        x[3] = x[2] + np.array([0.15, -0.1, 0.05]) + np.array([2.0, 0.0, 0.0])   # group (2, 3) split by the box edge
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, masses)
        for i, c in enumerate(cvs):
            worst_v = max(worst_v, abs(float(s[i]) - ref[c.name]) / max(1.0, abs(ref[c.name])))
            g, = torch.autograd.grad(s[i], xt, retain_graph=True)
            fd = np.zeros_like(x)
            h = 1e-6
            for a in range(5):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += h
                    xm[a, k] -= h
                    fd[a, k] = (evaluate(cvs, xp, box, masses)[c.name] - evaluate(cvs, xm, box, masses)[c.name]) / (2 * h)
            worst_f = max(worst_f, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  displacement / axis_projection: |torch - numpy| rel {worst_v:.1e}; |autograd - FD| rel {worst_f:.1e}")
    assert worst_v <= 1e4 * EPS64
    assert worst_f <= 1e-6


def test_spec_refusals():
    from om_sampling.spec.cv import CVSpec
    with pytest.raises(ValueError, match="component"):
        CVSpec("a", "displacement", (0, 1), True, {"component": "w"})
    with pytest.raises(ValueError, match="3 points"):
        CVSpec("a", "axis_projection", (0, 1), True, {"component": "proj"})
