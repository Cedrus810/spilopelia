"""puckering CV (2026-12-16, TODOLIST 1215 H14; PLUMED PUCKERING semantics, spec/cv.py).

Torch vs numpy reference for every 5-ring and 6-ring component on random periodic puckered rings that straddle the
box edge (double, 1e4 eps64; periodic components compared modulo 2pi), autograd vs central differences (h 1e-6,
rel 1e-6). Closed forms: a planar 6-ring has amplitude 0 (|value| < 1e-12); a chair (alternating z = +-h on a regular
hexagon) has theta 0 or pi, qz = amplitude = sqrt(6) h = Cremer-Pople Q = sqrt(sum z_j^2) (C = 6h, A = B = 0).
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _ring(n, rng, box):
    t = 2 * np.pi * np.arange(n) / n
    x = np.column_stack([0.14 * np.cos(t), 0.14 * np.sin(t), rng.normal(0, 0.03, n)])
    x = x @ np.linalg.qr(rng.standard_normal((3, 3)))[0].T + np.array([0.02, 1.0, 1.0])
    return x % np.diag(box)


def _cvs(n):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import PUCKER_COMPONENTS, CVSpec
    return resolve([CVSpec(f"p{c}", "puckering", tuple(range(n)), True, {"component": c}) for c in PUCKER_COMPONENTS[n]],
                   None, n)


@pytest.mark.parametrize("n", [5, 6])
def test_vs_numpy_and_forces(n):
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs(n)
    box = np.diag([2.0, 2.0, 2.0])
    cvset = torch.jit.script(CVSet(cvs, [12.0] * n, True))
    rng = np.random.default_rng(n)
    wv, wf = 0.0, 0.0
    for _ in range(4):
        x = _ring(n, rng, box)
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.tensor(box))
        ref = evaluate(cvs, x, box, [12.0] * n)
        for i, c in enumerate(cvs):
            d = float(s[i]) - ref[c.name]
            if c.period > 0:
                d = (d + math.pi) % (2 * math.pi) - math.pi
            wv = max(wv, abs(d) / max(1.0, abs(ref[c.name])))
            g, = torch.autograd.grad(s[i], xt, retain_graph=True)
            fd = np.zeros_like(x)
            for a in range(n):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += 1e-6
                    xm[a, k] -= 1e-6
                    dv = evaluate(cvs, xp, box, [12.0] * n)[c.name] - evaluate(cvs, xm, box, [12.0] * n)[c.name]
                    if c.period > 0:
                        dv = (dv + math.pi) % (2 * math.pi) - math.pi
                    fd[a, k] = dv / 2e-6
            wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  puckering {n}: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6


def test_closed_forms():
    from om_sampling.cv.reference import pucker_values
    t = 2 * np.pi * np.arange(6) / 6
    flat = np.column_stack([np.cos(t), np.sin(t), np.zeros(6)]) * 0.14
    assert pucker_values(flat)["amplitude"] < 1e-12
    h = 0.025
    chair = flat + np.column_stack([np.zeros(6), np.zeros(6), h * (-1.0) ** np.arange(6)])
    v = pucker_values(chair)
    assert abs(abs(v["qz"]) - math.sqrt(6) * h) < 1e-12 and abs(v["amplitude"] - math.sqrt(6) * h) < 1e-12
    assert min(abs(v["theta"]), abs(v["theta"] - math.pi)) < 1e-9
