"""external grid bias (2026-12-16, TODOLIST 1215 H35; spec/bias.py external, PLUMED EXTERNAL with a C1 Catmull-Rom
interpolation).

Exactness: Catmull-Rom reproduces quadratics (central differences are exact for them), so on a grid of a quadratic
(1-D) / product of quadratics (2-D) the interpolant equals the function at interior points to round-off (1e-12), and
it passes through the nodes. Torch vs numpy reference at random points (a periodic axis included, points outside a
non-periodic axis included: clamped), double: 1e4 eps64 |value|; autograd vs central differences of the reference
(h 1e-6) away from the clamp edges; kappa (scale) as a global parameter; to_dict round trip; opes_dg.static_energy
equals bias.reference.energy per frame.
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _cvs():
    from om_sampling.spec.cv import CVSpec
    return [CVSpec("d", "distance", (0, 1), False, {}), CVSpec("phi", "torsion", (0, 1, 2, 3), False, {})]


def _b1():
    from om_sampling.spec.bias import BiasSpec
    g = np.linspace(0.2, 1.0, 9)
    return BiasSpec("e1", "external", ("d",), {"values": (3 * g * g - 2 * g + 1).tolist(), "grid_min": 0.2,
                                               "grid_max": 1.0, "scale": 1.5})


def _b2():
    from om_sampling.spec.bias import BiasSpec
    gx = np.linspace(0.2, 1.0, 9)
    gy = -math.pi + 2 * math.pi * np.arange(12) / 12
    v = np.outer(gx * gx + 1, np.cos(gy) + 0.5 * np.sin(2 * gy))
    return BiasSpec("e2", "external", ("d", "phi"), {"values": v.tolist(), "grid_min": [0.2, "-pi"],
                                                     "grid_max": [1.0, "pi"]})


def test_quadratic_precision_and_nodes():
    from om_sampling.bias.reference import external_grid, external_value
    from om_sampling.spec.bias import BiasSpec
    gx, gy = np.linspace(0.0, 1.0, 11), np.linspace(-1.0, 1.0, 9)
    f = lambda x, y: (2 * x * x - x + 0.3) * (y * y + 0.5 * y - 1)                      # noqa: E731
    b = BiasSpec("q", "external", ("a", "b"), {"values": f(gx[:, None], gy[None, :]).tolist(),
                                               "grid_min": [0.0, -1.0], "grid_max": [1.0, 1.0]})
    g = external_grid(b, {"a": 0.0, "b": 0.0})
    rng = np.random.default_rng(1)
    worst = 0.0
    for x, y in zip(rng.uniform(0.1, 0.9, 50), rng.uniform(-0.75, 0.75, 50)):
        worst = max(worst, abs(external_value(g, [x, y]) - f(x, y)))
    for i in (0, 3, 10):
        for j in (0, 4, 8):
            assert abs(external_value(g, [gx[i], gy[j]]) - f(gx[i], gy[j])) < 1e-12
    print(f"  external: quadratic reproduction max error {worst:.1e}")
    assert worst < 1e-12


def test_torch_vs_numpy_and_forces():
    from om_sampling.backends.torch.biasset import BiasSet
    from om_sampling.bias.reference import energy
    cvs, biases = _cvs(), [_b1(), _b2()]
    periods = {c.name: c.period for c in cvs}
    bs = torch.jit.script(BiasSet(biases, cvs))
    assert list(bs.param_names) == ["e1_kappa_d", "e2_kappa_d"]
    params = torch.tensor([1.5, 1.0], dtype=torch.float64)
    rng = np.random.default_rng(4)
    wv, wf = 0.0, 0.0
    for d, phi in zip(np.r_[rng.uniform(0.25, 0.95, 20), [0.05, 1.3]], rng.uniform(-math.pi, math.pi, 22)):
        st = torch.tensor([d, phi], dtype=torch.float64, requires_grad=True)
        e = bs(st, params)
        ref = energy(biases, {"d": d, "phi": phi}, periods)
        wv = max(wv, abs(float(e) - ref) / max(1.0, abs(ref)))
        if 0.25 <= d <= 0.95:
            g, = torch.autograd.grad(e, st)
            h = 1e-6
            fd = [(energy(biases, {"d": d + h, "phi": phi}, periods) - energy(biases, {"d": d - h, "phi": phi}, periods)) / (2 * h),
                  (energy(biases, {"d": d, "phi": phi + h}, periods) - energy(biases, {"d": d, "phi": phi - h}, periods)) / (2 * h)]
            wf = max(wf, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    e0 = float(bs(torch.tensor([0.5, 0.3], dtype=torch.float64), params))
    e2 = float(bs(torch.tensor([0.5, 0.3], dtype=torch.float64), torch.tensor([3.0, 1.0], dtype=torch.float64)))
    ref1 = energy([_b1()], {"d": 0.5, "phi": 0.3}, periods)
    assert abs((e2 - e0) - ref1) < 1e-12                 # kappa 1.5 -> 3.0 adds one more e1
    print(f"  external: |torch - numpy| rel {wv:.1e}; |autograd - FD| rel {wf:.1e}")
    assert wv <= 1e4 * EPS64 and wf < 1e-6


def test_round_trip_static_energy_and_refusals():
    from om_sampling.analysis.opes_dg import static_energy
    from om_sampling.bias.reference import energy, external_grid
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.config import Config
    b = _b2()
    assert BiasSpec(**{k: v for k, v in b.to_dict().items() if k in ("name", "kind", "cvs")},
                    parameters={k: v for k, v in b.to_dict().items() if k not in ("name", "kind", "cvs")}) == b
    cvs = _cvs()
    cfg = Config(cvs=tuple(cvs), biases=(b,))
    data = np.array([[0.4, 0.1], [0.7, -2.0], [0.9, 3.0]])
    u, used = static_energy(cfg, ["d", "phi"], data)
    ref = [energy([b], {"d": r[0], "phi": r[1]}, {c.name: c.period for c in cvs}) for r in data]
    assert used == ["e2"] and np.allclose(u, ref, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="spanning its period"):
        external_grid(BiasSpec("x", "external", ("phi",), {"values": [0.0, 1.0, 2.0], "grid_min": -3.0,
                                                           "grid_max": 3.0}), {"phi": 2 * math.pi})
    with pytest.raises(ValueError, match="exactly one of values / file"):
        BiasSpec("x", "external", ("d",), {"grid_min": 0.0, "grid_max": 1.0})
