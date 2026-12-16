"""flat_bottom static bias (2026-12-16, TODOLIST 1215 H73).

Identity: flat_bottom(at, w, kappa) == upper_wall(at + w, kappa / 2, exp 2) + lower_wall(at - w, kappa / 2, exp 2) in
bias.reference (exact); zero inside the flat region; BiasSet (TorchScript) vs the reference at random points (a
periodic CV across the wrap included; double: 1e-12) and its gradient vs central differences; opes_dg.static_energy
equals the reference per frame.
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]


def _cvs():
    from om_sampling.spec.cv import CVSpec
    return [CVSpec("d", "distance", (0, 1), False, {}), CVSpec("phi", "torsion", (0, 1, 2, 3), False, {})]


def _b():
    from om_sampling.spec.bias import BiasSpec
    return BiasSpec("fb", "flat_bottom", ("d", "phi"), {"kappa": [300.0, 50.0], "at": [0.5, 3.0], "width": [0.1, 0.4]})


def test_identity_and_flat_region():
    from om_sampling.bias.reference import energy
    from om_sampling.spec.bias import BiasSpec
    per = {"d": 0.0, "phi": 2 * math.pi}
    walls = [BiasSpec("u", "upper_wall", ("d",), {"kappa": 150.0, "at": 0.6, "exp": 2.0}),
             BiasSpec("l", "lower_wall", ("d",), {"kappa": 150.0, "at": 0.4, "exp": 2.0})]
    from om_sampling.spec.bias import BiasSpec as B
    fb = B("fb", "flat_bottom", ("d",), {"kappa": 300.0, "at": 0.5, "width": 0.1})
    for d in np.linspace(0.2, 0.8, 61):
        assert abs(energy([fb], {"d": d}, per) - energy(walls, {"d": d}, per)) < 1e-12
    assert energy([_b()], {"d": 0.55, "phi": -3.0}, per) == 0.0       # phi -3.0 is 0.28 from 3.0 across the wrap


def test_torch_vs_reference_and_static_energy():
    from om_sampling.analysis.opes_dg import static_energy
    from om_sampling.backends.torch.biasset import BiasSet
    from om_sampling.bias.reference import energy
    from om_sampling.spec.config import Config
    cvs, b = _cvs(), _b()
    per = {c.name: c.period for c in cvs}
    bs = torch.jit.script(BiasSet([b], cvs))
    params = torch.tensor([b.global_parameters()[g] for g in bs.param_names], dtype=torch.float64)
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(0.2, 0.9, 40), rng.uniform(-math.pi, math.pi, 40)])
    for d, phi in pts:
        st = torch.tensor([d, phi], dtype=torch.float64, requires_grad=True)
        e = bs(st, params)
        ref = energy([b], {"d": d, "phi": phi}, per)
        assert abs(float(e) - ref) < 1e-12
        g, = torch.autograd.grad(e, st)
        h = 1e-6
        fd = [(energy([b], {"d": d + h, "phi": phi}, per) - energy([b], {"d": d - h, "phi": phi}, per)) / (2 * h),
              (energy([b], {"d": d, "phi": phi + h}, per) - energy([b], {"d": d, "phi": phi - h}, per)) / (2 * h)]
        assert np.abs(g.numpy() - fd).max() < 1e-5 * max(1.0, np.abs(fd).max())
    u, used = static_energy(Config(cvs=tuple(cvs), biases=(b,)), ["d", "phi"], pts)
    assert used == ["fb"] and np.allclose(u, [energy([b], {"d": d, "phi": p}, per) for d, p in pts], atol=1e-12)
