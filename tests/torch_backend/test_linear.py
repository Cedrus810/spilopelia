"""linear bias (2026-12-16, TODOLIST 1215 H24): E = kappa * diff(s, at) (PLUMED RESTRAINT KAPPA=0 SLOPE=kappa).

BiasSet vs bias.reference.energy (periodic and not), gradient = kappa exactly; api: a harmonic particle (kx 40) under
a constant force kappa 10 kJ/mol/nm along -x has <x> = -kappa / kx = -0.25 nm (within 4 x 0.25/sqrt(n_eff)).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]


def test_energy_and_force():
    from om_sampling.backends.torch.biasset import BiasSet
    from om_sampling.bias.reference import energy
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    cvs = [CVSpec("x", "distance", (0, 1), False), CVSpec("t", "torsion", (0, 1, 2, 3), False)]
    b = BiasSpec("ln", "linear", ("x", "t"), {"kappa": [3.0, -2.0], "at": [0.5, 3.0]})
    bs = torch.jit.script(BiasSet([b], cvs))
    p = torch.tensor([b.global_parameters()[n] for n in bs.param_names], dtype=torch.float64)
    for x, t in ((0.2, 1.0), (0.9, -3.0), (0.5, 3.1)):
        s = torch.tensor([x, t], dtype=torch.float64, requires_grad=True)
        e = bs(s, p)
        assert abs(float(e) - energy([b], {"x": x, "t": t}, {"x": 0.0, "t": 2 * np.pi})) < 1e-12
        g, = torch.autograd.grad(e, s)
        assert torch.allclose(g, torch.tensor([3.0, -2.0], dtype=torch.float64))


def test_api_constant_force(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": 40.0, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [{"name": "ln", "kind": "linear", "cvs": ["x"], "kappa": 10.0, "at": 0.0}],
           "run": {"steps": 20000, "segment_steps": 20, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}
    d = tmp_path / "ln"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    lines = open(d / "colvar.dat").read().splitlines()
    x = np.array([[float(v) for v in l.split()] for l in lines[1:]])[100:, 3]
    print(f"  linear: <x> {x.mean():.3f} (exact -0.250), n {len(x)}")
    assert abs(x.mean() + 0.25) < 4 * 0.25 / np.sqrt(len(x) / 5)
