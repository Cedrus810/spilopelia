"""Pair CV values, chain rule, PBC and full-list semantics (CPU float64, TorchScript).

Value floor: 1e4 eps64 * max(1, |s|), as in existing backend tests.
Gradient criterion: 10 * Richardson difference + 1e3 eps64 * max(1, |s|)/(h/2), h=1e-4 nm.
Native Reference forces use a 1e4 eps64 scaled floor (no CUDA fixed-point force quantization here).
"""


import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
import torch

from conftest import EPS64
from om_sampling.backends.torch import CVSet
from om_sampling.cv import contact_map, resolve
from om_sampling.cv.reference import evaluate
from om_sampling.spec import CVSpec, config_from_dict

pytestmark = [pytest.mark.cpu]
BOX = np.array([[2., 0., 0.], [.2, 2.2, 0.], [-.1, .3, 2.4]])
# Finite differences stay away from minimum-image branch surfaces (the CV is not differentiable there).
X = np.array([[.1, .2, .3], [.5, .3, .25], [.7, .6, .3], [1.06, .4, .6]])


def specs():
    return resolve([
        CVSpec("cn", "coordination", ((0, 1, 2), (1, 2, 3)), parameters={"r0": .4}),
        CVSpec("ct", "contacts", ((0, 1), (0, 2), (2, 3)),
               parameters={"r0": .5, "nn": 4, "weights": [2, -1, .5], "cutoff_start": .6, "cutoff": .9}),
        CVSpec("raw", "contacts", ((0, 1),), pbc=False, parameters={"r0": .4}),
        CVSpec("mix", "combine", parameters={"args": ["cn", "ct"], "coefficients": [.7, -2]})], n_atoms=4)


def test_values_gradients_and_images():
    cvs = specs()
    model = torch.jit.script(CVSet(cvs, np.ones(4), True))
    box = torch.tensor(BOX)
    rng = np.random.default_rng(74)
    for frame in [X, *[X + rng.normal(0, .1, X.shape) for _ in range(3)]]:
        x = torch.tensor(frame, requires_grad=True)
        s = model(x, box)
        ref = np.array(list(evaluate(cvs, frame, BOX, np.ones(4)).values()))
        np.testing.assert_allclose(s.detach(), ref, rtol=0, atol=1e4*EPS64*max(1, abs(ref).max()))
        for ci in range(len(cvs)):
            grad = torch.autograd.grad(s[ci], x, retain_graph=True)[0].numpy()
            fd = {}
            for h in (1e-4, 5e-5):
                out = np.empty_like(frame)
                for a in range(4):
                    for k in range(3):
                        xp, xm = frame.copy(), frame.copy()
                        xp[a, k] += h
                        xm[a, k] -= h
                        out[a, k] = (evaluate(cvs, xp, BOX, np.ones(4))[cvs[ci].name]
                                     - evaluate(cvs, xm, BOX, np.ones(4))[cvs[ci].name])/(2*h)
                fd[h] = out
            bound = 10*abs(fd[1e-4] - fd[5e-5]) + 1e3*EPS64*max(1, abs(ref[ci]))/5e-5
            assert np.all(abs(grad - fd[5e-5]) <= bound)
    shifted = X + rng.integers(-2, 3, (4, 3)) @ BOX
    a, b = model(torch.tensor(X), box).numpy(), model(torch.tensor(shifted), box).numpy()
    # The NOPBC contact must change; the periodic slots must not.
    np.testing.assert_allclose(a[[0, 1, 3]], b[[0, 1, 3]], rtol=0, atol=1e4*EPS64)
    assert abs(a[2]-b[2]) > .01


def test_overlap_cutoff_and_entering_pairs():
    cv = CVSpec("q", "contacts", ((0, 1),), parameters={"r0": .4, "cutoff_start": .5, "cutoff": .8})
    model = torch.jit.script(CVSet(resolve([cv], n_atoms=2), [1, 1], False))
    for r in (1.2, .4, 0., .5, .8, .800001):
        x = torch.tensor([[0., 0., 0.], [r, 0., 0.]], requires_grad=True, dtype=torch.float64)
        value = model(x, torch.zeros(3, 3, dtype=torch.float64))[0]
        grad = torch.autograd.grad(value, x)[0]
        assert torch.isfinite(grad).all()
        if r >= .8:
            assert value == 0 and torch.equal(grad, torch.zeros_like(grad))
        elif r == 0:
            assert value == 1 and torch.equal(grad, torch.zeros_like(grad))
        elif r == .4:
            assert value == .5  # pair initially outside cutoff was not pruned
            assert abs(grad[1, 0].item() + 6/(4*.4)) < 1e4*EPS64


def test_counting_map_and_sharing():
    cvs = resolve([CVSpec("q", "coordination", ((0, 1, 2), (0, 1, 2)), parameters={"r0": .4}),
                   *contact_map("m", [(0, 1), (0, 2), (1, 2)], r0=.4)], n_atoms=3)
    model = CVSet(cvs, np.ones(3), False)
    assert model.n_pairs == 3  # shared across coordination and three map components
    s = torch.jit.script(model)(torch.zeros(3, 3, dtype=torch.float64), torch.zeros(3, 3, dtype=torch.float64))
    assert s.tolist() == [3, 1, 1, 1]  # unordered pairs counted once, self pairs excluded
    cvs = resolve([CVSpec("q", "coordination", (0, (1, 2)), parameters={"r0": .4})], n_atoms=3)
    assert CVSet(cvs, np.ones(3), False).n_pairs == 2  # singleton group


def test_torchforce_vs_native_reference():
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.runtime.openmm_torchforce import PathABias
    cfg = config_from_dict({"cvs": [c.to_dict() for c in specs()], "biases": [
        {"name": "b", "kind": "harmonic", "cvs": ["cn", "ct", "mix"], "kappa": [2, 3, 4], "at": [.2, .3, .4]}]})
    for native in (False, True):
        system = mm.System()
        for _ in range(4):
            system.addParticle(1)
        if native:
            system.addForce(native_force(cfg.cvs, cfg.biases, np.ones(4), False))
        else:
            PathABias.from_config(cfg, system, cuda_graphs=False, readout_device="cpu")
        ctx = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(X)
        st = ctx.getState(getEnergy=True, getForces=True)
        energy = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        force = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer)
        if not native:
            ref_e, ref_f = energy, force
        else:
            np.testing.assert_allclose(energy, ref_e, rtol=0, atol=1e4*EPS64*max(1, abs(ref_e)))
            np.testing.assert_allclose(force, ref_f, rtol=0, atol=1e4*EPS64*max(1, abs(ref_f).max()))
        del ctx


@pytest.mark.parametrize("changes", [
    {"r0": 0}, {"r0": float("nan")}, {"r0": .3, "nn": 3}, {"r0": .3, "nn": True},
    {"r0": .3, "cutoff": 1}, {"r0": .3, "cutoff_start": 1, "cutoff": 1},
    {"r0": .3, "weights": [1, 2]}, {"r0": .3, "skin": .2}])
def test_bad_switch(changes):
    with pytest.raises(ValueError):
        CVSpec("q", "contacts", ((0, 1),), parameters=changes)


@pytest.mark.parametrize("pairs", [((0, 1), (1, 0)), ((0, 0),), ((0, 5),)])
def test_bad_pairs(pairs):
    with pytest.raises(ValueError):
        resolve([CVSpec("q", "contacts", pairs, parameters={"r0": .3})], n_atoms=3)
