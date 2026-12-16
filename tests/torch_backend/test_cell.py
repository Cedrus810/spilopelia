"""cell CV (2026-12-16, TODOLIST 1215 H37; PLUMED VOLUME / CELL).

Torch vs numpy on random reduced triclinic boxes (exact: the same products / entries), zero atom gradient, refusals
(atoms given, non-periodic System). Physics end to end: 8 free particles in a periodic box with a MonteCarloBarostat
(1 bar, 300 K, every step) and a harmonic bias on the volume (kappa 10 kJ/mol/nm^6, at 8 nm^3) through the path A
TorchForce, Reference platform: the volume density is V^N exp(-beta (P V + 0.5 kappa (V - V0)^2)) (N = 8 molecules,
OpenMM's MC barostat acceptance), so <V> by quadrature; the run's <V> must match within 4 block standard errors
(8 blocks, measured on the run).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]


def test_vs_numpy_and_refusals():
    import openmm as mm
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.cv import CELL_COMPONENTS, CVSpec
    cvs = resolve([CVSpec(f"c{k}", "cell", (), True, {"component": k}) for k in CELL_COMPONENTS], None, 2)
    cvset = torch.jit.script(CVSet(cvs, [1.0, 1.0], True))
    rng = np.random.default_rng(2)
    for _ in range(3):
        a = rng.uniform(2, 3)
        box = np.array([[a, 0, 0], [rng.uniform(-a / 2, a / 2), rng.uniform(2, 3), 0],
                        [rng.uniform(-a / 2, a / 2), rng.uniform(-1, 1), rng.uniform(2, 3)]])
        x = torch.tensor(rng.uniform(0, 2, (2, 3)), requires_grad=True)
        s = cvset(x, torch.tensor(box))
        ref = evaluate(cvs, x.detach().numpy(), box, [1.0, 1.0])
        assert [float(v) for v in s] == [ref[c.name] for c in cvs]
        g, = torch.autograd.grad(s.sum(), x, allow_unused=True)
        assert g is None or float(g.abs().max()) == 0.0
    with pytest.raises(ValueError, match="no atoms"):
        CVSpec("v", "cell", (0,), True, {})
    sysn = mm.System()
    sysn.addParticle(1.0)
    with pytest.raises(ValueError, match="periodic System"):
        PathABias([CVSpec("v", "cell", (), True, {})], [], sysn, None, cuda_graphs=False, readout_device="cpu")


def test_volume_bias_with_barostat():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    N, T, P, K, V0 = 8, 300.0, 1.0, 10.0, 8.0
    system = mm.System()
    for _ in range(N):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(2, 0, 0), mm.Vec3(0, 2, 0), mm.Vec3(0, 0, 2))
    nb = mm.NonbondedForce()                         # zero charges / epsilon: makes the System periodic, no forces
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.9)
    for _ in range(N):
        nb.addParticle(0.0, 0.1, 0.0)
    system.addForce(nb)
    system.addForce(mm.MonteCarloBarostat(P * u.bar, T * u.kelvin, 1))
    pa = PathABias([CVSpec("v", "cell", (), True, {})],
                   [BiasSpec("bv", "harmonic", ("v",), {"kappa": K, "at": V0})], system, None, cuda_graphs=False,
                   readout_device="cpu")
    integ = mm.LangevinMiddleIntegrator(T * u.kelvin, 10 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(11)
    c = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    c.setPositions(np.random.default_rng(1).uniform(0, 2, (N, 3)) * u.nanometer)
    c.setVelocitiesToTemperature(T * u.kelvin, 12)
    vols = []
    for _ in range(3000):
        integ.step(10)
        vols.append(float(pa.cv_values(c)[0]))
    v = np.array(vols[300:])
    kt = 0.0083144626 * T
    pv = P * 0.0602214076                             # bar -> kJ/mol/nm^3
    g = np.linspace(1e-3, 20, 200001)
    lw = N * np.log(g) - (pv * g + 0.5 * K * (g - V0) ** 2) / kt
    w = np.exp(lw - lw.max())
    exact = float((g * w).sum() / w.sum())
    blocks = np.array([b.mean() for b in np.array_split(v, 8)])
    se = blocks.std(ddof=1) / np.sqrt(8)
    print(f"  cell: <V> {blocks.mean():.4f} nm^3, exact {exact:.4f}, se {se:.4f}")
    assert abs(blocks.mean() - exact) < 4 * se
