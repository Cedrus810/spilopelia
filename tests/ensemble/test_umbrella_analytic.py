"""Ensemble test of umbrella sampling through the user-facing path (config dict -> PathABias -> SegmentRunner), on an
analytic model with an exact answer (v0.3 §7.5), non-periodic System (also covers the no-PBC TorchForce signature).
Runtime ~3 min (Reference platform, TorchForce ~300 us/step on CPU).

Model: particle 1 (1 amu) around a fixed massless anchor (particle 0, origin); U(r) = h((r - r0)^2 / w^2 - 1)^2 on the
anchor distance r (native CustomBondForce), h = 10 kJ/mol, r0 = 1 nm, w = 0.3 nm. CV d = distance(0, 1); umbrella
windows 0.5 kappa (d - c)^2 (kappa = 300) from our TorchForce. Exact biased density in window c:
p(r) ~ r^2 exp(-beta(U + B_c)) (3D, r^2 Jacobian); <r> and Var(r) by quadrature.

Criterion: per window and moment, |sample - exact| <= 4 sigma, sigma from 20 block estimates (block = 9 ps, >> the
~0.1-1 ps correlation time). With 19 degrees of freedom P(|t| > 4) = 7.7e-4 per comparison, ~1% for all 10.
Integrator: LangevinMiddle, dt = 1 fs, omega dt <= 0.05 (omega^2 = (kappa + U'')/m), configurational error far below sigma.
Negative controls (printed, must fail by > 4 sigma somewhere): the same data against (a) a reference without the r^2
Jacobian, (b) a reference with 2 kappa (the "lost 1/2" bug). They show the test can see errors of these kinds.
"""

import pytest

import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u

from conftest import OUT

pytestmark = [pytest.mark.cpu]
KT = 8.314462618e-3 * 300.0
H, R0, W, KAPPA, MASS = 10.0, 1.0, 0.3, 300.0, 1.0
CENTERS = [0.7, 0.85, 1.0, 1.15, 1.3]
STEPS, SEG, NBLOCK = 100_000, 10, 20


def exact(c, jacobian=True, kappa=KAPPA):
    r = np.linspace(1e-6, 3.0, 300_001)
    U = H * ((r - R0) ** 2 / W ** 2 - 1) ** 2 + 0.5 * kappa * (r - c) ** 2
    p = np.exp(-(U - U.min()) / KT) * (r ** 2 if jacobian else 1.0)
    z = np.trapezoid(p, r)
    m = np.trapezoid(r * p, r) / z
    return m, np.trapezoid((r - m) ** 2 * p, r) / z


def test_umbrella_windows_analytic():
    from om_sampling.runtime.openmm_torchforce import PathABias, SegmentRunner
    from om_sampling.spec import config_from_dict, umbrella_windows
    base = config_from_dict({
        "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1]}],
        "biases": [{"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": KAPPA, "at": CENTERS[0]}]})
    windows = umbrella_windows(base.biases[0], {"d": CENTERS})
    root = os.path.join(OUT, "umbrella_analytic")
    shutil.rmtree(root, ignore_errors=True)
    worst, ctrl = 0.0, {"no Jacobian": 0.0, "2 kappa": 0.0}
    for i, wb in enumerate(windows):
        system = mm.System()
        system.addParticle(0.0)
        system.addParticle(MASS)
        well = mm.CustomBondForce(f"{H}*((r-{R0})^2/{W}^2-1)^2")
        well.addBond(0, 1, [])
        system.addForce(well)
        bias = PathABias([base.cvs[0]], [wb], system, readout_device="cpu")
        assert not bias.use_pbc
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 20 / u.picosecond, 0.001 * u.picoseconds)
        integ.setRandomNumberSeed(1000 + i)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
        c = wb.parameters["at"][0]
        ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(c, 0, 0)] * u.nanometer)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 2000 + i)
        out = os.path.join(root, f"w{i}")
        SegmentRunner(ctx, bias, SEG, out, run_id=f"w{i}", checkpoint_every=STEPS // SEG, log=lambda m: None).run(STEPS)
        d = np.loadtxt(os.path.join(out, "colvar.dat"), comments="#")[:, 3]
        d = d[len(d) // 10:]  # drop the first 10%
        blocks = np.array_split(d, NBLOCK)
        refs = {"exact": exact(c), "no Jacobian": exact(c, jacobian=False), "2 kappa": exact(c, kappa=2 * KAPPA)}
        line = f"  window c={c:.2f}:"
        for k, (label, f) in enumerate((("<r>", np.mean), ("Var(r)", np.var))):
            be = np.array([f(b) for b in blocks])
            est, sig = f(d), be.std(ddof=1) / np.sqrt(NBLOCK)
            z = {name: (est - ref[k]) / sig for name, ref in refs.items()}
            worst = max(worst, abs(z["exact"]))
            for name in ctrl:
                ctrl[name] = max(ctrl[name], abs(z[name]))
            line += (f"  {label} {est:.5f} exact {refs['exact'][k]:.5f} sigma {sig:.1e} z {z['exact']:+.2f}"
                     f" (controls: noJ {z['no Jacobian']:+.1f}, 2k {z['2 kappa']:+.1f})")
            assert abs(z["exact"]) <= 4.0, line
        print(line)
    print(f"  worst |z| vs exact {worst:.2f} (criterion 4); negative controls, largest |z|: "
          + ", ".join(f"{k} {v:.1f}" for k, v in ctrl.items()) + " (each must be > 4)")
    assert all(v > 4.0 for v in ctrl.values())
