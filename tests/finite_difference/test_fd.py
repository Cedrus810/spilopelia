"""Forces of the PathABias TorchForce (CUDA, double) vs central finite differences of its own energy.

Criterion (G0 RESULTS.md): |F - FD(h/2)| <= 10*|FD(h) - FD(h/2)| + 1e3*eps64*max(|E|,1)/(h/2), h = 1e-4 nm.
The first term is the Richardson estimate of the truncation error, the second the rounding floor. For an exact force
the ratio |F - FD(h/2)| / (10*|FD(h) - FD(h/2)|) is 1/30 (truncation O(h^2)), which G0 observed (0.034).
"""

import pytest

import numpy as np
import openmm as mm
import openmm.unit as u

from ala2_case import context, energy_forces
from conftest import EPS64

pytestmark = [pytest.mark.gpu]
H = 1e-4


def test_fd(ala2):
    from om_sampling.runtime.openmm_torchforce import PathABias
    system = ala2.make_system()
    PathABias(ala2.cvs, ala2.biases, system, ala2.topology, force_group=1)
    ctx = context(system, "double")
    worst, worst_ratio, n = 0.0, 0.0, 0
    for fi in (0, 7, 14):
        x0 = ala2.frames[fi]
        e0, f0 = energy_forces(ctx, x0, ala2.box)
        atoms = np.nonzero(np.abs(f0).max(1) > 0)[0]

        def E(x):
            ctx.setPositions(x * u.nanometer)
            return ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

        for a in atoms:
            for k in range(3):
                fd = {}
                for h in (H, H / 2):
                    xp, xm = x0.copy(), x0.copy()
                    xp[a, k] += h; xm[a, k] -= h
                    fd[h] = -(E(xp) - E(xm)) / (2 * h)
                est = 10 * abs(fd[H] - fd[H / 2])
                floor = 1e3 * EPS64 * max(abs(e0), 1.0) / (H / 2)
                err = abs(f0[a, k] - fd[H / 2])
                worst = max(worst, err / max(abs(f0[a, k]), 1e-12))
                worst_ratio = max(worst_ratio, err / (est + floor))
                n += 1
                assert err <= est + floor, (fi, a, k, f0[a, k], fd)
        print(f"  frame {fi}: E {e0:.3f} kJ/mol, {len(atoms)} atoms with bias force")
    print(f"  {n} components: worst |F-FD|/(Richardson est + floor) = {worst_ratio:.3f} (exact force -> ~1/30), "
          f"worst relative error {worst:.1e}")
