"""Analytic energy/force oracle vs OpenMM Reference; marginal factorization and well geometry.

Roundoff floor is 1e4 eps64 * max(1, |quantity|), the existing double backend rule.
"""


import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64
from om_sampling.models import DoubleWell2D, Harmonic2D

pytestmark = [pytest.mark.cpu]

@pytest.mark.parametrize("model", [Harmonic2D(), DoubleWell2D()])
def test_native_oracle(model):
    system = model.create_system()
    ctx = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    for r in np.random.default_rng(17).uniform(-.8, .8, (12, 3)):
        ctx.setPositions([r])
        st = ctx.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer)[0]
        np.testing.assert_allclose(e, model.energy(r), rtol=0, atol=1e4*EPS64*max(1, abs(e)))
        np.testing.assert_allclose(f, model.forces(r), rtol=0, atol=1e4*EPS64*max(1, abs(f).max()))


def test_exact_marginal_and_wells():
    for model in (Harmonic2D(), DoubleWell2D()):
        # Integrating over y,z contributes the same factor at every x. This tests x marginal differences.
        y = np.linspace(-2, 2, 1001)
        beta = 1/(.008314462618*300)
        points = np.zeros((len(y), 3))
        points[:, 1] = y
        integral = []
        for x in (-.7, -.1, .6):
            points[:, 0] = x
            integral.append(np.trapezoid(np.exp(-beta*model.energy(points)), y))
        marginal = -np.log(integral)/beta
        exact = model.exact_fes_x(np.array([-.7, -.1, .6]))
        np.testing.assert_allclose(marginal-marginal[0], exact-exact[0], rtol=0, atol=1e4*EPS64*max(1, abs(exact).max()))
    m = DoubleWell2D()
    assert m.exact_fes_x(-m.half_separation) == m.exact_fes_x(m.half_separation) == 0
    assert m.exact_fes_x(0) == m.barrier
    assert m.derivative_x(-m.half_separation) == m.derivative_x(0) == m.derivative_x(m.half_separation) == 0


@pytest.mark.parametrize("kwargs", [{"barrier": 0}, {"ky": float("nan")}, {"half_separation": -1}])
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        DoubleWell2D(**kwargs)
