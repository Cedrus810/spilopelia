"""Analytic 2D potentials embedded in 3D with a confined z coordinate: separable ones (Harmonic2D, DoubleWell2D) and
the non-separable Mueller-Brown surface (MullerBrown2D, for the string tests).

Coordinates: nm; energy: kJ/mol. F_x(x) = U_x(x) + C exactly at every temperature,
because the integrals over y and z are independent of x. This is a Cartesian x marginal;
it is not a radial-distance FES. No path, kinetic or convergence claim is made.
OpenMM is imported only when constructing a System.
"""
from dataclasses import dataclass
import math

import numpy as np


def _positive(**values):
    if any(not math.isfinite(float(v)) or v <= 0 for v in values.values()):
        raise ValueError(f"parameters must be finite and positive: {values}")


class _Separable:
    def energy(self, positions):
        r = np.asarray(positions, dtype=np.float64)
        return self.exact_fes_x(r[..., 0]) + .5*self.ky*r[..., 1]**2 + .5*self.kz*r[..., 2]**2

    def forces(self, positions):
        r = np.asarray(positions, dtype=np.float64)
        return np.stack((-self.derivative_x(r[..., 0]), -self.ky*r[..., 1], -self.kz*r[..., 2]), axis=-1)

    def create_system(self, mass=1.0):
        """One particle, non-periodic, native CustomExternalForce (no TorchForce)."""
        import openmm as mm
        _positive(mass=mass)
        system = mm.System()
        system.addParticle(float(mass))
        f = mm.CustomExternalForce(self.expression)
        f.addParticle(0, [])
        system.addForce(f)
        return system


@dataclass(frozen=True)
class Harmonic2D(_Separable):
    kx: float = 40.0
    ky: float = 60.0
    kz: float = 60.0

    def __post_init__(self):
        _positive(kx=self.kx, ky=self.ky, kz=self.kz)

    @property
    def expression(self):
        return f"0.5*({self.kx!r}*x^2+{self.ky!r}*y^2+{self.kz!r}*z^2)"

    def exact_fes_x(self, x):
        return .5*self.kx*np.asarray(x, dtype=np.float64)**2

    def derivative_x(self, x):
        return self.kx*np.asarray(x, dtype=np.float64)


@dataclass(frozen=True)
class DoubleWell2D(_Separable):
    barrier: float = 8.0
    half_separation: float = .5
    ky: float = 60.0
    kz: float = 60.0

    def __post_init__(self):
        _positive(barrier=self.barrier, half_separation=self.half_separation, ky=self.ky, kz=self.kz)

    @property
    def expression(self):
        return (f"{self.barrier!r}*((x/{self.half_separation!r})^2-1)^2"
                f"+0.5*{self.ky!r}*y^2+0.5*{self.kz!r}*z^2")

    def exact_fes_x(self, x):
        return self.barrier*((np.asarray(x, dtype=np.float64)/self.half_separation)**2-1)**2

    def derivative_x(self, x):
        x = np.asarray(x, dtype=np.float64)
        return 4*self.barrier*x/self.half_separation**2*((x/self.half_separation)**2-1)


# Mueller-Brown parameters (K. Mueller, L. D. Brown, Theor. Chim. Acta 53, 75 (1979)), in its own units
_MB_A = (-200.0, -100.0, -170.0, 15.0)
_MB_a = (-1.0, -1.0, -6.5, 0.7)
_MB_b = (0.0, 0.0, 11.0, 0.6)
_MB_c = (-10.0, -10.0, -6.5, 0.7)
_MB_x0 = (1.0, 0.0, -0.5, -1.0)
_MB_y0 = (0.0, 0.5, 1.5, 1.0)


@dataclass(frozen=True)
class MullerBrown2D:
    """U(x, y, z) = energy_scale * V_MB(x / length_scale, y / length_scale) + 0.5 kz z^2 (nm, kJ/mol).

    Not separable: the string tests (docs/design_string.md S-V1..S-V3) use it because its minimum energy path is
    curved and has two saddles. With the CVs (x, y) of one particle, F(x, y) = U(x, y) + C exactly (z is separable)."""
    energy_scale: float = 0.25
    length_scale: float = 0.5
    kz: float = 60.0

    def __post_init__(self):
        _positive(energy_scale=self.energy_scale, length_scale=self.length_scale, kz=self.kz)

    def _terms(self, x, y):
        u, v = np.asarray(x, dtype=np.float64) / self.length_scale, np.asarray(y, dtype=np.float64) / self.length_scale
        out = []
        for A, a, b, c, x0, y0 in zip(_MB_A, _MB_a, _MB_b, _MB_c, _MB_x0, _MB_y0):
            du, dv = u - x0, v - y0
            out.append((A * np.exp(a * du * du + b * du * dv + c * dv * dv), a, b, c, du, dv))
        return out

    def energy_xy(self, x, y):
        return self.energy_scale * sum(t[0] for t in self._terms(x, y))

    def gradient_xy(self, x, y):
        """(dU/dx, dU/dy) in kJ/mol/nm."""
        gx = gy = 0.0
        for e, a, b, c, du, dv in self._terms(x, y):
            gx = gx + e * (2 * a * du + b * dv)
            gy = gy + e * (b * du + 2 * c * dv)
        f = self.energy_scale / self.length_scale
        return f * gx, f * gy

    def hessian_xy(self, x, y):
        """((Uxx, Uxy), (Uxy, Uyy)) in kJ/mol/nm^2."""
        hxx = hxy = hyy = 0.0
        for e, a, b, c, du, dv in self._terms(x, y):
            px, py = 2 * a * du + b * dv, b * du + 2 * c * dv
            hxx = hxx + e * (px * px + 2 * a)
            hxy = hxy + e * (px * py + b)
            hyy = hyy + e * (py * py + 2 * c)
        f = self.energy_scale / self.length_scale ** 2
        return f * hxx, f * hxy, f * hyy

    def energy(self, positions):
        r = np.asarray(positions, dtype=np.float64)
        return self.energy_xy(r[..., 0], r[..., 1]) + .5 * self.kz * r[..., 2] ** 2

    @property
    def expression(self):
        L = self.length_scale
        terms = [f"{A!r}*exp({a!r}*(x/{L!r}-{x0!r})^2+{b!r}*(x/{L!r}-{x0!r})*(y/{L!r}-{y0!r})+{c!r}*(y/{L!r}-{y0!r})^2)"
                 for A, a, b, c, x0, y0 in zip(_MB_A, _MB_a, _MB_b, _MB_c, _MB_x0, _MB_y0)]
        return f"{self.energy_scale!r}*(" + "+".join(terms) + f")+0.5*{self.kz!r}*z^2"

    def create_system(self, mass=1.0):
        """One particle, non-periodic, native CustomExternalForce (no TorchForce)."""
        import openmm as mm
        _positive(mass=mass)
        system = mm.System()
        system.addParticle(float(mass))
        f = mm.CustomExternalForce(self.expression)
        f.addParticle(0, [])
        system.addForce(f)
        return system
