"""Integrators of this package (2026-12-22, plan 12-16 ticket T137).

MiddleRESPA: LangevinMiddle with a slow force group applied once per outer step,
    V_slow(k h) [V_fast(h) constrain-v R(h/2) O(h) R(h/2) constrain-x]^k,   h = dt / k.
With k = 1 it is LangevinMiddle (Zhang et al. 2019) with the kick split over force groups. It differs from
openmm.MTSLangevinIntegrator (BAOAB-RESPA) in one respect that matters with constraints: that one does not constrain the
velocities between the kick and the drift. On DHFR (rigid water, HBonds, inner step 2 fs) this shifts the temperature and the
potential energy against LangevinMiddle, by the same amount for k = 1, 2 and 4 (experiments/2026-12-22_mts_check/RESULTS.md).
"""
from __future__ import annotations

import math

import openmm as mm
import openmm.unit as u


def _value(q, unit):
    return float(q.value_in_unit(unit)) if u.is_quantity(q) else float(q)


class MiddleRESPA(mm.CustomIntegrator):
    """temperature (K), friction (1/ps), dt (ps, the outer step), slow: force group applied once per step, fast: force groups
    applied k times. Every force of the System must be in one of the groups, as for MTSLangevinIntegrator."""

    def __init__(self, temperature, friction, dt, slow: int, fast, k: int):
        fast, k = sorted(set(int(g) for g in fast)), int(k)
        if k < 1 or not fast or slow in fast or not all(0 <= g <= 31 for g in [slow] + fast):
            raise ValueError(f"MiddleRESPA: k >= 1 and distinct force groups 0..31, got slow {slow}, fast {fast}, k {k}")
        dt, friction = _value(dt, u.picosecond), _value(friction, u.picosecond ** -1)
        super().__init__(dt)
        h = dt / k
        self.addGlobalVariable("a", math.exp(-friction * h))
        self.addGlobalVariable("b", math.sqrt(1 - math.exp(-2 * friction * h)))
        self.addGlobalVariable("kT", 0.0)
        self.setTemperature(temperature)
        self.addPerDofVariable("x1", 0)
        self.addUpdateContextState()
        self.addComputePerDof("v", f"v+dt*f{int(slow)}/m")
        for _ in range(k):
            for g in fast:                                   # one force group per expression (CustomIntegrator)
                self.addComputePerDof("v", f"v+(dt/{k})*f{g}/m")
            self.addConstrainVelocities()
            self.addComputePerDof("x", f"x+(dt/{2 * k})*v")
            self.addComputePerDof("v", "a*v+b*sqrt(kT/m)*gaussian")
            self.addComputePerDof("x", f"x+(dt/{2 * k})*v")
            self.addComputePerDof("x1", "x")
            self.addConstrainPositions()
            self.addComputePerDof("v", f"v+(x-x1)/(dt/{k})")

    def setTemperature(self, temperature):
        set_temperature(self, temperature)


def set_temperature(integrator, temperature):
    """also for openmm.MTSLangevinIntegrator, which has no setTemperature (its noise reads the global kT)"""
    t = _value(temperature, u.kelvin)
    if isinstance(integrator, mm.CustomIntegrator):
        integrator.setGlobalVariableByName("kT", (u.MOLAR_GAS_CONSTANT_R * t * u.kelvin).value_in_unit(u.kilojoule_per_mole))
    else:
        integrator.setTemperature(t * u.kelvin)
