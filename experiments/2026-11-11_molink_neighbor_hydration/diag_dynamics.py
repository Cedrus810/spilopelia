"""Diagnosis of test_dynamics_bitwise (list vs all-pairs trajectories differ already at step 100 although single
evaluations are bitwise equal). Same DHFR case; at the same positions compare, between the two Contexts, the energy and
forces of group 0 (OpenMM's own forces) and group 1 (the MOLINK bias) separately, then step both by 1 and compare."""
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "molink")]
from test_molink_hydration_nlist import _dhfr_case, _pair_legs  # noqa: E402


def integ():
    i = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    i.setRandomNumberSeed(20261111)
    return i


prm, pos0, box, cvs, biases, make = _dhfr_case()
legs = _pair_legs(cvs, biases, make, prm.topology, box, pos0, precs=("mixed",), integrator=integ)
ctx = {m: legs[(m, "mixed")][1] for m in ("all", "list")}


def state(c, groups):
    s = c.getState(getEnergy=True, getForces=True, getPositions=True, getVelocities=True, groups=groups)
    return (s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            s.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer),
            s.getPositions(asNumpy=True).value_in_unit(u.nanometer),
            s.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond))


for c in ctx.values():
    c.setPositions(pos0 * u.nanometer)
    c.setVelocitiesToTemperature(300 * u.kelvin, 7)
for label in ("after setPositions", "after 1 step", "after 10 more steps"):
    out = {}
    for m, c in ctx.items():
        out[m] = {g: state(c, {g}) for g in (0, 1)}
    for g in (0, 1):
        a, b = out["all"][g], out["list"][g]
        print(f"{label:22s} group {g}: |dE| {abs(a[0] - b[0]):.2e}, max |dF| {np.abs(a[1] - b[1]).max():.2e}, "
              f"max |dx| {np.abs(a[2] - b[2]).max():.2e}, max |dv| {np.abs(a[3] - b[3]).max():.2e}")
    n = 1 if label == "after setPositions" else 10
    for c in ctx.values():
        c.getIntegrator().step(n)
print("forces groups:", [(f.__class__.__name__, f.getForceGroup()) for f in legs[("list", "mixed")][0].__class__.__mro__[:0]] or "")
for m in ("all", "list"):
    sysf = ctx[m].getSystem()
    print(m, [(sysf.getForce(i).__class__.__name__, sysf.getForce(i).getForceGroup()) for i in range(sysf.getNumForces())])
