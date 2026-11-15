"""Controls for diag_dynamics.log (molink-56's suggestion, 2026-11-11): is the group-0 difference between the all-pairs
and the list-mode Contexts caused by molink's neighbor list, or by OpenMM CUDA not being bitwise reproducible between
Contexts? Same DHFR case (PME 0.9 nm, mixed). Pairs of Contexts compared at identical positions:
  A  all vs all            (no neighbor list in either; default properties)
  A0 all vs list           (repeat of diag_dynamics.log, default properties)
  B  all vs list           (both DeterministicForces=true)
  C  all vs all            (both DeterministicForces=true)
For each: group 0 / group 1 max |dF| after setPositions; max |dv| after setVelocitiesToTemperature (same seed); and max
|dx| after 10 steps (same integrator seed)."""
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "molink")]
from test_molink_hydration_nlist import _dhfr_case  # noqa: E402

from om_sampling.runtime.molink_force import PathAMolink  # noqa: E402

prm, pos0, box, cvs, biases, make = _dhfr_case()


def context(mode, deterministic):
    system = make()
    PathAMolink(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu",
                hydration_neighbor_list=(mode == "list"))
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261111)
    props = {"Precision": "mixed"}
    if deterministic:
        props["DeterministicForces"] = "true"
    c = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), props)
    c.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    return c


def forces(c, g):
    return c.getState(getForces=True, groups={g}).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)


def compare(label, a, b):
    out = []
    for c in (a, b):
        c.setPositions(pos0 * u.nanometer)
        c.getState(getPositions=True)
        c.setPositions(pos0 * u.nanometer)                      # second set: full precision on mixed (diag_roundtrip)
    df0 = np.abs(forces(a, 0) - forces(b, 0)).max()
    df1 = np.abs(forces(a, 1) - forces(b, 1)).max()
    for c in (a, b):
        c.setVelocitiesToTemperature(300 * u.kelvin, 7)
    va, vb = [c.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
              for c in (a, b)]
    for c in (a, b):
        c.getIntegrator().step(10)
    xa, xb = [c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer) for c in (a, b)]
    print(f"{label:34s} group0 max|dF| {df0:.2e}   group1 max|dF| {df1:.2e}   after setVelocities max|dv| "
          f"{np.abs(va - vb).max():.2e}   after 10 steps max|dx| {np.abs(xa - xb).max():.2e}", flush=True)


for label, ma, mb, det in (("A  all vs all, default", "all", "all", False),
                           ("A0 all vs list, default", "all", "list", False),
                           ("B  all vs list, DeterministicForces", "all", "list", True),
                           ("C  all vs all, DeterministicForces", "all", "all", True)):
    a, b = context(ma, det), context(mb, det)
    compare(label, a, b)
    del a, b
