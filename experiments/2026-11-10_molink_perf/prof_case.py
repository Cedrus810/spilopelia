"""One MOLINK case on DHFR (23,558 atoms, mixed), for nsys (user 2026-11-10 "是的 做起来": dig the MOLINK performance on
fulda). Cases: h25 / h64 / h256 = hydration over all 7023 water oxygens with the first L protein heavy atoms of residues
20.. (compare_hyd.py of experiments/2026-11-10_molink_hydration); rmsd159 / rmsd1268 = OPTIMAL RMSD over all CA / all
protein heavy atoms (compare_rmsd.py of experiments/2026-11-08_molink_rmsd); base = no bias. Warmup, then --steps steps
between two getState calls (the profiled window is the whole process; kernels are summed per name by nsys stats).
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src")]

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--warmup", type=int, default=200)
a = ap.parse_args()

import openmm as mm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402
import openmmtools  # noqa: E402

from om_sampling.runtime.molink_force import PathAMolink  # noqa: E402
from om_sampling.spec import BiasSpec, CVSpec  # noqa: E402

data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
pos = np.array(crd.positions.value_in_unit(u.nanometer))
box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
atoms = list(prm.topology.atoms())
system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
water_o = [x.index for x in atoms if x.residue.name in ("WAT", "HOH") and x.element.symbol == "O"]
heavy20 = [x.index for x in atoms if x.residue.index >= 20 and x.residue.name not in ("WAT", "HOH", "Na+", "Cl-")
           and x.element is not None and x.element.symbol != "H"]
prot = [r for r in prm.topology.residues() if any(x.name == "CA" for x in r.atoms())]
ca = [x.index for r in prot for x in r.atoms() if x.name == "CA"]
heavy = [x.index for r in prot for x in r.atoms() if x.element is not None and x.element.symbol != "H"]
c = a.case
if c.startswith("h"):
    L = int(c[1:])
    cvs = [CVSpec(c, "hydration", (tuple(water_o), tuple(heavy20[:L])), True, {"r_on": 0.325, "r_off": 0.375})]
    biases = [BiasSpec("b", "harmonic", (c,), {"kappa": [1.0], "at": [10.0]})]
elif c.startswith("rmsd"):
    idx = ca if c.startswith("rmsd159") else heavy
    typ = "simple" if c.endswith("s") else "optimal"          # rmsd159s: SIMPLE (no Jacobi), diagnosis of msdKernel
    cvs = [CVSpec(c, "rmsd", tuple(idx), True, {"type": typ, "reference": np.round(pos[idx] * 10.0, 3) / 10.0})]
    biases = [BiasSpec("b", "harmonic", (c,), {"kappa": [100.0], "at": [0.1]})]
elif c != "base":
    sys.exit(f"unknown case {c}")
if c != "base":
    PathAMolink(cvs, biases, system, prm.topology)
integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
integ.setRandomNumberSeed(20261110)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
ctx.setPositions(pos * u.nanometer)
mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261110)
integ.step(a.warmup)
ctx.getState(getVelocities=True)
t = time.perf_counter()
integ.step(a.steps)
ctx.getState(getVelocities=True)
print(f"{c}: {1e3 * (time.perf_counter() - t) / a.steps:.4f} ms/step over {a.steps} steps (under nsys)", flush=True)
