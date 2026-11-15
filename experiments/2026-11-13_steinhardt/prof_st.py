"""One DHFR Context (mixed) with q6 over the first 2000 water oxygens, MOLINK list mode (arg 'list') or all pairs ('all');
warmup 100 steps, then 300 profiled steps. Run under nsys; kernel table by nsys stats."""
import os, sys
sys.path[:0] = ["src"]
import numpy as np, openmm as mm, openmm.app as app, openmm.unit as u, openmmtools
from om_sampling.runtime.molink_force import PathAMolink
from om_sampling.spec import BiasSpec, CVSpec
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop")); crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
water_o = [a.index for a in prm.topology.atoms() if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
sw = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}
cvs = [CVSpec("q", "q6", (tuple(water_o[:2000]),), True, sw)]
system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
PathAMolink(cvs, [BiasSpec("b", "harmonic", ("q",), {"kappa": [500.0], "at": [0.3]})], system, prm.topology,
            steinhardt_neighbor_list=(sys.argv[1] == "list"))
ctx = mm.Context(system, mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds),
                 mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPeriodicBoxVectors(*crd.boxVectors); ctx.setPositions(crd.positions)
ctx.getIntegrator().step(100); ctx.getState(getEnergy=True)
ctx.getIntegrator().step(300); ctx.getState(getEnergy=True)
print("done")
