"""Correctness of a TorchForce plugin build: DHFR, path A phi/psi (graphs on), DeterministicForces, fixed start
(JAC.inpcrd, no minimization: the CUDA minimizer is not reproducible), fixed seeds; 2000 steps; save positions,
group-1 energy and forces at the end. Builds that only differ in host synchronization must agree bit for bit.
    OPENMM_PLUGIN_DIR=<plugins_X> PYTHONPATH=src python check_traj.py <tag>"""
import os, sys
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
import openmmtools
from om_sampling.runtime.openmm_torchforce import PathABias
from om_sampling.spec import BiasSpec, CVSpec

tag = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm, crd = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop")), app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
prot = [r for r in prm.topology.residues() if any(x.name == "CA" for x in r.atoms())]
mid = prot[len(prot) // 2].index
pp = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
pa = PathABias(pp, [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": [200.0, 150.0], "at": [-1.2, 2.9]})],
               system, prm.topology, cuda_graphs=True)
for f in system.getForces():
    if type(f).__name__ == "TorchForce":
        f.setForceGroup(1)
integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
integ.setRandomNumberSeed(20261102)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"),
                 {"Precision": "mixed", "DeterministicForces": "true"})
ctx.setPeriodicBoxVectors(*crd.boxVectors)
ctx.setPositions(crd.positions)
ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261102)
integ.step(2000)
st = ctx.getState(getPositions=True)
g1 = ctx.getState(getEnergy=True, getForces=True, groups={1})
np.savez(os.path.join(here, f"traj_{tag}.npz"), pos=st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
         e1=g1.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
         f1=g1.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
loaded = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libOpenMMTorchCUDA" in l})
print(tag, "plugin dir", os.environ.get("OPENMM_PLUGIN_DIR"), "loaded", loaded, "E1", g1.getPotentialEnergy(), flush=True)
