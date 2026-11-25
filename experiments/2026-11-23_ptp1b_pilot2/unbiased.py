"""PLAN.md step 0 (sigma) + start stability: unbiased NVT 310 K, LangevinMiddle 1/ps, 2 fs, from the equilibrated start
(equil_state.xml), NSTEPS steps; protein-only DCD every 5000 steps (10 ps); checkpoint every 500,000 steps (1 ns);
re-running the same command resumes from the checkpoint.   python unbiased.py closed|open SEED NSTEPS"""
import os, sys
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

state, seed, nsteps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
here = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(here, "..", "2026-11-22_ptp1b_system", state)
out = os.path.join(here, "unbiased", f"{state}_s{seed}")
os.makedirs(out, exist_ok=True)
system = mm.XmlSerializer.deserialize(open(os.path.join(d, "system.xml")).read())
pdb = app.PDBFile(os.path.join(d, "equil.pdb"))
integ = mm.LangevinMiddleIntegrator(310 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
integ.setRandomNumberSeed(seed)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
chk = os.path.join(out, "run.chk")
if os.path.exists(chk):
    ctx.loadCheckpoint(open(chk, "rb").read())
else:
    ctx.setState(mm.XmlSerializer.deserialize(open(os.path.join(d, "equil_state.xml")).read()))
    ctx.setStepCount(0)
    ctx.setVelocitiesToTemperature(310 * u.kelvin, seed)
idx = [a.index for a in pdb.topology.atoms() if a.residue.name not in ("HOH", "NA", "CL", "Na+", "Cl-")]
mod = app.Modeller(pdb.topology, pdb.positions)
mod.delete([a for a in mod.topology.atoms() if a.index not in set(idx)])
dcd_path = os.path.join(out, f"traj_{ctx.getStepCount():09d}.dcd")   # one file per (re)start: no append
dcd = app.DCDFile(open(dcd_path, "wb"), mod.topology, 0.002 * 5000, firstStep=ctx.getStepCount(), interval=5000)
nfree = 3 * system.getNumParticles() - system.getNumConstraints() - 3
log = open(os.path.join(out, "run.log"), "a")
while ctx.getStepCount() < nsteps:
    for _ in range(100):
        integ.step(5000)
        st = ctx.getState(getPositions=True)
        dcd.writeModel(st.getPositions(asNumpy=True)[idx], periodicBoxVectors=st.getPeriodicBoxVectors())
    st = ctx.getState(getEnergy=True)
    T = 2 * st.getKineticEnergy() / (nfree * u.MOLAR_GAS_CONSTANT_R)
    log.write(f"{ctx.getStepCount()} E_pot {st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole):.1f} "
              f"T {T.value_in_unit(u.kelvin):.1f}\n")
    log.flush()
    open(chk, "wb").write(ctx.createCheckpoint())
print(state, seed, "done", ctx.getStepCount())
