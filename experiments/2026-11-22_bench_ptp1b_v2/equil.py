"""PTP1B short equilibration (PLAN.md #3): NVT 310 K, LangevinMiddle 1/ps, 2 fs, 500,000 steps (1 ns) from the
minimized start; energy / temperature every 50,000 steps -> equil.log; equil.pdb + equil.chk + equil_state.xml.
Resumes from equil.chk (step count inside) when present.    python equil.py closed|open"""
import os
import sys

import openmm as mm
import openmm.app as app
import openmm.unit as u

state = sys.argv[1]
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026-11-22_ptp1b_system", state)
system = mm.XmlSerializer.deserialize(open(os.path.join(d, "system.xml")).read())
pdb = app.PDBFile(os.path.join(d, "start.pdb"))
integ = mm.LangevinMiddleIntegrator(310 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
integ.setRandomNumberSeed(20261122 + (state == "open"))
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
chk = os.path.join(d, "equil.chk")
if os.path.exists(chk):
    ctx.loadCheckpoint(open(chk, "rb").read())
else:
    ctx.setPeriodicBoxVectors(*pdb.topology.getPeriodicBoxVectors())
    ctx.setPositions(pdb.positions)
    ctx.setVelocitiesToTemperature(310 * u.kelvin, 20261122)
nfree = 3 * system.getNumParticles() - system.getNumConstraints() - 3
with open(os.path.join(d, "equil.log"), "a") as log:
    while ctx.getStepCount() < 500_000:
        integ.step(50_000)
        st = ctx.getState(getEnergy=True)
        T = 2 * st.getKineticEnergy() / (nfree * u.MOLAR_GAS_CONSTANT_R)
        log.write(f"{ctx.getStepCount()} E_pot {st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole):.1f} "
                  f"T {T.value_in_unit(u.kelvin):.1f}\n")
        log.flush()
        open(chk, "wb").write(ctx.createCheckpoint())
st = ctx.getState(getPositions=True, enforcePeriodicBox=True)
app.PDBFile.writeFile(pdb.topology, st.getPositions(), open(os.path.join(d, "equil.pdb"), "w"), keepIds=True)
open(os.path.join(d, "equil_state.xml"), "w").write(mm.XmlSerializer.serialize(ctx.getState(getPositions=True,
                                                                                          getVelocities=True)))
print(state, "done", ctx.getStepCount())
