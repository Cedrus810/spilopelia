"""Diagnose B: why does a zero-energy TorchForce change a DeterministicForces trajectory?
Controls: (a) two identical plain contexts; (b) plain vs zero TorchForce, divergence vs step count;
(c) plain vs a zero native CustomExternalForce("0"); (d) plain vs zero TorchForce, velocities compared at step 0."""
import os, time
T0 = time.time()
def log(m): print(f"[{time.strftime('%H:%M:%S')} +{time.time()-T0:6.1f}s] {m}", flush=True)
import numpy as np, openmm as mm, openmm.app as app, openmm.unit as u, torch
from openmmtorch import TorchForce
DATA = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop")); inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
pos0 = np.load("../2026-10-15_G0/frames.npy")[0]
class Zero(torch.nn.Module):
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return 0.0 * positions.sum()
def mk(extra):
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9*u.nanometer, constraints=app.HBonds)
    if extra == "torch": s.addForce(TorchForce(torch.jit.script(Zero())))
    if extra == "native0": f = mm.CustomExternalForce("0"); f.addParticle(0, []); s.addForce(f)
    i = mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, 0.002*u.picoseconds); i.setRandomNumberSeed(20261015)
    c = mm.Context(s, i, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
    c.setPeriodicBoxVectors(*inpcrd.boxVectors); c.setPositions(pos0*u.nanometer); c.setVelocitiesToTemperature(300*u.kelvin, 3)
    return c, i
def st(c):
    s = c.getState(getPositions=True, getVelocities=True, getForces=True)
    return s.getPositions(asNumpy=True)._value, s.getVelocities(asNumpy=True)._value, s.getForces(asNumpy=True)._value
for label, a, b in [("plain vs plain", "", ""), ("plain vs zero TorchForce", "", "torch"), ("plain vs zero CustomExternalForce", "", "native0")]:
    (ca, ia), (cb, ib) = mk(a), mk(b)
    pa, va, fa = st(ca); pb, vb, fb = st(cb)
    out = [f"t=0 dpos {np.abs(pa-pb).max():.1e} dvel {np.abs(va-vb).max():.1e} dF {np.abs(fa-fb).max():.1e}"]
    done = 0
    for n in (1, 9, 90, 400):
        ia.step(n); ib.step(n); done += n
        pa, va, fa = st(ca); pb, vb, fb = st(cb)
        out.append(f"step {done}: dpos {np.abs(pa-pb).max():.1e}")
    log(f"{label:36s} " + " | ".join(out))
    del ca, cb
