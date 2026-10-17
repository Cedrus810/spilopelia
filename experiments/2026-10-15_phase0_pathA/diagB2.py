"""Diagnose B (2): does an extra setPositions(same coordinates) / getState(forces) after setVelocitiesToTemperature change a
DeterministicForces trajectory? (plain contexts only, no TorchForce)"""
import os, time
T0 = time.time()
def log(m): print(f"[{time.strftime('%H:%M:%S')} +{time.time()-T0:6.1f}s] {m}", flush=True)
import numpy as np, openmm as mm, openmm.app as app, openmm.unit as u
DATA = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop")); inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
pos0 = np.load("../2026-10-15_G0/frames.npy")[0]
def mk():
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9*u.nanometer, constraints=app.HBonds)
    i = mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, 0.002*u.picoseconds); i.setRandomNumberSeed(20261015)
    c = mm.Context(s, i, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
    c.setPeriodicBoxVectors(*inpcrd.boxVectors); c.setPositions(pos0*u.nanometer); c.setVelocitiesToTemperature(300*u.kelvin, 3)
    return c, i
P = lambda c: c.getState(getPositions=True).getPositions(asNumpy=True)._value
for label, extra in [("extra getState(forces) only", "getstate"), ("extra setPositions(same) only", "setpos"), ("both (as in pathA B)", "both")]:
    (ca, ia), (cb, ib) = mk(), mk()
    if extra in ("getstate", "both"): cb.getState(getEnergy=True, getForces=True)
    if extra in ("setpos", "both"): cb.setPositions(pos0*u.nanometer)
    out, done = [], 0
    for n in (1, 9, 90, 400):
        ia.step(n); ib.step(n); done += n
        out.append(f"step {done}: dpos {np.abs(P(ca)-P(cb)).max():.1e}")
    log(f"{label:32s} " + " | ".join(out)); del ca, cb
