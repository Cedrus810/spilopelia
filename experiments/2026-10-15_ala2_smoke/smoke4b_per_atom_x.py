"""Smoke 4b: per-atom view. TorchForce CVs return the raw x of single atoms (CA, the hand-shifted water O, and the
first 6 water O). Compare with getState positions (unwrapped) and getState(enforcePeriodicBox=True).
Question: which molecules does CUDA translate, when, and does the hand-shifted (outside-box) water get translated?"""
import os, time
T0 = time.time()
def log(m): print(f"[{time.strftime('%H:%M:%S')} +{time.time()-T0:7.1f}s] {m}", flush=True)
log("START")
import numpy as np, openmm as mm, openmm.app as app, openmm.unit as u, torch
from openmmtorch import TorchForce
DATA = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop"))
inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
class X(torch.nn.Module):
    def __init__(self, i: int):
        super().__init__(); self.i = i
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        return positions[self.i, 0]
box0 = np.array([[v.x, v.y, v.z] for v in inpcrd.boxVectors.value_in_unit(u.nanometer)])
pos0 = np.array(inpcrd.positions.value_in_unit(u.nanometer))
W = [1408, 1409, 1410]; pos0[W] += box0[0]   # same hand shift as smoke 4
wO = [a.index for r in prmtop.topology.residues() if r.name in ("HOH", "WAT") for a in r.atoms() if a.element.symbol == "O"]
IDX = [8, 1408] + wO[:6]
log(f"tracked atoms {IDX}; Lx={box0[0,0]:.5f}")
def run(label, in_cv, graphs, nsteps=2000, chunk=50):
    log(f"== {label}")
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9*u.nanometer, constraints=app.HBonds)
    tfs = []
    for i in IDX:
        f = TorchForce(torch.jit.script(X(i))); f.setUsesPeriodicBoundaryConditions(True)
        if graphs: f.setProperty("useCUDAGraphs", "true")
        tfs.append(f)
    if in_cv:
        cvf = mm.CustomCVForce("0*(" + "+".join(f"c{k}" for k in range(len(IDX))) + ")")
        for k, f in enumerate(tfs): cvf.addCollectiveVariable(f"c{k}", f)
        s.addForce(cvf)
        read = lambda ctx: list(cvf.getCollectiveVariableValues(ctx))
    else:  # path A: TorchForce alone, energy = x (adds a constant -1 kJ/mol/nm force on each tracked atom; harmless for a 4 ps smoke)
        for k, f in enumerate(tfs): f.setForceGroup(10 + k); s.addForce(f)
        read = lambda ctx: [ctx.getState(getEnergy=True, groups={10 + k}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) for k in range(len(IDX))]
    integ = mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, 0.002*u.picoseconds)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*inpcrd.boxVectors); ctx.setPositions(pos0*u.nanometer)
    prev = None
    for k in range(nsteps // chunk + 1):
        if k: integ.step(chunk)
        tv = np.array(read(ctx))
        p = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)[IDX, 0]
        pw = ctx.getState(getPositions=True, enforcePeriodicBox=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)[IDX, 0]
        n_unwr = np.round((tv - p) / box0[0, 0]).astype(int); n_wr = np.round((tv - pw) / box0[0, 0]).astype(int)
        cur = (tuple(n_unwr), tuple(n_wr))
        if cur != prev or k == nsteps // chunk:
            log(f"  step {k*chunk:5d}: (torch-unwrapped)/Lx = {list(n_unwr)}  (torch-enforcePBC)/Lx = {list(n_wr)}  "
                f"resid = {np.max(np.abs(tv - p - n_unwr*box0[0,0])):.1e}  torch x = {np.round(tv,3).tolist()}")
            prev = cur
    del ctx
run("CustomCVForce(TorchForce), graphs on", True, True)
run("TorchForce alone (path A), graphs on", False, True)
log("END")
