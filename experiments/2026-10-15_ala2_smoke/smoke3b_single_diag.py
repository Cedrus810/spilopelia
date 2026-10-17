"""Smoke 3b: why does the single-dummy variant (lam = x of one dummy via CustomExternalForce in CustomCVForce) NaN?
Discriminating variants, each: NVT, kappa=500, 1000 steps in chunks of 100; per chunk report
  lam(CV) vs lam(positions), s(CV), finite?
  A  CUDA, CustomExternalForce("x"), TorchForce graphs on        (= failing case)
  B  CUDA, CustomExternalForce("x"), TorchForce graphs off
  C  CUDA, CustomCompoundBondForce(1, "x1") instead of CustomExternalForce
  D  CUDA, CustomExternalForce("x") but s from native CustomTorsionForce(theta) — no TorchForce
  E  Reference platform, same as B (slow; 200 steps)
  F  CUDA, as A but without CMMotionRemover
"""
import math
import os
import time

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


log("START")
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import torch
from openmmtorch import TorchForce

DATA = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop"))
inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
PHI = [4, 6, 8, 14]
TWO_PI = 2 * math.pi


@torch.jit.script
def dihedral(p: torch.Tensor) -> torch.Tensor:
    b0 = p[1] - p[0]
    b1 = p[2] - p[1]
    b2 = p[3] - p[2]
    c12 = torch.linalg.cross(b1, b2)
    return torch.atan2(torch.linalg.norm(b1) * torch.dot(b0, c12), torch.dot(torch.linalg.cross(b0, b1), c12))


class TorsionCV(torch.nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return dihedral(positions.index_select(0, self.idx))


def run(label, platform="CUDA", lam_kind="external", s_kind="torch", graphs=True, cmm=True, nsteps=1000, chunk=100):
    log(f"== {label}")
    try:
        s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds,
                                removeCMMotion=cmm)
        nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
        d = s.addParticle(50.0)
        nb.addParticle(0.0, 0.1, 0.0)
        yz = mm.CustomExternalForce("0.5*100*((y-1.5)^2+(z-1.5)^2)"); yz.addParticle(d, []); yz.setForceGroup(6); s.addForce(yz)
        if s_kind == "torch":
            sf = TorchForce(torch.jit.script(TorsionCV(PHI)))
            if graphs:
                sf.setProperty("useCUDAGraphs", "true")
        else:
            sf = mm.CustomTorsionForce("theta"); sf.addTorsion(*PHI, [])
        if lam_kind == "external":
            lf = mm.CustomExternalForce("x"); lf.addParticle(d, [])
        else:
            lf = mm.CustomCompoundBondForce(1, "x1"); lf.addBond([d], [])
        cvf = mm.CustomCVForce(f"0.5*500*dd^2; dd = ds - {TWO_PI}*floor((ds+{math.pi})/{TWO_PI}); ds = s - lam")
        cvf.addCollectiveVariable("s", sf); cvf.addCollectiveVariable("lam", lf); cvf.setForceGroup(3); s.addForce(cvf)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        props = {"Precision": "mixed"} if platform == "CUDA" else {}
        ctx = mm.Context(s, integ, mm.Platform.getPlatformByName(platform), props)
        pos = list(inpcrd.positions.value_in_unit(u.nanometer)) + [mm.Vec3(-1.2, 1.5, 1.5)]
        ctx.setPositions(pos * u.nanometer); ctx.setPeriodicBoxVectors(*inpcrd.boxVectors)
        sv, lv = cvf.getCollectiveVariableValues(ctx)
        log(f"  t=0: s={sv:.5f} lam(CV)={lv:.5f} lam(pos)={-1.2:.5f}")
        for k in range(nsteps // chunk):
            integ.step(chunk)
            sv, lv = cvf.getCollectiveVariableValues(ctx)
            st = ctx.getState(getPositions=True, getEnergy=True)
            xp = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)[d, 0]
            pe = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            log(f"  step {(k + 1) * chunk:5d}: s={sv:9.5f} lam(CV)={lv:9.5f} lam(pos)={xp:9.5f} PE={pe:.2f}")
            if not np.isfinite(pe):
                log("  -> NaN"); break
        del ctx
    except Exception as e:
        log(f"  FAILED: {type(e).__name__}: {e}")


run("A  CUDA, CustomExternalForce, TorchForce graphs on")
run("B  CUDA, CustomExternalForce, TorchForce graphs off", graphs=False)
run("C  CUDA, CustomCompoundBondForce(1,'x1'), TorchForce graphs on", lam_kind="compound")
run("D  CUDA, CustomExternalForce, s = native CustomTorsionForce", s_kind="native")
run("F  CUDA, CustomExternalForce, graphs on, no CMMotionRemover", cmm=False)
run("E  Reference, CustomExternalForce, TorchForce (CPU)", platform="Reference", graphs=False, nsteps=200, chunk=50)
log("END")
