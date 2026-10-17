"""Smoke 4: are the positions TorchForce receives (as a CustomCVForce CV) wrapped back into the box on CUDA?
Does a cross-molecule distance CV need minimum image?

Setup: ala2, CA (atom 8) and the water nearest to it. That water molecule is shifted by +Lx in the initial
coordinates (physically the same state under PBC) so the first CUDA molecule re-wrap is guaranteed to touch it.
CVs (all TorchForce, inside one CustomCVForce, PBC on so forward gets the box):
  dmic  min-image |CA-O|          (restrained: 0.5*k*(dmic-d0)^2, compared to native CustomBondForce with PBC)
  draw  raw |CA-O|, no min image
  sx/sy/sz  sum of all particle coordinates along x/y/z
Reference values from getState positions (CUDA returns unwrapped, continuous coordinates).
(sum_CV - sum_pos)/L != 0  <=>  TorchForce sees translated coordinates; the value counts net atom-image shifts.
Variants: NVT graphs on, NVT graphs off, NPT (MonteCarloBarostat) graphs on; control without the native bond.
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
KJ = u.kilojoule_per_mole
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop"))
inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
CA = 8
K = 1000.0


def mic_np(d, box):
    d = d - box[2] * np.floor(d[2] / box[2, 2] + 0.5)
    d = d - box[1] * np.floor(d[1] / box[1, 1] + 0.5)
    return d - box[0] * np.floor(d[0] / box[0, 0] + 0.5)


class DistMIC(torch.nn.Module):
    def __init__(self, i: int, j: int):
        super().__init__()
        self.i = i
        self.j = j

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        d = positions[self.j] - positions[self.i]
        d = d - boxvectors[2] * torch.floor(d[2] / boxvectors[2, 2] + 0.5)
        d = d - boxvectors[1] * torch.floor(d[1] / boxvectors[1, 1] + 0.5)
        d = d - boxvectors[0] * torch.floor(d[0] / boxvectors[0, 0] + 0.5)
        return torch.linalg.norm(d)


class DistRaw(torch.nn.Module):
    def __init__(self, i: int, j: int):
        super().__init__()
        self.i = i
        self.j = j

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        return torch.linalg.norm(positions[self.j] - positions[self.i])


class SumAxis(torch.nn.Module):
    def __init__(self, axis: int):
        super().__init__()
        self.axis = axis

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        return positions[:, self.axis].double().sum().to(positions.dtype)


def tf(mod, graphs):
    f = TorchForce(torch.jit.script(mod))
    f.setUsesPeriodicBoundaryConditions(True)
    if graphs:
        f.setProperty("useCUDAGraphs", "true")
    return f


box0 = np.array([[v.x, v.y, v.z] for v in inpcrd.boxVectors.value_in_unit(u.nanometer)])
pos0 = np.array(inpcrd.positions.value_in_unit(u.nanometer))
waters = [r for r in prmtop.topology.residues() if r.name in ("HOH", "WAT")]
best = min(waters, key=lambda r: np.linalg.norm(mic_np(pos0[[a.index for a in r.atoms() if a.element.symbol == "O"][0]] - pos0[CA], box0)))
W = [a.index for a in best.atoms()]
O = [a.index for a in best.atoms() if a.element.symbol == "O"][0]
pos0[W] += box0[0]  # same physical state; forces a re-wrap of this molecule
D0 = float(np.linalg.norm(mic_np(pos0[O] - pos0[CA], box0)))
log(f"box diag = {np.diag(box0)}; water res {best.index} atoms {W}, O={O}; d0(mic)={D0:.5f} raw={np.linalg.norm(pos0[O] - pos0[CA]):.5f}; "
    f"initial min/max coord = {pos0.min(0)} / {pos0.max(0)}")


def run(label, graphs=True, npt=False, native=True, nsteps=3000, chunk=100):
    log(f"== {label}")
    try:
        s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        cvf = mm.CustomCVForce(f"0.5*{K}*(dmic-{D0})^2 + 0*(draw+sx+sy+sz)")
        cvf.addCollectiveVariable("dmic", tf(DistMIC(CA, O), graphs))
        cvf.addCollectiveVariable("draw", tf(DistRaw(CA, O), graphs))
        for ax, nm in enumerate(("sx", "sy", "sz")):
            cvf.addCollectiveVariable(nm, tf(SumAxis(ax), graphs))
        cvf.setForceGroup(3); s.addForce(cvf)
        nat = mm.CustomBondForce(f"0.5*{K}*(r-{D0})^2"); nat.addBond(CA, O, []); nat.setUsesPeriodicBoundaryConditions(True)
        nat.setForceGroup(4)
        if native:  # NOTE: a CustomBondForce bond CA-O makes solute+water ONE molecule for CUDA re-wrapping
            s.addForce(nat)
        if npt:
            s.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*inpcrd.boxVectors); ctx.setPositions(pos0 * u.nanometer)
        worst = {"dmic": 0.0, "E": 0.0}
        nshift_seen = set()
        for k in range(nsteps // chunk + 1):
            if k:
                integ.step(chunk)
            cv = dict(zip(("dmic", "draw", "sx", "sy", "sz"), cvf.getCollectiveVariableValues(ctx)))
            st = ctx.getState(getPositions=True)
            p = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            bx = np.array(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
            dm = float(np.linalg.norm(mic_np(p[O] - p[CA], bx)))
            dr = float(np.linalg.norm(p[O] - p[CA]))
            sh = [(cv[n] - p[:, a].sum()) / bx[a, a] for a, n in enumerate(("sx", "sy", "sz"))]
            e3 = ctx.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(KJ)
            e4 = ctx.getState(getEnergy=True, groups={4}).getPotentialEnergy().value_in_unit(KJ) if native else e3
            worst["dmic"] = max(worst["dmic"], abs(cv["dmic"] - dm)); worst["E"] = max(worst["E"], abs(e3 - e4))
            nshift_seen.add(tuple(round(x) for x in sh))
            if k % 5 == 0 or k == 1:
                log(f"  step {k * chunk:5d}: dmic CV={cv['dmic']:.6f} pos={dm:.6f} | draw CV={cv['draw']:.5f} pos={dr:.5f} | "
                    f"(sum_CV-sum_pos)/L = {sh[0]:+.3f} {sh[1]:+.3f} {sh[2]:+.3f} | E_cv-E_nat={e3 - e4:+.2e} (E={e4:.4f}) | Lx={bx[0, 0]:.5f}")
        log(f"  max|dmic CV-pos| = {worst['dmic']:.2e} nm; max|E_cv-E_nat| = {worst['E']:.2e} kJ/mol; "
            f"distinct rounded image-shift vectors seen = {sorted(nshift_seen)}")
        del ctx
    except Exception as e:
        log(f"  FAILED: {type(e).__name__}: {e}")


run("NVT, graphs on")
run("NVT, graphs off", graphs=False)
run("NPT MonteCarloBarostat(1 bar, every 25), graphs on", npt=True)
run("NVT, graphs on, WITHOUT native CA-O CustomBondForce (control: CA and water are separate molecules)", native=False, nsteps=500)
log("END")
