"""Smoke 2: path B with useCUDAGraphs on the inner TorchForce(s); 1D phi and 2D phi/psi.

Correctness = table energy vs native CustomTorsionForce before/after a commit.
Timing on ala2/2080 Ti is fixed-overhead only, not a perf conclusion.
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
PHI, PSI = [4, 6, 8, 14], [6, 8, 14, 16]  # verified in smoke.log
A, S0 = 10.0, -1.2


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


def cv_force(idx, graphs):
    f = TorchForce(torch.jit.script(TorsionCV(idx)))
    if graphs:
        f.setProperty("useCUDAGraphs", "true")
    return f


X = np.linspace(-math.pi, math.pi, 121)


def grid1(s0):
    v = A * (1 - np.cos(X - s0)); v[-1] = v[0]
    return v


def grid2(s0, t0):
    # Continuous2DFunction: values[i + nx*j], x = phi (i), y = psi (j)
    g = A * (1 - np.cos(X[:, None] - s0)) + A * (1 - np.cos(X[None, :] - t0))
    g[-1, :] = g[0, :]; g[:, -1] = g[:, 0]
    return g.flatten(order="F")


def native(idx_list, s0s, group):
    out = []
    for idx, s0 in zip(idx_list, s0s):
        f = mm.CustomTorsionForce("A*(1-cos(theta-theta0))")
        f.addGlobalParameter("A", A); f.addPerTorsionParameter("theta0")
        f.addTorsion(*idx, [s0]); f.setForceGroup(group)
        out.append(f)
    return out


def build(dim, graphs, with_native):
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    if dim == 1:
        c = mm.CustomCVForce("table(phi)")
        c.addCollectiveVariable("phi", cv_force(PHI, graphs))
        tab = mm.Continuous1DFunction(grid1(S0).tolist(), -math.pi, math.pi, True)
    else:
        c = mm.CustomCVForce("table(phi, psi)")
        c.addCollectiveVariable("phi", cv_force(PHI, graphs))
        c.addCollectiveVariable("psi", cv_force(PSI, graphs))
        tab = mm.Continuous2DFunction(len(X), len(X), grid2(S0, S0).tolist(), -math.pi, math.pi, -math.pi, math.pi, True)
    c.addTabulatedFunction("table", tab)
    c.setForceGroup(3)
    s.addForce(c)
    nat = []
    if with_native:
        nat = native([PHI] if dim == 1 else [PHI, PSI], [S0] * dim, 4)
        for f in nat:
            s.addForce(f)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(inpcrd.positions); ctx.setPeriodicBoxVectors(*inpcrd.boxVectors)
    return ctx, integ, c, tab, nat


def E(ctx, g):
    return ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(KJ)


# ---------------- correctness with graphs on
for dim in (1, 2):
    log(f"== correctness: path B {dim}D, inner TorchForce useCUDAGraphs=true")
    try:
        ctx, integ, c, tab, nat = build(dim, True, True)
        integ.step(500)
        log(f"  500 steps OK; CVs = {list(c.getCollectiveVariableValues(ctx))}")
        log(f"  E table = {E(ctx, 3):.8f}  E native = {E(ctx, 4):.8f}")
        new = 0.5
        if dim == 1:
            tab.setFunctionParameters(grid1(new).tolist(), -math.pi, math.pi)
        else:
            tab.setFunctionParameters(len(X), len(X), grid2(new, new).tolist(), -math.pi, math.pi, -math.pi, math.pi)
        t = time.time(); c.updateParametersInContext(ctx); t_upd = 1e3 * (time.time() - t)
        for k, f in enumerate(nat):
            f.setTorsionParameters(0, *([PHI, PSI][k]), [new]); f.updateParametersInContext(ctx)
        log(f"  commit (updateParametersInContext {t_upd:.2f} ms): E table = {E(ctx, 3):.8f}  E native = {E(ctx, 4):.8f}")
        integ.step(200)
        log(f"  200 steps after commit: E table = {E(ctx, 3):.8f}  E native = {E(ctx, 4):.8f}")
        del ctx
    except Exception as e:
        log(f"  FAILED: {type(e).__name__}: {e}")

# ---------------- fixed-overhead timing (ala2: not meaningful as perf)
log("== fixed overhead, ms/step (ala2 / 2080 Ti; overhead only)")
for dim in (1, 2):
    for graphs in (False, True):
        try:
            ctx, integ, *_ = build(dim, graphs, False)
            integ.step(300); ctx.getState(getEnergy=True)
            n = 3000; t = time.time(); integ.step(n); ctx.getState(getEnergy=True); dt = time.time() - t
            log(f"  path B {dim}D graphs={graphs!s:<5}  {1e3 * dt / n:7.4f} ms/step")
            del ctx
        except Exception as e:
            log(f"  path B {dim}D graphs={graphs} FAILED: {type(e).__name__}: {e}")
log("END")
