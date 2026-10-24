"""S0: can a 4x4 symmetric eigen-decomposition (torch.linalg.eigh) run inside a TorchForce on CUDA with CUDA Graphs?
eigh on CUDA checks LAPACK/cuSOLVER info (a possible host sync, illegal during graph capture). Cases: graphs off / on,
mixed precision; 200 steps of a 30-atom toy system with an 'energy' = lowest eigenvalue of a 4x4 matrix built from the
positions (the RMSD quaternion matrix shape). Prints whether the Context runs and the ms/step (2080 Ti, not a perf
number)."""
import sys, time
import numpy as np, openmm as mm, torch
from openmmtorch import TorchForce

class M(torch.nn.Module):
    def __init__(self, ref):
        super().__init__()
        self.register_buffer("ref", ref)
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        x = positions[:30] - positions[:30].mean(0)
        r = x.t() @ self.ref.to(x.dtype)
        m = torch.zeros((4, 4), dtype=x.dtype, device=x.device)
        m[0, 0] = -r[0, 0] - r[1, 1] - r[2, 2]; m[1, 1] = -r[0, 0] + r[1, 1] + r[2, 2]
        m[2, 2] = r[0, 0] - r[1, 1] + r[2, 2]; m[3, 3] = r[0, 0] + r[1, 1] - r[2, 2]
        m[0, 1] = r[2, 1] - r[1, 2]; m[0, 2] = r[0, 2] - r[2, 0]; m[0, 3] = r[1, 0] - r[0, 1]
        m[1, 2] = -r[0, 1] - r[1, 0]; m[1, 3] = -r[0, 2] - r[2, 0]; m[2, 3] = -r[1, 2] - r[2, 1]
        m = m + m.triu(1).t()
        w, v = torch.linalg.eigh(m)
        return w[0] * 1e-3 + v[0, 0] * 0.0

rng = np.random.default_rng(0)
ref = torch.tensor(rng.normal(0, 0.5, (30, 3)), dtype=torch.float64)
ref = ref - ref.mean(0)
mod = torch.jit.script(M(ref))
for graphs in ("false", "true"):
    system = mm.System()
    for _ in range(30): system.addParticle(12.0)
    f = TorchForce(mod); f.setProperty("useCUDAGraphs", graphs)
    system.addForce(f)
    hb = mm.HarmonicBondForce()
    for i in range(29): hb.addBond(i, i + 1, 0.15, 1000.0)
    system.addForce(hb)
    ctx = mm.Context(system, mm.LangevinMiddleIntegrator(300, 1, 0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions((ref.numpy() + rng.normal(0, 0.05, (30, 3))).tolist())
    try:
        ctx.getIntegrator().step(20)
        t = time.time(); ctx.getIntegrator().step(200); ctx.getState(getEnergy=True); dt = (time.time() - t) / 200
        print(f"graphs={graphs}: ran, {dt*1e3:.3f} ms/step, E={ctx.getState(getEnergy=True).getPotentialEnergy()}", flush=True)
    except Exception as e:
        print(f"graphs={graphs}: FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
