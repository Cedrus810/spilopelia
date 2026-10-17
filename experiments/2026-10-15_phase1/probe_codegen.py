"""Probe: (1) a TorchScript wrapper class generated at runtime (exec + linecache) scripts and runs inside TorchForce;
(2) shape/dtype of global parameters as passed to forward, per precision."""
import linecache, time
T0 = time.time()
def log(m): print(f"[{time.strftime('%H:%M:%S')} +{time.time()-T0:6.1f}s] {m}", flush=True)
log("START")
import numpy as np, openmm as mm, openmm.unit as u, torch
from openmmtorch import TorchForce

class Inner(torch.nn.Module):
    def forward(self, positions: torch.Tensor, box: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return params[0] * (positions[0] - positions[1]).pow(2).sum() + params[1] * box[0, 0]

SRC = '''
class Wrap(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        params = torch.stack([a.reshape(()), b.reshape(())]).to(positions.dtype)
        return self.inner(positions, boxvectors, params)
'''
fn = "<om_sampling-generated-probe>"
linecache.cache[fn] = (len(SRC), None, SRC.splitlines(True), fn)
ns = {"torch": torch, "__name__": "om_sampling_generated"}
exec(compile(SRC, fn, "exec"), ns)
m = torch.jit.script(ns["Wrap"](Inner()))
log("scripted generated wrapper OK")
print(m.code)

class Shape(torch.nn.Module):
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # encode shape/dtype into the energy: dim*100 + (dtype is float64)*10 + numel
        return 0.0 * positions.sum() + float(a.dim() * 100 + int(a.dtype == torch.float64) * 10 + a.numel())

for prec in ("mixed", "double"):
    for mod, tag in ((m, "generated"), (torch.jit.script(Shape()), "shape-probe")):
        s = mm.System(); [s.addParticle(1.0) for _ in range(2)]
        s.setDefaultPeriodicBoxVectors(mm.Vec3(3,0,0), mm.Vec3(0,3,0), mm.Vec3(0,0,3))
        f = TorchForce(mod); f.setUsesPeriodicBoundaryConditions(True)
        f.addGlobalParameter("a", 2.0); f.addGlobalParameter("b", 0.5); f.setProperty("useCUDAGraphs", "true"); s.addForce(f)
        c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
        c.setPositions([mm.Vec3(0,0,0), mm.Vec3(0.3,0.4,0)] * u.nanometer)
        e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        if tag == "generated":
            c.setParameter("a", 3.0); e2 = c.getState(getEnergy=True).getPotentialEnergy()._value
            log(f"{prec} generated: E={e} (expect {2*0.25+0.5*3}); after a=3: {e2} (expect {3*0.25+0.5*3})")
        else:
            log(f"{prec} param encoding = {e} (dim*100 + is_f64*10 + numel)")
log("END")
