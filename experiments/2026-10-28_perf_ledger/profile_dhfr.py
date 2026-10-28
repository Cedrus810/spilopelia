"""nsys target: where do the ~0.32 ms/step of path A (graphs on) go? (RESULTS.md, reading 1). DHFR (JAC), mixed, CUDA.
Configurations as in ledger_protein.py: base, nativeA_pp, torchA_pp_g1, torchA_pp_g0. Each one runs --steps steps
inside an NVTX range named after it (after a warmup outside any range), so `nsys stats --filter-nvtx` gives per-
configuration CUDA API calls, synchronizations, memcpy bytes and kernels.

    nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node -o OUT python profile_dhfr.py
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src")]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=500)
    a = ap.parse_args()
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch

    from om_sampling.cv.selection import resolve
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    top = prm.topology
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    n = top.getNumAtoms()
    s0 = make()
    masses = np.array([s0.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)])
    prot = [r for r in top.residues() if any(x.name == "CA" for x in r.atoms())]
    mid = prot[len(prot) // 2].index
    pp = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
    bias = [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": [200.0, 150.0], "at": [-1.2, 2.9]})]
    plat = mm.Platform.getPlatformByName("CUDA")

    def build(name):
        system = make()
        if name == "nativeA_pp":
            system.addForce(native_force(resolve(pp, top, n), bias, masses))
        elif name.startswith("torchA_pp"):
            PathABias(pp, bias, system, top, cuda_graphs=name.endswith("g1"))
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
        ctx.setPositions(crd.positions)
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 1)
        integ.step(a.warmup)
        ctx.getState(getVelocities=True)
        return ctx

    names = ["base", "nativeA_pp", "torchA_pp_g1", "torchA_pp_g0"]
    ctxs = {nm: build(nm) for nm in names}
    for nm in names:
        ctx = ctxs[nm]
        ctx.getState(getVelocities=True)
        torch.cuda.nvtx.range_push(nm)
        t = time.perf_counter()
        ctx.getIntegrator().step(a.steps)
        ctx.getState(getVelocities=True)
        dt = time.perf_counter() - t
        torch.cuda.nvtx.range_pop()
        print(f"{nm}: {1e3 * dt / a.steps:.4f} ms/step under nsys", flush=True)


if __name__ == "__main__":
    main()
