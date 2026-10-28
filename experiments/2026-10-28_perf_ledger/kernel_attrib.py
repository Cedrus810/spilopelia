"""Which ops of the path A module launch the ~182 extra CUDA kernels per step (nsys, RESULTS.md)? Replays what the
TorchForce does per force evaluation, as far as it is visible from Python: the frozen scripted module (openmm-torch
freezes it), float32 positions (mixed precision) with requires_grad, forward, backward of the energy. Counts CUDA
kernels per op with torch.profiler (each op's own kernels; backward ops appear as autograd::engine::evaluate_function).
The plugin's own copies / casts around the call are not in this replay (they are in the nsys counts).

    PYTHONPATH=src python experiments/2026-10-28_perf_ledger/kernel_attrib.py [--system dhfr] [--config pp]
"""
import argparse
import collections
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--config", default="pp", choices=["pp", "coord", "alpha"])
    a = ap.parse_args()
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch
    from torch.profiler import ProfilerActivity, profile

    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    top = prm.topology
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    prot = [r for r in top.residues() if any(x.name == "CA" for x in r.atoms())]
    ca = [x.index for r in prot for x in r.atoms() if x.name == "CA"]
    mid = prot[len(prot) // 2].index
    if a.config == "pp":
        cvs = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
        biases = [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": [200.0, 150.0], "at": [-1.2, 2.9]})]
    elif a.config == "coord":
        cvs = [CVSpec("coord", "coordination", (tuple(ca[:30]), tuple(ca[30:60])), True, {"r0": 0.6, "nn": 6})]
        biases = [BiasSpec("b", "harmonic", ("coord",), {"kappa": [1.0], "at": [10.0]})]
    else:
        cvs = [CVSpec("alpha", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"})]
        biases = [BiasSpec("b", "harmonic", ("alpha",), {"kappa": [10.0], "at": [5.0]})]
    pa = PathABias(cvs, biases, system, top, add_to_system=False)
    dev = torch.device("cuda")
    mod = torch.jit.freeze(pa.module.to(dev).eval())
    x = torch.tensor(pos, dtype=torch.float32, device=dev, requires_grad=True)
    b = torch.tensor(box, dtype=torch.float32, device=dev)
    params = [torch.tensor([pa.initial_parameters[g]], dtype=torch.float32, device=dev) for g in pa.param_names]

    def call():
        e = mod(x, b, *params) if pa.use_pbc else mod(x, *params)
        (g,) = torch.autograd.grad(e, x)
        return e, g

    def fwd():
        with torch.no_grad():
            return mod(x, b, *params) if pa.use_pbc else mod(x, *params)

    for _ in range(10):
        call()
        fwd()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as pf:
        for _ in range(a.calls):
            fwd()
        torch.cuda.synchronize()
    nf = sum(1 for ev in pf.events() if ev.device_type.name == "CUDA")
    print(f"forward only (no_grad): {nf / a.calls:.1f} CUDA kernels/memcpys per call")
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(a.calls):
            call()
        torch.cuda.synchronize()
    per_op = collections.Counter()
    per_kernel = collections.Counter()
    total = 0
    for ev in prof.events():
        if ev.device_type.name == "CPU" and ev.kernels:
            per_op[ev.name] += len(ev.kernels)
            for k in ev.kernels:
                per_kernel[k.name.split("<")[0][:70]] += 1
            total += len(ev.kernels)
    print(f"DHFR path A, config {a.config}: {total / a.calls:.1f} CUDA kernels per force evaluation "
          f"(forward + autograd backward; plugin copies not included)")
    print("per op (kernels per call):")
    for name, n in per_op.most_common(40):
        print(f"  {n / a.calls:5.1f}  {name}")
    print("per kernel name (per call):")
    for name, n in per_kernel.most_common(15):
        print(f"  {n / a.calls:5.1f}  {name}")


if __name__ == "__main__":
    main()
