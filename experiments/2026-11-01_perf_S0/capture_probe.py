"""S0 capture / replay probe for the current candidates (docs/design_performance_repair_2026-11-01.md §5 R1/R2, §6 S0).

Correctness only, not a timing: on DHFR (openmmtools JAC, 23,558 atoms) each configuration is a path A TorchForce
(force group 1) built three times — CUDA mixed graphs on, CUDA mixed graphs off, CUDA double graphs off. The group-1
energy and forces are compared at the start frame P0 and at a frame P1 reached by 200 MD steps of the graphs-on
context (P1 is then set into all three), so a graph that replays a captured constant shows up as a P1 mismatch.
Then, per CV set, the frozen CUDA float32 module (forward + coordinate backward, as openmm-torch runs it) is profiled
once for scalar readbacks (aten::_local_scalar_dense) and CUDA kernel count; "before" variants where a before
source exists (cvset_before.py for position / coordination; the Jacobi branch forced for equal-weight RMSD/PATHMSD).

    PYTHONPATH=src python experiments/2026-11-01_perf_S0/capture_probe.py
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main():
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch

    from om_sampling.backends.torch.cvset import CVSet
    from om_sampling.backends.torch.rmsd import MSDBlock
    from om_sampling.cv.path import path_cv
    from om_sampling.cv.selection import resolve
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec

    logf = open(os.path.join(HERE, "capture_probe.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    topology = prm.topology
    make_system = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                           constraints=app.HBonds)
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    s0 = make_system()
    n_atoms = s0.getNumParticles()
    masses = np.array([s0.getParticleMass(i).value_in_unit(u.dalton) for i in range(n_atoms)])
    prot = [r for r in topology.residues() if any(x.name == "CA" for x in r.atoms())]
    ca = [x.index for r in prot for x in r.atoms() if x.name == "CA"]
    rng = np.random.default_rng(20261101)
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START host {os.uname().nodename}; GPU {torch.cuda.get_device_name(0)}; openmm {mm.__version__}; "
        f"torch {torch.__version__}; DHFR {n_atoms} atoms, {len(ca)} CA")

    ramp = np.linspace(1.0, 3.0, len(ca))
    frames = [pos[ca] + 0.02 * rng.normal(size=(len(ca), 3)) for _ in range(3)]
    harm = lambda names, at, k: [BiasSpec("b", "harmonic", tuple(names), {"kappa": [k] * len(names), "at": at})]
    configs = {
        "rmsd_eq": ([CVSpec("r", "rmsd", tuple(ca), True, {"type": "optimal", "reference": pos[ca]})],
                    harm(["r"], [0.1], 100.0)),
        "rmsd_neq": ([CVSpec("r", "rmsd", tuple(ca), True, {"type": "optimal", "reference": pos[ca],
                                                             "align": ramp, "displace": np.ones(len(ca))})],
                     harm(["r"], [0.1], 100.0)),
        "path3": (path_cv("p", tuple(ca), lam=50.0, frames=frames), harm(["ps", "pz"], [2.0, 0.01], 10.0)),
        "alpha_drmsd": ([CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"})],
                        harm(["a"], [5.0], 10.0)),
        "alpha_optimal": ([CVSpec("a", "alpharmsd", (), True, {"type": "optimal", "residues": "all"})],
                          harm(["a"], [5.0], 10.0)),
        "position": ([CVSpec(f"x{i}", "position", (ca[10 * i],), i % 2 == 0, {"component": "xyz"[i % 3]})
                      for i in range(6)], harm([f"x{i}" for i in range(6)], [1.0] * 6, 1.0)),
        "coord_uncut": ([CVSpec("c", "coordination", (tuple(ca[:30]), tuple(ca[30:60])), True, {"r0": 0.6})],
                        harm(["c"], [10.0], 1.0)),
    }

    def context(cvs, biases, graphs, precision):
        system = make_system()
        PathABias(cvs, biases, system, topology, cuda_graphs=graphs, force_group=1)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261101)
        ctx = mm.Context(system, integ, plat, {"Precision": precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        return ctx

    def group1(ctx, x):
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))

    def diff(a, b):
        fmax = max(np.abs(b[1]).max(), 1e-30)
        return {"dE": float(abs(a[0] - b[0])), "E": float(b[0]), "rel_dF": float(np.abs(a[1] - b[1]).max() / fmax),
                "Fmax": float(fmax)}

    before_mod = None
    spec = importlib.util.spec_from_file_location("om_sampling.backends.torch.perf_before",
                                                  os.path.join(ROOT, "experiments", "2026-11-01_perf_repair",
                                                               "cvset_before.py"))
    before_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = before_mod
    spec.loader.exec_module(before_mod)

    def profile(model):
        x = torch.tensor(pos, dtype=torch.float32, device="cuda", requires_grad=True)
        b = torch.tensor(box, dtype=torch.float32, device="cuda")
        for _ in range(5):
            torch.autograd.grad(model(x, b).sum(), x)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            torch.autograd.grad(model(x, b).sum(), x)
            torch.cuda.synchronize()
        ev = prof.events()
        return {"cuda_kernels": sum(e.device_type.name == "CUDA" for e in ev),
                "scalar_readbacks": sum(e.name == "aten::_local_scalar_dense" for e in ev)}

    def frozen(cls, cvs, force_jacobi=False):
        m = cls(cvs, masses, True)
        if force_jacobi:
            for sub in m.modules():
                if isinstance(sub, MSDBlock):
                    sub.any_neq = True   # al_eq_dis stays True: q = Jacobi q0, the pre-2026-10-31 equal-weight path
        return torch.jit.freeze(torch.jit.script(m.cuda()).eval())

    out = {}
    for name, (cvs, biases) in configs.items():
        t = time.time()
        row = {}
        g1, g0, dbl = (context(cvs, biases, True, "mixed"), context(cvs, biases, False, "mixed"),
                       context(cvs, biases, False, "double"))
        p0 = [group1(c, pos) for c in (g1, g0, dbl)]
        g1.setPositions(pos * u.nanometer)
        g1.setVelocitiesToTemperature(300 * u.kelvin, 20261101)
        mm.LocalEnergyMinimizer.minimize(g1, 10.0, 100)
        g1.getIntegrator().step(200)
        x1 = g1.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        p1 = [group1(c, x1) for c in (g1, g0, dbl)]
        row["P0_graph_vs_nograph"] = diff(p0[0], p0[1])
        row["P0_mixed_vs_double"] = diff(p0[1], p0[2])
        row["P1_graph_vs_nograph"] = diff(p1[0], p1[1])
        row["P1_mixed_vs_double"] = diff(p1[1], p1[2])
        row["P1_minus_P0_energy"] = float(p1[0][0] - p0[0][0])
        row["finite"] = bool(all(np.isfinite(r[1]).all() and np.isfinite(r[0]) for r in p0 + p1))
        del g1, g0, dbl
        resolved = resolve(cvs, topology, n_atoms)
        row["after"] = profile(frozen(CVSet, resolved))
        if name in ("position", "coord_uncut"):
            row["before"] = profile(frozen(before_mod.CVSet, resolved))
        if name in ("rmsd_eq", "path3"):
            row["before_jacobi"] = profile(frozen(CVSet, resolved, force_jacobi=True))
        out[name] = row
        log(f"{name} ({time.time() - t:.0f} s): {json.dumps(row)}")
    path = os.path.join(HERE, f"capture_probe_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump(out, open(path, "w"), indent=1)
    log(f"END -> {path}")


if __name__ == "__main__":
    main()
