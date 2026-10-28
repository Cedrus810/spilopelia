"""Phase 0 performance ledger (OpenMM_ES_Plan_v0.3.md §10 Phase 0, §12): end-to-end ms/step on one system for
T_base / T_native / T_torchA / T_torchB, CUDA Graphs on / off, plus a 7-CV set (CV count).

System: ala2 explicit solvent (openmmtools data; PME 0.9 nm, HBonds, LangevinMiddle 300 K / 1 ps^-1 / 2 fs), CUDA,
precision from --precision. All contexts live side by side on the GPU; every round runs every configuration once in
a shuffled order (alternation against machine drift, §12), each for --steps steps after --warmup steps (graph capture,
TorchScript optimization). One measurement = wall time of integrator.step(N) bracketed by getState(getVelocities)
(forces completion; the same small download for every configuration). The ledger reports per configuration the median
ms/step and, paired per round against `base`, the mean overhead with a bootstrap 95 % interval over rounds.

Configurations
  base            no bias
  nativeA_pp      phi/psi harmonic umbrella as a native CustomCVForce (diagnostics.native_mirror)
  torchA_pp_g1/0  the same bias as one path A TorchForce, CUDA Graphs on / off
  nativeA_7       ala2 test battery minus the cross-molecule group (7 CVs incl. combine, 5 static biases), native
  torchA_7_g1/0   the same, path A
  nativeB_pp      phi/psi 2D periodic table (100 x 100) on two CustomTorsionForce CVs in a CustomCVForce
  torchB_pp_g1/0  the same table on path B (one TorchForce per CV in a CustomCVForce, runtime.PathBMetaD)
No Sidecar in this ledger (§12 item 5 is measured separately). Not resumable (one short run; rerun from scratch).

    PYTHONPATH=src:tests python experiments/2026-10-28_perf_ledger/ledger.py --out DIR [--rounds 10 --steps 5000]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--precision", default="mixed")
    ap.add_argument("--only", nargs="*", help="subset of configuration names")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "ledger.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.unit as u
    import torch

    import ala2_case
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.sidecar.methods.metad import PlumedGrid
    from om_sampling.spec import config_from_dict

    a2 = ala2_case.load()
    gpu = torch.cuda.get_device_name(0)
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START host {os.uname().nodename}; GPU {gpu}; openmm {mm.__version__}; torch {torch.__version__}; "
        f"precision {a.precision}; rounds {a.rounds} x {a.steps} steps, warmup {a.warmup}; "
        f"{a2.prmtop.topology.getNumAtoms()} atoms")

    pp_cfg = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
        "biases": [{"name": "us", "kind": "harmonic", "cvs": ["phi", "psi"], "kappa": [200.0, 150.0],
                    "at": [-1.2, 2.9]}]})
    mtd_cfg = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                    "pace": 500, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}]})
    cvs7 = [c for c in a2.cvs if c.name != "cenm"]
    biases7 = [b for b in a2.biases if "cenm" not in b.cvs]

    def table_values(shape):  # a smooth non-trivial periodic bias on the table nodes (values do not affect cost)
        x = np.linspace(-np.pi, np.pi, shape[0])          # periodic spline: nodes include both ends, equal values
        y = np.linspace(-np.pi, np.pi, shape[1])
        X, Y = np.meshgrid(x, y, indexing="ij")
        v = 5.0 * np.cos(X) + 3.0 * np.cos(Y - 0.5) + 2.0 * np.cos(X + Y)
        v[-1, :], v[:, -1] = v[0, :], v[:, 0]
        return v.T.reshape(-1).tolist()                   # OpenMM order: x fastest

    table_shape = PlumedGrid([-np.pi, -np.pi], [np.pi, np.pi], [100, 100], [True, True]).table_shape()

    def build(name):
        system = a2.make_system()
        post = None
        if name == "nativeA_pp":
            from om_sampling.cv.selection import resolve
            system.addForce(native_force(resolve(pp_cfg.cvs, a2.topology, system.getNumParticles()),
                                         pp_cfg.biases, a2.masses))
        elif name.startswith("torchA_pp"):
            PathABias(pp_cfg.cvs, pp_cfg.biases, system, a2.topology, cuda_graphs=name.endswith("g1"))
        elif name == "nativeA_7":
            system.addForce(native_force(cvs7, biases7, a2.masses))
        elif name.startswith("torchA_7"):
            PathABias(cvs7, biases7, system, a2.topology, cuda_graphs=name.endswith("g1"))
        elif name.startswith("torchB_pp"):
            pa = PathABias(mtd_cfg.cvs, [], system, a2.topology, readout_device="cpu")
            pb = PathBMetaD(pa, mtd_cfg.biases[0], system, cuda_graphs=name.endswith("g1"))
            post = lambda ctx: pb.set_values(ctx, table_values(pb.grid_shape))
        elif name == "nativeB_pp":
            from om_sampling.cv.selection import resolve
            rc = resolve(mtd_cfg.cvs, a2.topology, system.getNumParticles())
            cvf = mm.CustomCVForce("tab(cphi, cpsi)")
            for c, lab in zip(rc, ("cphi", "cpsi")):
                t = mm.CustomTorsionForce("theta")
                t.addTorsion(*[int(i) for i in c.atoms], [])
                cvf.addCollectiveVariable(lab, t)
            cvf.addTabulatedFunction("tab", mm.Continuous2DFunction(*table_shape, table_values(table_shape),
                                                                    -np.pi, np.pi, -np.pi, np.pi, True))
            system.addForce(cvf)
        elif name != "base":
            raise ValueError(name)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261028)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in a2.box])
        ctx.setPositions(a2.frames[0] * u.nanometer)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261028)
        if post is not None:
            post(ctx)
        return ctx

    names = ["base", "nativeA_pp", "torchA_pp_g1", "torchA_pp_g0", "nativeA_7", "torchA_7_g1", "torchA_7_g0",
             "nativeB_pp", "torchB_pp_g1", "torchB_pp_g0"]
    if a.only:
        names = [n for n in names if n in a.only]
        if "base" not in names:
            names.insert(0, "base")
    ctxs = {}
    for n in names:
        t = time.time()
        ctxs[n] = build(n)
        ctxs[n].getIntegrator().step(a.warmup)
        ctxs[n].getState(getVelocities=True)
        log(f"built + warmup {n}: {time.time() - t:.1f} s")
    rng = random.Random(20261028)
    ms = {n: [] for n in names}
    for r in range(a.rounds):
        order = names[:]
        rng.shuffle(order)
        for n in order:
            ctx = ctxs[n]
            ctx.getState(getVelocities=True)
            t = time.perf_counter()
            ctx.getIntegrator().step(a.steps)
            ctx.getState(getVelocities=True)
            ms[n].append(1e3 * (time.perf_counter() - t) / a.steps)
        log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{n} {ms[n][-1]:.4f}" for n in names))
    boot = np.random.default_rng(20261028)
    base = np.array(ms["base"])
    summary = {}
    for n in names:
        x = np.array(ms[n])
        d = x - base
        bs = [d[boot.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        summary[n] = {"median_ms_per_step": float(np.median(x)), "ns_per_day": float(86400e-6 * 2.0 / np.median(x) * 1e3),
                      "overhead_ms_mean": float(d.mean()), "overhead_ci95": [float(np.percentile(bs, 2.5)),
                                                                         float(np.percentile(bs, 97.5))],
                      "overhead_pct_of_base": float(100 * d.mean() / base.mean()), "ms_per_step": x.tolist()}
        s = summary[n]
        log(f"{n:14s} median {s['median_ms_per_step']:.4f} ms/step ({s['ns_per_day']:.0f} ns/day); overhead vs base "
            f"{s['overhead_ms_mean']:+.4f} ms [{s['overhead_ci95'][0]:+.4f}, {s['overhead_ci95'][1]:+.4f}] "
            f"({s['overhead_pct_of_base']:+.1f} %)")
    meta = {"host": os.uname().nodename, "gpu": gpu, "openmm": mm.__version__, "torch": torch.__version__,
            "precision": a.precision, "rounds": a.rounds, "steps": a.steps, "warmup": a.warmup,
            "atoms": a2.prmtop.topology.getNumAtoms(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = os.path.join(a.out, f"ledger_{a.precision}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"meta": meta, "summary": summary}, open(out, "w"), indent=1)
    log(f"END -> {out}")


if __name__ == "__main__":
    main()
