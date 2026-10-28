"""Phase 0 performance ledger on protein systems (OpenMM_ES_Plan_v0.3.md §10 Phase 0, §12; systems: user 2026-10-28,
"可以。"): end-to-end ms/step on DHFR (JAC, 23,558 atoms) or Src kinase (1YI6, 56,627 atoms), both from openmmtools
data. Same measurement as ledger.py (all contexts side by side, shuffled rounds, paired overhead vs `base` with a
bootstrap 95 % interval over rounds).

System settings: DHFR from JAC.prmtop (PME 0.9 nm, HBonds; the prmtop's own setup); Src from its serialized
system.xml / state.xml as shipped (PME 1.0 nm, its own constraints). LangevinMiddle 300 K, 1 ps^-1, 2 fs; CUDA.

Configurations (one residue in the middle of the protein for phi/psi; CA = all protein CA atoms):
  base            no bias
  nativeA_pp      phi/psi harmonic umbrella as a native CustomCVForce (diagnostics.native_mirror)
  torchA_pp_g1/0  the same bias on path A, CUDA Graphs on / off
  nativeB_pp      phi/psi 2D periodic table (101 x 101 nodes) on two CustomTorsionForce CVs
  torchB_pp_g1    the same table on path B (runtime.PathBMetaD)
  torchA_rmsd_g1  harmonic on OPTIMAL RMSD over all CA (reference = start structure), path A
  torchA_alpha_g1 harmonic on ALPHARMSD (drmsd, all residues), path A
  nativeA_coord   harmonic on coordination CA[0:30] x CA[30:60] (900 pairs) as native CustomCVForce
  torchA_coord_g1 the same on path A
No Sidecar. Not resumable (one short run).

    PYTHONPATH=src:tests python experiments/2026-10-28_perf_ledger/ledger_protein.py --system dhfr --out DIR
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

NAMES = ["base", "nativeA_pp", "torchA_pp_g1", "torchA_pp_g0", "nativeB_pp", "torchB_pp_g1", "torchA_rmsd_g1",
         "torchA_alpha_g1", "nativeA_coord", "torchA_coord_g1"]
# extra, only with --only: a TorchForce whose module does almost nothing (energy = 1e-3 * x of atom 0), i.e. the
# plugin's own fixed cost per step = the floor any path A module can reach (nsys follow-up, RESULTS.md)
EXTRA = ["torchA_trivial_g1", "torchA_trivial_g0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["dhfr", "src"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--precision", default="mixed")
    ap.add_argument("--only", nargs="*", help="subset of configuration names (base is always added)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, f"ledger_{a.system}.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch

    from om_sampling.cv.selection import resolve
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.sidecar.methods.metad import PlumedGrid
    from om_sampling.spec import BiasSpec, CVSpec, config_from_dict

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data")
    if a.system == "dhfr":
        prm = app.AmberPrmtopFile(os.path.join(data, "dhfr", "JAC.prmtop"))
        crd = app.AmberInpcrdFile(os.path.join(data, "dhfr", "JAC.inpcrd"))
        topology = prm.topology
        make_system = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                               constraints=app.HBonds)
        pos = np.array(crd.positions.value_in_unit(u.nanometer))
        box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    else:
        xml = open(os.path.join(data, "src-explicit", "system.xml")).read()
        st = mm.XmlSerializer.deserialize(open(os.path.join(data, "src-explicit", "state.xml")).read())
        topology = app.PDBFile(os.path.join(data, "src-explicit", "1yi6-minimized.pdb")).topology
        make_system = lambda: mm.XmlSerializer.deserialize(xml)
        pos = np.array(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        box = np.array(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    s0 = make_system()
    n_atoms = s0.getNumParticles()
    masses = np.array([s0.getParticleMass(i).value_in_unit(u.dalton) for i in range(n_atoms)])
    prot = [r for r in topology.residues() if any(x.name == "CA" for x in r.atoms())]
    ca = [x.index for r in prot for x in r.atoms() if x.name == "CA"]
    mid = prot[len(prot) // 2].index

    gpu = torch.cuda.get_device_name(0)
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START {a.system}: {n_atoms} atoms, {len(prot)} protein residues (phi/psi on residue {mid}); host "
        f"{os.uname().nodename}; GPU {gpu}; openmm {mm.__version__}; torch {torch.__version__}; precision "
        f"{a.precision}; rounds {a.rounds} x {a.steps} steps, warmup {a.warmup}")

    pp = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
    pp_bias = [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": [200.0, 150.0], "at": [-1.2, 2.9]})]
    mtd = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": f"phi:{mid}"},
                {"name": "psi", "kind": "torsion", "atoms": f"psi:{mid}"}],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                    "pace": 500, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}]})
    rmsd = [CVSpec("rmsd", "rmsd", tuple(ca), True, {"type": "optimal", "reference": pos[ca]})]
    alpha = [CVSpec("alpha", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"})]
    coord = [CVSpec("coord", "coordination", (tuple(ca[:30]), tuple(ca[30:60])), True, {"r0": 0.6, "nn": 6})]
    harm = lambda name, at, k: [BiasSpec("b", "harmonic", (name,), {"kappa": [k], "at": [at]})]
    table_shape = PlumedGrid([-np.pi, -np.pi], [np.pi, np.pi], [100, 100], [True, True]).table_shape()

    def table_values(shape):  # smooth periodic bias on the nodes (values do not affect cost); ends equal (OpenMM)
        x, y = np.linspace(-np.pi, np.pi, shape[0]), np.linspace(-np.pi, np.pi, shape[1])
        X, Y = np.meshgrid(x, y, indexing="ij")
        v = 5.0 * np.cos(X) + 3.0 * np.cos(Y - 0.5) + 2.0 * np.cos(X + Y)
        v[-1, :], v[:, -1] = v[0, :], v[:, 0]
        return v.T.reshape(-1).tolist()

    def build(name):
        system = make_system()
        post = None
        g = name.endswith("g1")
        if name == "nativeA_pp":
            system.addForce(native_force(resolve(pp, topology, n_atoms), pp_bias, masses))
        elif name.startswith("torchA_pp"):
            PathABias(pp, pp_bias, system, topology, cuda_graphs=g)
        elif name == "nativeB_pp":
            cvf = mm.CustomCVForce("tab(cphi, cpsi)")
            for c, lab in zip(resolve(pp, topology, n_atoms), ("cphi", "cpsi")):
                t = mm.CustomTorsionForce("theta")
                t.addTorsion(*[int(i) for i in c.atoms], [])
                cvf.addCollectiveVariable(lab, t)
            cvf.addTabulatedFunction("tab", mm.Continuous2DFunction(*table_shape, table_values(table_shape),
                                                                    -np.pi, np.pi, -np.pi, np.pi, True))
            system.addForce(cvf)
        elif name.startswith("torchB_pp"):
            pa = PathABias(mtd.cvs, [], system, topology, readout_device="cpu")
            pb = PathBMetaD(pa, mtd.biases[0], system, cuda_graphs=g)
            post = lambda ctx: pb.set_values(ctx, table_values(pb.grid_shape))
        elif name.startswith("torchA_rmsd"):
            PathABias(rmsd, harm("rmsd", 0.1, 100.0), system, topology, cuda_graphs=g)
        elif name.startswith("torchA_alpha"):
            PathABias(alpha, harm("alpha", 5.0, 10.0), system, topology, cuda_graphs=g)
        elif name == "nativeA_coord":
            system.addForce(native_force(resolve(coord, topology, n_atoms), harm("coord", 10.0, 1.0), masses))
        elif name.startswith("torchA_coord"):
            PathABias(coord, harm("coord", 10.0, 1.0), system, topology, cuda_graphs=g)
        elif name.startswith("torchA_trivial"):
            from openmmtorch import TorchForce

            class Trivial(torch.nn.Module):
                def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
                    return 1e-3 * positions[0, 0]

            f = TorchForce(torch.jit.script(Trivial()))
            f.setUsesPeriodicBoundaryConditions(True)
            if g:
                f.setProperty("useCUDAGraphs", "true")
            system.addForce(f)
        elif name != "base":
            raise ValueError(name)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261028)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos * u.nanometer)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261028)
        if post is not None:
            post(ctx)
        return ctx

    names = NAMES if not a.only else ["base"] + [n for n in NAMES + EXTRA if n in a.only and n != "base"]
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
        summary[n] = {"median_ms_per_step": float(np.median(x)), "ns_per_day": float(0.002 * 86400 / np.median(x)),
                      "overhead_ms_mean": float(d.mean()),
                      "overhead_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "overhead_pct_of_base": float(100 * d.mean() / base.mean()), "ms_per_step": x.tolist()}
        s = summary[n]
        log(f"{n:16s} median {s['median_ms_per_step']:.4f} ms/step ({s['ns_per_day']:.0f} ns/day); overhead vs base "
            f"{s['overhead_ms_mean']:+.4f} ms [{s['overhead_ci95'][0]:+.4f}, {s['overhead_ci95'][1]:+.4f}] "
            f"({s['overhead_pct_of_base']:+.1f} %)")
    meta = {"system": a.system, "atoms": n_atoms, "protein_residues": len(prot), "host": os.uname().nodename,
            "gpu": gpu, "openmm": mm.__version__, "torch": torch.__version__, "precision": a.precision,
            "rounds": a.rounds, "steps": a.steps, "warmup": a.warmup, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = os.path.join(a.out, f"ledger_{a.system}_{a.precision}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"meta": meta, "summary": summary}, open(out, "w"), indent=1)
    log(f"END -> {out}")


if __name__ == "__main__":
    main()
