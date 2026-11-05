"""TorchForce vs MOLINKForce, same run, same card (2026-11-04; user: "molink 版本 和 torch 版本 快多少 可以饰演了").
openmm-ES's own measurement of molink's claim (molink/experiments/2026-11-04_fulda_5090/RESULTS.md: phi/psi umbrella
+0.246 ms TorchForce vs +0.0034 ms MOLINKForce on the 5090), written independently of molink's script.
Method as experiments/2026-10-28_perf_ledger/ledger_protein.py: DHFR (JAC, PME 0.9 nm, HBonds), CUDA, all contexts
side by side, shuffled rounds of `steps` steps, paired overhead vs `base` per round, bootstrap 95 % interval.
Configurations (phi/psi of the middle protein residue, kappa [200, 150] kJ/mol/rad^2 at [-1.2, 2.9] rad):
  base              no bias
  nativeA_pp        native CustomCVForce (diagnostics.native_mirror)
  torchA_trivial_g1 a TorchForce doing almost nothing (the plugin's floor), CUDA Graphs on
  torchA_pp_g1      path A PathABias, CUDA Graphs on
  molink_pp         MOLINKForce("abi.module") with the phi/psi module 0.2.0 (experiments/2026-11-03_molink_abi_align)
  with --pathb (2026-11-05; user: "顺便 问一嘴我们metad 速度大改多快？"): the same phi/psi as a 2D periodic table
  bias (101 x 101 nodes, the 10-28 ledger's MetaD grid, smooth fixed values), three ways:
  nativeB_pp        CustomCVForce on two CustomTorsionForce CVs + Continuous2DFunction (the 10-28 ledger's nativeB_pp)
  torchB_pp_g1      PathBMetaD (TorchForce CVs in a CustomCVForce), CUDA Graphs on
  molinkB_pp        PathBMolink (MOLINK leg M2, module ost_geom_bias 0.2.0)
  plus the table commit time of torchB / molinkB: set_values (+ one getState to wait for the GPU) x 20, host wall time
  plumed_pp         (with --plumed; user 2026-11-04 "然后可以加 openmm-plumed 的水平吧") PlumedForce from the portable
                    openmm-plumed build of experiments/2026-10-30_openmm_plumed (build_portable/, plumed_portable/),
                    TORSION + RESTRAINT written by diagnostics.plumed_driver.plumed_input, as that experiment's plumed_pp;
                    PLUMED's thread count = PLUMED_NUM_THREADS of the process (logged)
  plumedMTD_pp      (with --plumed-metad; user 2026-11-06 "看看 fulda 上对比我们的和openmm-plumed 性能差别") PlumedForce
                    running a real WT-MetaD on the same phi/psi with the parameters of --pathb's MetaD (SIGMA 0.35,
                    HEIGHT 1.2, PACE 500, BIASFACTOR 6, TEMP 300, GRID -pi..pi x 100 bins, PLUMED's default spline):
                    hills are deposited by PLUMED during the timing (its full per-step cost)
Minimised once on base; every context starts from those positions (avoids per-context minimisation). Before timing:
the bias energy of torchA_pp_g1 and molink_pp on the same positions (force group 1) is compared.
Environment: PYTHONPATH=<molink build>/cuda/python:src:tests, OPENMM_KOKKOS_PLUGIN_DIR=<molink build>/cuda/plugins.
    python experiments/2026-11-04_molink_vs_torch_5090/compare.py --out DIR [--rounds 10 --steps 2000 --warmup 500]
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
MODULE = os.path.join(ROOT, "experiments", "2026-11-03_molink_abi_align", "libost_torsion_umbrella.so")
NAMES = ["base", "nativeA_pp", "torchA_trivial_g1", "torchA_pp_g1", "molink_pp"]
PLUMED_DIR = os.path.join(ROOT, "experiments", "2026-10-30_openmm_plumed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--precision", default="mixed")
    ap.add_argument("--plumed", action="store_true", help="add plumed_pp (needs build_portable/python on PYTHONPATH)")
    ap.add_argument("--pathb", action="store_true", help="add the path B table configurations and commit timing")
    ap.add_argument("--plumed-metad", action="store_true", help="add plumedMTD_pp (real WT-MetaD inside PLUMED)")
    a = ap.parse_args()
    names = NAMES + (["plumed_pp"] if a.plumed else []) + (["nativeB_pp", "torchB_pp_g1", "molinkB_pp"] if a.pathb else []) \
        + (["plumedMTD_pp"] if a.plumed_metad else [])
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "compare.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch
    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    import molinkforce
    from om_sampling.cv.selection import resolve
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import BiasSpec, CVSpec, config_from_dict
    if a.pathb:
        from om_sampling.runtime.molink_force import PathBMolink
        from om_sampling.sidecar.methods.metad import PlumedGrid
    if a.plumed or a.plumed_metad:
        from openmmplumed import PlumedForce
        from om_sampling.diagnostics.plumed_driver import plumed_input

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    make_system = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                           constraints=app.HBonds)
    s0 = make_system()
    n_atoms = s0.getNumParticles()
    masses = np.array([s0.getParticleMass(i).value_in_unit(u.dalton) for i in range(n_atoms)])
    prot = [r for r in prm.topology.residues() if any(x.name == "CA" for x in r.atoms())]
    mid = prot[len(prot) // 2].index
    pp = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
    kappa, at = [200.0, 150.0], [-1.2, 2.9]
    pp_bias = [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": kappa, "at": at})]
    torsions = [[int(i) for i in c.atoms] for c in resolve(pp, prm.topology, n_atoms)]
    plat = mm.Platform.getPlatformByName("CUDA")
    box = crd.boxVectors
    log(f"START host {os.uname().nodename}; GPU {torch.cuda.get_device_name(0)}; openmm {mm.__version__}; torch "
        f"{torch.__version__}; molinkforce {molinkforce.__file__}; plugins loaded {loaded}; module {MODULE}; "
        f"{n_atoms} atoms; phi/psi residue {mid}, torsions {torsions}; precision {a.precision}; rounds {a.rounds} x "
        f"{a.steps} steps, warmup {a.warmup}; PLUMED {'on, PLUMED_NUM_THREADS ' + os.environ.get('PLUMED_NUM_THREADS', 'unset') if a.plumed else 'off'}")

    def context(system):
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261104)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*box)
        return ctx

    ctx0 = context(make_system())
    ctx0.setPositions(crd.positions)
    mm.LocalEnergyMinimizer.minimize(ctx0, 10.0, 200)
    pos = ctx0.getState(getPositions=True).getPositions()
    del ctx0

    mtd = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": f"phi:{mid}"},
                {"name": "psi", "kind": "torsion", "atoms": f"psi:{mid}"}],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                    "pace": 500, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}]})
    post, tables = {}, {}

    def table_values(shape, phase=0.0):  # smooth periodic values (the 10-28 ledger's); ends equal (OpenMM)
        x, y = np.linspace(-np.pi, np.pi, shape[0]), np.linspace(-np.pi, np.pi, shape[1])
        X, Y = np.meshgrid(x, y, indexing="ij")
        v = 5.0 * np.cos(X + phase) + 3.0 * np.cos(Y - 0.5) + 2.0 * np.cos(X + Y)
        v[-1, :], v[:, -1] = v[0, :], v[:, 0]
        return v.T.reshape(-1).tolist()

    def build(name):
        system = make_system()
        if name == "nativeA_pp":
            system.addForce(native_force(resolve(pp, prm.topology, n_atoms), pp_bias, masses))
        elif name == "torchA_pp_g1":
            PathABias(pp, pp_bias, system, prm.topology, cuda_graphs=True, force_group=1)
        elif name == "molink_pp":
            f = molinkforce.MOLINKForce("abi.module")
            f.setModuleLibrary(MODULE)
            f.setModuleConfig(json.dumps({"torsions": torsions}))
            for nm, v in zip(["k_phi", "k_psi", "at_phi", "at_psi"], kappa + at):
                f.addGlobalParameter(nm, v)
            f.setForceGroup(1)
            system.addForce(f)
        elif name == "plumed_pp":
            text = plumed_input(resolve(pp, prm.topology, n_atoms), pp_bias, files={}, topology=prm.topology)
            script = "\n".join(l for l in text.splitlines() if not l.startswith("PRINT")) + "\n"
            with open(os.path.join(a.out, "plumed_pp.dat"), "w") as fh:
                fh.write(script)
            f = PlumedForce(script)
            f.setForceGroup(1)
            system.addForce(f)
        elif name == "plumedMTD_pp":
            text = plumed_input(resolve(pp, prm.topology, n_atoms), [], files={}, topology=prm.topology)
            script = "\n".join(l for l in text.splitlines() if not l.startswith("PRINT")) + "\n"
            script += ("mtd: METAD ARG=phi,psi SIGMA=0.35,0.35 HEIGHT=1.2 PACE=500 BIASFACTOR=6 TEMP=300 "
                       "GRID_MIN=-pi,-pi GRID_MAX=pi,pi GRID_BIN=100,100 FILE=" + os.path.join(a.out, "HILLS_plumed") + "\n")
            with open(os.path.join(a.out, "plumedMTD_pp.dat"), "w") as fh:
                fh.write(script)
            f = PlumedForce(script)
            f.setForceGroup(1)
            system.addForce(f)
        elif name == "nativeB_pp":
            shape = PlumedGrid([-np.pi, -np.pi], [np.pi, np.pi], [100, 100], [True, True]).table_shape()
            cvf = mm.CustomCVForce("tab(cphi, cpsi)")
            for tq, lab in zip(torsions, ("cphi", "cpsi")):
                t = mm.CustomTorsionForce("theta")
                t.addTorsion(*tq, [])
                cvf.addCollectiveVariable(lab, t)
            cvf.addTabulatedFunction("tab", mm.Continuous2DFunction(*shape, table_values(shape), -np.pi, np.pi,
                                                                    -np.pi, np.pi, True))
            cvf.setForceGroup(1)
            system.addForce(cvf)
        elif name in ("torchB_pp_g1", "molinkB_pp"):
            pa = PathABias(mtd.cvs, [], system, prm.topology, add_to_system=False, readout_device="cpu")
            pb = (PathBMetaD(pa, mtd.biases[0], system, cuda_graphs=True, force_group=1) if name == "torchB_pp_g1"
                  else PathBMolink(pa, mtd.biases[0], system, force_group=1))
            tables[name] = pb
            post[name] = lambda ctx, pb=pb: pb.set_values(ctx, table_values(pb.grid_shape))
        elif name == "torchA_trivial_g1":
            from openmmtorch import TorchForce

            class Trivial(torch.nn.Module):
                def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
                    return 1e-3 * positions[0, 0]

            f = TorchForce(torch.jit.script(Trivial()))
            f.setUsesPeriodicBoundaryConditions(True)
            f.setProperty("useCUDAGraphs", "true")
            system.addForce(f)
        elif name != "base":
            raise ValueError(name)
        ctx = context(system)
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261104)
        if name in post:
            post[name](ctx)
        return ctx

    ctxs = {}
    for n in names:
        t = time.time()
        ctxs[n] = build(n)
        log(f"built {n}: {time.time() - t:.1f} s")
    # same bias? (before any step: all contexts at `pos`)
    e = {n: ctxs[n].getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
         for n in ("torchA_pp_g1", "molink_pp", "plumed_pp") if n in names}
    if a.pathb:
        eb = {n: ctxs[n].getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
              for n in ("nativeB_pp", "torchB_pp_g1", "molinkB_pp")}
        log("path B table energy at the start positions (kJ/mol): " + ", ".join(f"{n} {v:.6f}" for n, v in eb.items())
            + f"; max |d| {max(eb.values()) - min(eb.values()):.2e}")
    log("bias energy at the start positions (kJ/mol): " + ", ".join(f"{n} {v:.6f}" for n, v in e.items()) +
        f"; max |d| {max(e.values()) - min(e.values()):.2e}")
    for n in names:
        ctxs[n].getIntegrator().step(a.warmup)
        ctxs[n].getState(getVelocities=True)
    rng = random.Random(20261104)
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
    commit = {}
    for n, pb in tables.items():   # table commit time: set_values + one getState (waits for the upload)
        ctx = ctxs[n]
        vals = [table_values(pb.grid_shape, 0.01 * k) for k in range(21)]
        pb.set_values(ctx, vals[0])
        ctx.getState(getEnergy=True)
        ts = []
        for k in range(1, 21):
            t = time.perf_counter()
            pb.set_values(ctx, vals[k])
            ctx.getState(getEnergy=True)
            ts.append(1e3 * (time.perf_counter() - t))
        t = time.perf_counter()
        for _ in range(20):
            ctx.getState(getEnergy=True)
        get_ms = 1e3 * (time.perf_counter() - t) / 20
        commit[n] = {"median_ms": float(np.median(ts)), "getState_ms": get_ms, "all_ms": ts}
        log(f"table commit {n}: median {np.median(ts):.3f} ms (set_values + getState; getState alone {get_ms:.3f} ms)")
    boot = np.random.default_rng(20261104)
    base = np.array(ms["base"])
    summary = {"host": os.uname().nodename, "gpu": torch.cuda.get_device_name(0), "bias_energy_start": e,
               "plumed_threads": os.environ.get("PLUMED_NUM_THREADS") if a.plumed else None,
               "ms_per_step": {}, "overhead_vs_base_ms": {}, "table_commit": commit}
    for n in names:
        x = np.array(ms[n])
        summary["ms_per_step"][n] = {"median": float(np.median(x)), "rounds": x.tolist()}
        if n == "base":
            continue
        d = x - base
        bs = [float(np.median(boot.choice(d, len(d)))) for _ in range(2000)]
        summary["overhead_vs_base_ms"][n] = {"median": float(np.median(d)), "ci95": [float(np.percentile(bs, 2.5)),
                                                                                      float(np.percentile(bs, 97.5))]}
        log(f"{n}: median {np.median(x):.4f} ms/step; overhead vs base {np.median(d):+.4f} "
            f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] ms/step")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
