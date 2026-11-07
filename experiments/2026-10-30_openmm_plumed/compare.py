"""PLUMED (openmm-plumed built in build/, not installed) vs native vs path A, end-to-end ms/step on DHFR (JAC, 23,558
atoms). User 2026-10-30: "我们拿 支持 plumed 的 老版本去羞辱plumed一波" / "今天 你2080ti 试试".

Measurement as experiments/2026-10-28_perf_ledger/ledger_protein.py: all contexts side by side, every round runs
every configuration once in a shuffled order, paired overhead vs `base` with a bootstrap 95 % interval over rounds.
Before minimization, every biased context evaluates its bias (force group 1) on the same crd positions, so the
PLUMED / native / path A energies of one CV can be compared (same CV definition and bias on all paths).

CVs (DHFR; one residue in the middle for phi/psi; CA = all protein CA; heavy = protein heavy atoms):
  pp       phi/psi harmonic (kappa 200/150 at -1.2/2.9)                  native / path A / PLUMED TORSION+RESTRAINT
  rmsd     OPTIMAL RMSD over all CA, harmonic                            path A / PLUMED RMSD
  alpha    ALPHARMSD (drmsd, all residues), harmonic                     path A / PLUMED ALPHARMSD
  coordN   coordination heavy[0:n] x heavy[n:2n], 1/(1+(r/0.6)^6), no cutoff (= PLUMED COORDINATION R_0=0.6
           NN=6, default MM = 2 NN, D_0 = 0), harmonic; n = 30 / 100 / 316 (900 / 1e4 / ~1e5 pairs)
                                                                         native / path A / PLUMED COORDINATION
PLUMED thread count: PLUMED_NUM_THREADS from the environment (logged). No Sidecar. Not resumable (short run).

    LD_LIBRARY_PATH=plumed4dev/lib PYTHONPATH=src:tests:experiments/2026-10-30_openmm_plumed/build/python \
      PLUMED_NUM_THREADS=1 python experiments/2026-10-30_openmm_plumed/compare.py --out DIR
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
# build_portable/: openmm-plumed linked to plumed_portable/ (conda gcc, no MPI, GLIBC <= 2.27; runs off 181)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(HERE, "build_portable", "python")]

COORD_N = (30, 100, 316)
NAMES = (["base", "nativeA_pp", "torchA_pp_g1", "plumed_pp", "torchA_rmsd_g1", "plumed_rmsd", "torchA_alpha_g1",
          "plumed_alpha"] + [f"{k}_coord{n}{'_g1' if k == 'torchA' else ''}" for n in COORD_N for k in ("nativeA", "torchA", "plumed")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--precision", default="mixed")
    ap.add_argument("--only", nargs="*", help="subset of configuration names (base is always added)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    threads = os.environ.get("PLUMED_NUM_THREADS", "unset")
    tag = f"t{threads}"
    logf = open(os.path.join(a.out, f"compare_{tag}.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch
    from openmmplumed import PlumedForce

    from om_sampling.cv.selection import resolve
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.diagnostics.plumed_driver import plumed_input
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data")
    prm = app.AmberPrmtopFile(os.path.join(data, "dhfr", "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "dhfr", "JAC.inpcrd"))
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
    heavy = [x.index for r in prot for x in r.atoms() if x.element is not None and x.element.symbol != "H"]
    mid = prot[len(prot) // 2].index
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START dhfr: {n_atoms} atoms, {len(ca)} CA, {len(heavy)} protein heavy atoms; host {os.uname().nodename}; "
        f"GPU {torch.cuda.get_device_name(0)}; openmm {mm.__version__}; torch {torch.__version__}; precision "
        f"{a.precision}; PLUMED_NUM_THREADS {threads}; rounds {a.rounds} x {a.steps} steps, warmup {a.warmup}")

    harm = lambda name, at, k: [BiasSpec("b", "harmonic", (name,), {"kappa": [k], "at": [at]})]
    ref_ca = np.round(pos[ca] * 10.0, 3) / 10.0  # PLUMED reference pdb is written as Angstrom %8.3f
    cases = {
        "pp": ([CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})],
               [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": [200.0, 150.0], "at": [-1.2, 2.9]})]),
        "rmsd": ([CVSpec("rmsd", "rmsd", tuple(ca), True, {"type": "optimal", "reference": ref_ca})],
                 harm("rmsd", 0.1, 100.0)),
        # explicit protein residues: PLUMED's RESIDUES=all would take every MOLINFO residue (waters, ions too)
        "alpha": ([CVSpec("alpha", "alpharmsd", (), True, {"type": "drmsd", "residues": [r.index for r in prot]})],
                  harm("alpha", 5.0, 10.0)),
    }
    for n in COORD_N:
        cases[f"coord{n}"] = ([CVSpec("coord", "coordination", (tuple(heavy[:n]), tuple(heavy[n:2 * n])), True,
                                      {"r0": 0.6, "nn": 6})], harm("coord", 10.0, 1.0))

    def plumed_script(case):
        cvs, biases = cases[case]
        rc = resolve(cvs, topology, n_atoms)
        if rc[0].kind == "coordination":  # plumed_input refuses pair CVs (their cutoff taper); no cutoff here
            ga, gb = rc[0].atoms
            b = biases[0].parameters
            lines = [f"coord: COORDINATION GROUPA={','.join(str(i + 1) for i in ga)} "
                     f"GROUPB={','.join(str(i + 1) for i in gb)} R_0=0.6 NN=6",
                     f"b: RESTRAINT ARG=coord AT={b['at'][0]!r} KAPPA={b['kappa'][0]!r}"]
            return "\n".join(lines) + "\n"
        files = {}
        text = plumed_input(rc, biases, files=files, topology=topology)
        wd = os.path.join(a.out, f"plumed_{case}")
        os.makedirs(wd, exist_ok=True)
        for fn, body in files.items():
            with open(os.path.join(wd, fn), "w") as fh:
                fh.write(body)
            text = text.replace(f"={fn}", f"={os.path.join(wd, fn)}")
        return "\n".join(l for l in text.splitlines() if not l.startswith("PRINT")) + "\n"  # no per-step file output

    def build(name):
        system = make_system()
        nf = system.getNumForces()
        kind, case = (name.split("_") + [None])[:2]
        if kind == "nativeA":
            cvs, biases = cases[case]
            system.addForce(native_force(resolve(cvs, topology, n_atoms), biases, masses))
        elif kind == "torchA":
            cvs, biases = cases[case]
            PathABias(cvs, biases, system, topology, cuda_graphs=name.endswith("g1"))
        elif kind == "plumed":
            script = plumed_script(case)
            with open(os.path.join(a.out, f"{name}.dat"), "w") as fh:
                fh.write(script)
            system.addForce(PlumedForce(script))
        elif name != "base":
            raise ValueError(name)
        for i in range(nf, system.getNumForces()):
            system.getForce(i).setForceGroup(1)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261030)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos * u.nanometer)
        e = None
        if name != "base":
            e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261030)
        return ctx, e

    names = NAMES if not a.only else ["base"] + [n for n in NAMES if n in a.only and n != "base"]
    ctxs, e0 = {}, {}
    for n in names:
        t = time.time()
        ctxs[n], e0[n] = build(n)
        ctxs[n].getIntegrator().step(a.warmup)
        ctxs[n].getState(getVelocities=True)
        log(f"built + warmup {n}: {time.time() - t:.1f} s" + ("" if e0[n] is None else f"; bias E at crd {e0[n]:.9g}"))
    for case in cases:
        es = {n: e0[n] for n in names if n != "base" and n.split("_")[1] == case}
        if len(es) > 1:
            ref = next(iter(es.values()))
            log(f"bias energy at crd, {case}: " + ", ".join(f"{n} {v:.9g}" for n, v in es.items()) +
                f"; max |dE| {max(abs(v - ref) for v in es.values()):.2e} kJ/mol")

    rng = random.Random(20261030)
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
    boot = np.random.default_rng(20261030)
    base = np.array(ms["base"])
    summary = {}
    for n in names:
        x = np.array(ms[n])
        d = x - base
        bs = [float(np.mean(d[boot.integers(0, len(d), len(d))])) for _ in range(2000)]
        summary[n] = {"median_ms": float(np.median(x)), "overhead_ms": float(np.mean(d)),
                      "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "ms": ms[n],
                      "bias_energy_crd": e0[n]}
        log(f"{n:18s} median {np.median(x):.4f} ms/step  overhead {np.mean(d):+.4f} "
            f"[{summary[n]['ci95'][0]:+.4f}, {summary[n]['ci95'][1]:+.4f}]")
    with open(os.path.join(a.out, f"compare_{tag}.json"), "w") as fh:
        json.dump({"host": os.uname().nodename, "plumed_threads": threads, "precision": a.precision,
                   "rounds": a.rounds, "steps": a.steps, "summary": summary}, fh, indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
