"""MOLINK hydration (ost_geom_bias 0.5.0 cv_kind 10, A1; user 2026-11-10 "去 fulda 测性能") vs TorchForce path A:
same method as experiments/2026-11-08_molink_rmsd/compare_rmsd.py (DHFR 23,558 atoms, all contexts side by side,
shuffled rounds, paired overhead vs base, bootstrap 95 %). Legs: base / TorchForce path A (CUDA Graphs on) / MOLINK /
openmm-plumed (user 2026-11-10 "对拍 然后对比"): PLUMED has no hydration CV; hyd_plumed.py builds the same definition
from CONTACT_MATRIX + CUSTOM + MATRIX_VECTOR_PRODUCT + SUM (parity: parity_plumed.log). PLUMED legs run --plumed-steps
per round (they are slow), every other leg --steps; overheads are per step, paired with the same round's base.
Cases: solvent = every water oxygen (W = 7023), solute = the first L protein heavy atoms of residues 20.. (L = 25, 64,
256: one / two / eight 32-lane tiles), r_on 0.325, r_off 0.375 (docs/cv_hydration.md defaults); harmonic kappa 1 at 10.
Env: OM_ES_MOLINK_BUILD, OM_ES_MOLINK_MODULES, PLUMED_NUM_THREADS. Not resumable per run; run_compare.sh skips thread
counts whose compare_t<T>.json exists.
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
# build_portable/: openmm-plumed linked to plumed_portable/ (conda gcc, no MPI; runs off 181), as compare_rmsd.py
P10 = os.path.join(ROOT, "experiments", "2026-10-30_openmm_plumed")
sys.path[:0] = [HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(P10, "build_portable", "python")]

LS = (25, 64, 256)
NAMES = ["base"] + [f"{k}_h{L}" + ("_g1" if k == "torchA" else "") for L in LS for k in ("torchA", "molinkA", "plumed")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--plumed-steps", type=int, default=100)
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

    from hyd_plumed import hydration_restraint_input
    from om_sampling.runtime.molink_force import PathAMolink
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
    atoms = list(topology.atoms())
    water_o = [x.index for x in atoms if x.residue.name in ("WAT", "HOH") and x.element.symbol == "O"]
    heavy = [x.index for x in atoms if x.residue.index >= 20 and x.residue.name not in ("WAT", "HOH", "Na+", "Cl-")
             and x.element is not None and x.element.symbol != "H"]
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START dhfr: {len(atoms)} atoms, W = {len(water_o)} water oxygens, L = {LS}; host {os.uname().nodename}; GPU "
        f"{torch.cuda.get_device_name(0)}; openmm {mm.__version__}; torch {torch.__version__}; precision {a.precision}; "
        f"PLUMED_NUM_THREADS {threads}; rounds {a.rounds} x {a.steps} steps (PLUMED legs {a.plumed_steps}), warmup "
        f"{a.warmup}; module dir {os.environ.get('OM_ES_MOLINK_MODULES')}")
    cases = {}
    for L in LS:
        cv = CVSpec(f"h{L}", "hydration", (tuple(water_o), tuple(heavy[:L])), True, {"r_on": 0.325, "r_off": 0.375})
        cases[f"h{L}"] = ([cv], [BiasSpec("b", "harmonic", (f"h{L}",), {"kappa": [1.0], "at": [10.0]})])

    def build(name):
        system = make_system()
        nf = system.getNumForces()
        kind, case = (name.split("_") + [None])[:2]
        if kind == "torchA":
            cvs, biases = cases[case]
            PathABias(cvs, biases, system, topology, cuda_graphs=name.endswith("g1"))
        elif kind == "molinkA":
            cvs, biases = cases[case]
            PathAMolink(cvs, biases, system, topology)
        elif kind == "plumed":
            from openmmplumed import PlumedForce
            cv = cases[case][0][0]
            script = hydration_restraint_input([(case, cv.atoms[0], cv.atoms[1], 0.325, 0.375, 10.0, 1.0)],
                                               print_file=None)
            with open(os.path.join(a.out, f"{name}.dat"), "w") as fh:
                fh.write(script)
            system.addForce(PlumedForce(script))
        elif name != "base":
            raise ValueError(name)
        for i in range(nf, system.getNumForces()):
            system.getForce(i).setForceGroup(1)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261110)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos * u.nanometer)
        e = None
        if name != "base":
            e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261110)
        return ctx, e

    names = NAMES if not a.only else ["base"] + [n for n in NAMES if n in a.only and n != "base"]
    steps = {n: a.plumed_steps if n.startswith("plumed") else a.steps for n in names}
    ctxs, e0 = {}, {}
    for n in names:
        t = time.time()
        ctxs[n], e0[n] = build(n)
        ctxs[n].getIntegrator().step(min(a.warmup, steps[n]))
        ctxs[n].getState(getVelocities=True)
        log(f"built + warmup {n}: {time.time() - t:.1f} s" + ("" if e0[n] is None else f"; bias E at crd {e0[n]:.9g}"))
    for case in cases:
        es = {n: e0[n] for n in names if n != "base" and n.split("_")[1] == case}
        if len(es) < 2:
            continue
        ref = next(iter(es.values()))
        log(f"bias energy at crd, {case}: " + ", ".join(f"{n} {v:.9g}" for n, v in es.items()) +
            f"; max |dE| {max(abs(v - ref) for v in es.values()):.2e} kJ/mol")

    rng = random.Random(20261110)
    ms = {n: [] for n in names}
    for r in range(a.rounds):
        order = names[:]
        rng.shuffle(order)
        for n in order:
            ctx = ctxs[n]
            ctx.getState(getVelocities=True)
            t = time.perf_counter()
            ctx.getIntegrator().step(steps[n])
            ctx.getState(getVelocities=True)
            ms[n].append(1e3 * (time.perf_counter() - t) / steps[n])
        log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{n} {ms[n][-1]:.4f}" for n in names))
    boot = np.random.default_rng(20261110)
    base = np.array(ms["base"])
    summary = {}
    for n in names:
        x = np.array(ms[n])
        d = x - base
        bs = [float(np.mean(d[boot.integers(0, len(d), len(d))])) for _ in range(2000)]
        summary[n] = {"median_ms": float(np.median(x)), "overhead_ms": float(np.mean(d)),
                      "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "ms": ms[n],
                      "bias_energy_crd": e0[n]}
        log(f"{n:16s} median {np.median(x):.4f} ms/step  overhead {np.mean(d):+.4f} "
            f"[{summary[n]['ci95'][0]:+.4f}, {summary[n]['ci95'][1]:+.4f}]")
    with open(os.path.join(a.out, f"compare_{tag}.json"), "w") as fh:
        json.dump({"host": os.uname().nodename, "plumed_threads": threads, "precision": a.precision, "rounds": a.rounds,
                   "steps": a.steps, "plumed_steps": a.plumed_steps,
                   "W": len(water_o), "L": LS, "summary": summary}, fh, indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
