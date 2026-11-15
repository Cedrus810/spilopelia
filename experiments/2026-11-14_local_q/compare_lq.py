"""2026-11-14 copy for A6 step 2 (docs/design_steinhardt.md §6, L-V5; user "可以"): adds lq6w500 / lq6w2000 / lq6wall = local_q6
over the first 500 / 2000 / all 7023 water oxygens (q~ switch as below; LOCAL switch r0 0.35, nn 8, cutoff 0.42 -> 0.55 nm; module
0.8.4, LOCAL pairs all pairs). Original docstring:
MOLINK Steinhardt q4 / q6 (ost_geom_bias 0.8.2 cv_kind 13, A6 of docs/design_molink_leg.md §3.2) vs TorchForce path
A, all pairs (molinkA) and on molink's neighbor list (molinkL, module 0.8.3): copy of
experiments/2026-11-11_molink_pathmsd/compare_path.py (same method: DHFR, all contexts side by side,
shuffled rounds, paired overhead vs base, bootstrap 95 %). No openmm-plumed leg: plumed_portable has no symfunc module
(experiments/2026-11-13_steinhardt/probe_portable.log) and PLUMED is not rebuilt (user 2026-11-10). Cases (switch r0 0.30,
nn 6, cutoff 0.35 -> 0.42 nm; harmonic): q6w500 / q6w2000 = q6 over the first 500 / 2000 water oxygens (one group;
2.5e5 / 4e6 pairs, every pair evaluated: no neighbour list), q4wp = q4 with 2000 water oxygens as centres and the protein
heavy atoms as neighbours. Env: OM_ES_MOLINK_BUILD, OM_ES_MOLINK_MODULES. Not resumable (minutes).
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
P10 = os.path.join(ROOT, "experiments", "2026-10-30_openmm_plumed")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(P10, "build_portable", "python")]

COORD_N = (30, 100, 316, 634)
CASES = ("q6w500", "q6w2000", "q4wp", "lq6w500", "lq6w2000", "lq6wall")
NAMES = ["base"] + [f"{k}_{c}" + ("_g1" if k == "torchA" else "") for c in CASES for k in ("torchA", "molinkA", "molinkL")]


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

    water_o = [x.index for x in topology.atoms() if x.residue.name in ("WAT", "HOH") and x.element.symbol == "O"]
    sw = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}
    harm = lambda name, at, k: [BiasSpec("b", "harmonic", (name,), {"kappa": [k], "at": [at]})]
    cases = {"q6w500": ([CVSpec("q6w500", "q6", (tuple(water_o[:500]),), True, dict(sw))], harm("q6w500", 0.3, 500.0)),
             "q6w2000": ([CVSpec("q6w2000", "q6", (tuple(water_o[:2000]),), True, dict(sw))],
                         harm("q6w2000", 0.3, 500.0)),
             "q4wp": ([CVSpec("q4wp", "q4", (tuple(water_o[:2000]), tuple(heavy)), True, dict(sw))],
                      harm("q4wp", 0.3, 500.0))}
    lsw = dict(sw, local_r0=0.35, local_nn=8, local_cutoff_start=0.42, local_cutoff=0.55)
    for n_w in (500, 2000, len(water_o)):
        cases[f"lq6w{n_w}" if n_w < len(water_o) else "lq6wall"] = ([CVSpec(f"lq6w{n_w}" if n_w < len(water_o) else "lq6wall", "local_q6", (tuple(water_o[:n_w]),), True, dict(lsw))],
                               harm(f"lq6w{n_w}" if n_w < len(water_o) else "lq6wall", 0.3, 500.0))
    log(f"q6: {len(water_o)} water oxygens available; q4wp neighbours: {len(heavy)} protein heavy atoms")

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
        elif kind == "molinkA":
            from om_sampling.runtime.molink_force import PathAMolink
            cvs, biases = cases[case]
            PathAMolink(cvs, biases, system, topology)
        elif kind == "molinkL":                       # 0.8.3: the same CV on molink's neighbor list
            from om_sampling.runtime.molink_force import PathAMolink
            cvs, biases = cases[case]
            PathAMolink(cvs, biases, system, topology, steinhardt_neighbor_list=True)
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
        integ.setRandomNumberSeed(20261111)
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
