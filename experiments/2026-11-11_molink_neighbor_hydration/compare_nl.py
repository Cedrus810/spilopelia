"""Hydration on molink's neighbor list vs all pairs, RTX 5090 (molink design step 4: "用表 vs 现在的全部对，并单独计转换的耗时";
user 2026-11-10 "搞起来"). Method of compare_hyd.py (DHFR 23,558 atoms, mixed, all Contexts side by side, shuffled rounds,
paired overhead vs base, bootstrap 95 %). W = 7023 water oxygens, solute = first L protein heavy atoms of residues 20..,
r_on 0.325, r_off 0.375, harmonic kappa 1 at 10. Legs per L:
  all_hL   all pairs (module 0.7.0, hyd_list 0, no neighbor list declared)
  list_hL  neighbor list (hyd_list 1, MOLINKForce.addNeighborList)
  decl_hL  the list declared (molink converts it every step) but the module evaluates all pairs (hyd_list 0):
           decl - all = the runtime's conversion (and its empty interaction), list - decl = what the list saves in the module
Env: OM_ES_MOLINK_BUILD (molink np- build), OM_ES_MOLINK_MODULES (0.7.0). Not resumable (minutes).
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src")]
LS = (25, 64, 256)
NAMES = ["base"] + [f"{k}_h{L}" for L in LS for k in ("all", "list", "decl")]

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--warmup", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
logf = open(os.path.join(a.out, "compare.log"), "a")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    print(line, file=logf, flush=True)


import openmm as mm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402
import openmmtools  # noqa: E402

from om_sampling.runtime.molink_force import PathAMolink  # noqa: E402
from om_sampling.spec import BiasSpec, CVSpec  # noqa: E402

data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
pos = np.array(crd.positions.value_in_unit(u.nanometer))
box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
atoms = list(prm.topology.atoms())
water_o = [x.index for x in atoms if x.residue.name in ("WAT", "HOH") and x.element.symbol == "O"]
heavy = [x.index for x in atoms if x.residue.index >= 20 and x.residue.name not in ("WAT", "HOH", "Na+", "Cl-")
         and x.element is not None and x.element.symbol != "H"]
plat = mm.Platform.getPlatformByName("CUDA")
log(f"START dhfr: {len(atoms)} atoms, W = {len(water_o)}, L = {LS}; host {os.uname().nodename}; openmm {mm.__version__}; "
    f"rounds {a.rounds} x {a.steps}, warmup {a.warmup}; molink {os.environ.get('OM_ES_MOLINK_BUILD')}; modules "
    f"{os.environ.get('OM_ES_MOLINK_MODULES')}")


def build(name):
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    nf = system.getNumForces()
    if name != "base":
        kind, case = name.split("_")
        L = int(case[1:])
        cvs = [CVSpec(case, "hydration", (tuple(water_o), tuple(heavy[:L])), True, {"r_on": 0.325, "r_off": 0.375})]
        biases = [BiasSpec("b", "harmonic", (case,), {"kappa": [1.0], "at": [10.0]})]
        pa = PathAMolink(cvs, biases, system, prm.topology, hydration_neighbor_list=(kind != "all"))
        if kind == "decl":                     # keep the declared list, let the module evaluate all pairs
            cfg = dict(pa.module_config, hyd_list=[0] * len(pa.module_config["hyd_list"]))
            pa.force.setModuleConfig(json.dumps(cfg))
    for i in range(nf, system.getNumForces()):
        system.getForce(i).setForceGroup(1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261111)
    ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos * u.nanometer)
    e = None
    if name != "base":
        e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261111)
    return ctx, e


ctxs, e0 = {}, {}
for n in NAMES:
    t = time.time()
    ctxs[n], e0[n] = build(n)
    ctxs[n].getIntegrator().step(a.warmup)
    ctxs[n].getState(getVelocities=True)
    log(f"built + warmup {n}: {time.time() - t:.1f} s" + ("" if e0[n] is None else f"; bias E at crd {e0[n]!r}"))
for L in LS:
    es = [e0[f"{k}_h{L}"] for k in ("all", "list", "decl")]
    log(f"bias E at crd, L = {L}: all / list / decl bitwise equal: {es[0] == es[1] == es[2]}")
rng = random.Random(20261111)
ms = {n: [] for n in NAMES}
for r in range(a.rounds):
    order = NAMES[:]
    rng.shuffle(order)
    for n in order:
        ctx = ctxs[n]
        ctx.getState(getVelocities=True)
        t = time.perf_counter()
        ctx.getIntegrator().step(a.steps)
        ctx.getState(getVelocities=True)
        ms[n].append(1e3 * (time.perf_counter() - t) / a.steps)
    log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{n} {ms[n][-1]:.4f}" for n in NAMES))
boot = np.random.default_rng(20261111)
base = np.array(ms["base"])
summary = {}
for n in NAMES:
    x = np.array(ms[n])
    d = x - base
    bs = [float(np.mean(d[boot.integers(0, len(d), len(d))])) for _ in range(2000)]
    summary[n] = {"median_ms": float(np.median(x)), "overhead_ms": float(np.mean(d)),
                  "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "ms": ms[n],
                  "bias_energy_crd": e0[n]}
    log(f"{n:10s} median {np.median(x):.4f} ms/step  overhead {np.mean(d):+.4f} "
        f"[{summary[n]['ci95'][0]:+.4f}, {summary[n]['ci95'][1]:+.4f}]")
with open(os.path.join(a.out, "compare.json"), "w") as fh:
    json.dump({"host": os.uname().nodename, "rounds": a.rounds, "steps": a.steps, "W": len(water_o), "L": LS,
               "summary": summary}, fh, indent=1)
log("DONE")
