"""v8 (0.8.5: forces pair by pair in fixed point; LOCAL pairs on the list) vs v7 (0.8.4, per-row double sums): energy
equal up to rounding (the value path is unchanged except the LOCAL mask), forces to the fixed-point rounding (then float);
v8 list == all bitwise. q6w500 / q6w2000 / q4wp / lq6w500 / lq4wp, crd + 5 perturbed frames. Needs sm_120 (fulda)."""
import os, sys
sys.path[:0] = ["tests/molink", "tests", "src"]
import numpy as np, openmm as mm, openmm.app as app, openmm.unit as u
from test_molink_rmsd import _dhfr, _context, _eval
from om_sampling.runtime.molink_force import PathAMolink
from om_sampling.spec import BiasSpec, CVSpec
E = os.path.abspath("experiments/2026-11-13_steinhardt")
prm, pos0, box = _dhfr()
atoms = list(prm.topology.atoms())
wo = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
heavy = [a.index for a in atoms if a.element.symbol != "H" and a.residue.name not in ("WAT", "HOH", "Na+", "Cl-")][:1268]
sw = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}
cases = {"q6w500": (tuple(wo[:500]),), "q6w2000": (tuple(wo[:2000]),), "q4wp": (tuple(wo[:2000]), tuple(heavy)),
         "lq6w500": (tuple(wo[:500]),), "lq4wp": (tuple(wo[:2000]), tuple(heavy))}
LSW = {"local_r0": 0.35, "local_nn": 8, "local_cutoff_start": 0.42, "local_cutoff": 0.55}
rng = np.random.default_rng(3)
frames = [pos0] + [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(5)]
make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
for name, atoms_ in cases.items():
    kind = ("local_" if name.startswith("l") else "") + ("q4" if name.endswith("wp") else "q6")
    res = {}
    for mode in ("all", "list"):
        for tag in ("v7", "v8"):
            os.environ["OM_ES_MOLINK_MODULES"] = os.path.join(E, f"build_{tag}")
            s = make()
            PathAMolink([CVSpec("q", kind, atoms_, True, dict(sw, **(LSW if kind.startswith("local") else {})))], [BiasSpec("b", "harmonic", ("q",), {"kappa": [500.0], "at": [0.3]})],
                        s, prm.topology, force_group=1, readout_device="cpu", steinhardt_neighbor_list=(mode == "list"))
            ctx = _context(s, "mixed", True, box=box)
            ctx.setPositions(pos0 * u.nanometer); ctx.getState(getPositions=True)
            res[tag, mode] = [_eval(ctx, x) for x in frames]
            del ctx
        a, b = res["v7", mode], res["v8", mode]
        dE = max(abs(x[0] - y[0]) for x, y in zip(a, b))
        dF = max(np.abs(x[1] - y[1]).max() / np.abs(x[1]).max() for x, y in zip(a, b))
        print(f"{name:8s} {mode:4s}: v8 vs v7 max|dE| {dE:.2e} (E {b[0][0]:.6f}), max|dF|/max|F| {dF:.2e}", flush=True)
    same = sum(int(x[0] == y[0] and np.array_equal(x[1], y[1])) for x, y in zip(res["v8", "all"], res["v8", "list"]))
    print(f"{name:8s} v8 list vs all bitwise equal {same}/{len(frames)}", flush=True)
