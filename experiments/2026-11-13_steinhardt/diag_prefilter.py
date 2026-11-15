"""The float prefilter (build_v4) must not change any number: q6w500 / q6w2000 / q4wp (as compare_st.py), all pairs and
list mode, build_v3 vs build_v4 on the crd structure and 5 perturbed frames: energy and forces bitwise equal."""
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
cases = {"q6w500": (tuple(wo[:500]),), "q6w2000": (tuple(wo[:2000]),), "q4wp": (tuple(wo[:2000]), tuple(heavy))}
rng = np.random.default_rng(3)
frames = [pos0] + [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(5)]
make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
for name, atoms_ in cases.items():
    kind = "q4" if name == "q4wp" else "q6"
    for mode in ("all", "list"):
        res = {}
        for tag in ("v3", "v4"):
            os.environ["OM_ES_MOLINK_MODULES"] = os.path.join(E, f"build_{tag}")
            s = make()
            PathAMolink([CVSpec("q", kind, atoms_, True, dict(sw))], [BiasSpec("b", "harmonic", ("q",), {"kappa": [500.0], "at": [0.3]})],
                        s, prm.topology, force_group=1, readout_device="cpu", steinhardt_neighbor_list=(mode == "list"))
            ctx = _context(s, "mixed", True, box=box)
            ctx.setPositions(pos0 * u.nanometer); ctx.getState(getPositions=True)
            res[tag] = [_eval(ctx, x) for x in frames]
            del ctx
        same = sum(int(a[0] == b[0] and np.array_equal(a[1], b[1])) for a, b in zip(res["v3"], res["v4"]))
        print(f"{name:8s} {mode:4s}: v3 vs v4 bitwise equal {same}/{len(frames)}; E {res['v4'][0][0]:.6f}", flush=True)
