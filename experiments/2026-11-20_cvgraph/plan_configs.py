"""CG-0 / CG-V0 (docs/design_cvgraph.md §2.4, §4): the CVGraph plan report on the four DHFR test configurations, before
any sharing is implemented. CPU only (resolve + count; no Context). Writes plan_configs.json next to this script.
  A  phi/psi-like backbone torsions + upper/lower walls (static) + WT-MetaD table on the same CVs   -> S1
  B  12 coordination CVs between overlapping residue windows + one contacts map                     -> S2
  C  rmsd (squared and not) on the same CA reference + a pathmsd s / z on frames that include it   -> S4
  D  nested combine over distance / torsion / coordination (as tests/molink/test_molink_cvgraph.py) -> S6
PYTHONPATH=src:tests python experiments/2026-11-20_cvgraph/plan_configs.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "molink"))

from om_sampling.cv.selection import resolve           # noqa: E402
from om_sampling.cvgraph import plan, summary          # noqa: E402
from om_sampling.spec import BiasSpec, CVSpec          # noqa: E402
from test_molink_rmsd import _dhfr                     # noqa: E402

prm, pos0, box = _dhfr()
atoms = list(prm.topology.atoms())
res = lambda lo, hi, heavy=True: tuple(a.index for a in atoms if lo <= a.residue.index < hi
                                       and (not heavy or a.element.symbol != "H"))
bb = lambda r: tuple(a.index for a in atoms if a.residue.index == r and a.name in ("N", "CA", "C"))
ca = lambda lo, hi: tuple(a.index for a in atoms if lo <= a.residue.index < hi and a.name == "CA")
N = len(atoms)


def torsions(first, n):
    """n consecutive backbone-like torsions over residues first.. (one atom per residue: N, CA, C, next N)."""
    out = []
    for r in range(first, first + n):
        n_, ca_, c_ = bb(r)
        n2 = bb(r + 1)[0]
        out.append(CVSpec(f"t{r}", "torsion", (n_, ca_, c_, n2), True, {}))
    return out


configs = {}
# A: walls + MetaD on the same torsions
ta = torsions(40, 2)
configs["A_walls_metad"] = (ta, [
    BiasSpec("uw", "upper_wall", tuple(c.name for c in ta), {"kappa": [100.0, 100.0], "at": [2.5, 2.5]}),
    BiasSpec("lw", "lower_wall", tuple(c.name for c in ta), {"kappa": [100.0, 100.0], "at": [-2.5, -2.5]}),
    BiasSpec("m", "metad", tuple(c.name for c in ta), {"sigma": [0.3, 0.3], "height": 1.0, "pace": 500,
                                                       "biasfactor": 6.0, "temperature": 300.0,
                                                       "grid_min": [-np.pi, -np.pi], "grid_max": [np.pi, np.pi],
                                                       "grid_bin": [60, 60]})])
# B: overlapping coordination windows (residue windows of 4 sliding by 1 against a fixed pocket) + a contacts map
pocket = res(90, 96)
cb = [CVSpec(f"co{k}", "coordination", (res(60 + k, 64 + k), pocket), True, {"r0": 0.45, "nn": 6}) for k in range(12)]
pairs = [(i, j) for i in res(60, 66)[:20] for j in pocket[:10] if i != j]
cb.append(CVSpec("cmap", "contacts", tuple(pairs), True, {"r0": 0.45, "nn": 6, "weights": [1.0] * len(pairs)}))
configs["B_overlapping_pairs"] = (cb, [BiasSpec("h", "harmonic", tuple(c.name for c in cb),
                                                {"kappa": [1.0] * len(cb), "at": [5.0] * len(cb)})])
# C: rmsd squared / not on the same reference + pathmsd including that frame
ref = pos0[list(ca(0, 40))]
fr2 = ref + 0.05
cc = [CVSpec("r", "rmsd", ca(0, 40), True, {"reference": ref, "type": "optimal", "squared": False}),
      CVSpec("r2", "rmsd", ca(0, 40), True, {"reference": ref, "type": "optimal", "squared": True}),
      CVSpec("ps", "pathmsd", ca(0, 40), True, {"frames": [ref, fr2, fr2 + 0.05], "lambda": 50.0, "component": "s"}),
      CVSpec("pz", "pathmsd", ca(0, 40), True, {"frames": [ref, fr2, fr2 + 0.05], "lambda": 50.0, "component": "z"})]
configs["C_msd"] = (cc, [BiasSpec("h", "harmonic", ("r", "r2", "ps", "pz"),
                                  {"kappa": [10.0] * 4, "at": [0.1, 0.01, 1.5, 0.0]})])
# D: nested combine
cd = [CVSpec("dcom", "distance", (res(10, 11, False), res(60, 61, False)), True, {}),
      CVSpec("tor", "torsion", (bb(40), bb(41), bb(42), bb(43)), True, {}),
      CVSpec("coord", "coordination", (res(70, 71), res(72, 73)), True, {"r0": 0.5, "nn": 6}),
      CVSpec("c1", "combine", (), True, {"args": ["dcom", "tor"]}),
      CVSpec("c2", "combine", (), True, {"args": ["c1", "coord"]}),
      CVSpec("c3", "combine", (), True, {"args": ["c2", "c1"]})]
configs["D_nested_combine"] = (cd, [BiasSpec("h", "harmonic", ("c3", "c1"), {"kappa": [1.0, 1.0], "at": [0.0, 0.0]})])

out = {}
for name, (cvs, biases) in configs.items():
    try:
        rcvs = resolve(cvs, prm.topology, N)
    except Exception as e:              # report, keep going
        print(f"== {name}: resolve failed: {e}")
        continue
    p = plan(rcvs, biases, True)
    out[name] = p
    print(f"== {name}\n{summary(p)}")
with open(os.path.join(HERE, "plan_configs.json"), "w") as f:
    json.dump(out, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
