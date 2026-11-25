"""PTP1B CV manifest (1120-03; docs/design_ptp1b_cv.md §2 / §3, user 2026-11-22 "往下走就行了" = P1-P6 as suggested).

Systems: experiments/2026-11-22_ptp1b_system/{closed,open} (residues 2-284; topology residue index = native - 2).
Writes, next to this script:
  manifest.yaml           every CV (symbolic "R:NAME" atoms, resolved against either start's topology) with its layer
  layer_C1..C5.yaml       api.Job / bench configs: system (closed start), the CVs of layers <= n, a weak harmonic on
                          each CV (frozen bias for bench B3: kappa 1, centre halfway between the two starts' values)
  manifest.json           per layer: CV count, atoms, unique pairs, dihedrals, frames, output dimension; every CV's value
                          at both starts; the state of each start under the paper's committor boxes (C1)
CV choices (design §2; P2 / P4 / P5 as suggested):
  C1 dwpd = D181 CA - C215 CA; rwpd = OPTIMAL RMSD of D181 / F182 N, CA, C to the 1SUG crystal, aligned on those six
     atoms themselves (the loop's internal deformation, as the paper's sub-Angstrom thresholds require).
  C2 the six PDFG backbone dihedrals, cos / sin of each (trig), Q266 chi1 / chi2.
  C3 contacts (r0 0.5 nm, nn 6, rational): every heavy-atom pair, one atom in each of {alpha3 187-200, alpha6 264-281},
     {WPD 177-185, alpha3}, {WPD, P loop 215-221 + Q loop 262-266}, closer than 0.6 nm at either start; plus the
     alpha3-alpha6 heavy-atom coordination (r0 0.5, nn 6).
  C4 cvpath over (P180 psi, D181 psi, F182 phi, G183 psi, dwpd), 10 frames linearly from the closed to the open start
     (angles along the shorter arc), coefficients (1, 1, 1, 1, 5 / nm), lambda = 2.3 / mean adjacent-frame D, s and z;
     pathmsd s / z over N, CA, C of 177-185 and 213-221, 10 frames from the closed start to the open start (Kabsch-
     aligned on those atoms), lambda = 2.3 / mean adjacent-frame MSD.
  C5 hydration of the active site: solute = heavy atoms of D181, C215 SG, P loop 216-221 backbone N, Q262 side chain;
     solvent = every water O; r_on 0.325, r_off 0.375 nm.
    PYTHONPATH=src:/home/ruigengji/molink python make_manifest.py      (CPU; openmm_dev)
"""
import json
import math
import os

import numpy as np
import openmm.app as app
import openmm.unit as u
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = os.path.join(HERE, "..", "2026-11-22_ptp1b_system")
CRYSTAL_1SUG = os.path.join(SYS, "pdb", "1SUG.pdb")
R = lambda native: native - 2                      # topology residue index
SHEET_1SUG = [(69, 74), (79, 84), (106, 109), (140, 149), (153, 162), (167, 176), (211, 214)]
ALPHA3, ALPHA6, WPD, PLOOP, QLOOP = (187, 200), (264, 281), (177, 185), (215, 221), (262, 266)
PDFG = [("p180psi", "psi", 180), ("d181phi", "phi", 181), ("d181psi", "psi", 181), ("f182phi", "phi", 182),
        ("f182psi", "psi", 182), ("g183psi", "psi", 183)]
PATH_DIH = ["p180psi", "d181psi", "f182phi", "g183psi"]


def load(state):
    pdb = app.PDBFile(os.path.join(SYS, state, "start.pdb"))
    x = np.asarray(pdb.positions.value_in_unit(u.nanometer))
    box = np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    return pdb.topology, x, box


def crystal_xyz(names):
    """1SUG crystal coordinates (nm) of (native residue, atom name), altloc blank / A."""
    xyz = {}
    for line in open(CRYSTAL_1SUG):
        if line.startswith("ATOM") and line[21] == "A" and line[16] in " A":
            xyz[(int(line[22:26]), line[12:16].strip())] = [float(line[30:38]) / 10, float(line[38:46]) / 10,
                                                            float(line[46:54]) / 10]
    return np.array([xyz[k] for k in names])


def heavy(top, lo, hi, names=None):
    res = list(top.residues())
    out = []
    for n in range(lo, hi + 1):
        for a in res[R(n)].atoms():
            if a.element.symbol != "H" and (names is None or a.name in names):
                out.append((n, a.name, a.index))
    return out


def kabsch(P, Q):
    """Q aligned onto P (both n x 3)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (Q - qc).T @ (P - pc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    return (Q - qc) @ (U @ D @ Vt) + pc


def main():
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    tops, xs, boxes = {}, {}, {}
    for s in ("closed", "open"):
        tops[s], xs[s], boxes[s] = load(s)
    top = tops["closed"]
    masses = None
    cvs, layer = [], {}

    def add(lay, cv):
        cvs.append(cv)
        layer[cv["name"]] = lay

    # ---- C1
    add("C1", {"name": "dwpd", "kind": "distance", "atoms": [f"{R(181)}:CA", f"{R(215)}:CA"]})
    # the paper's "deformation within the loop" (sub-Angstrom thresholds 0.269 / 0.590 A): the six atoms optimally
    # aligned on themselves (2026-11-22: first version aligned on the core and gave 0.5 nm for the open start)
    loop = [(n, a) for n in (181, 182) for a in ("N", "CA", "C")]
    add("C1", {"name": "rwpd", "kind": "rmsd", "atoms": [f"{R(n)}:{a}" for n, a in loop], "type": "optimal",
               "reference": crystal_xyz(loop).tolist()})
    # ---- C2
    for name, kind, n in PDFG:
        add("C2", {"name": name, "kind": "torsion", "atoms": f"{kind}:{R(n)}"})
    for name, _, _ in PDFG:
        add("C2", {"name": f"c{name}", "kind": "trig", "args": [name], "function": "cos"})
        add("C2", {"name": f"s{name}", "kind": "trig", "args": [name], "function": "sin"})
    q = R(266)
    add("C2", {"name": "q266chi1", "kind": "torsion", "atoms": [f"{q}:N", f"{q}:CA", f"{q}:CB", f"{q}:CG"]})
    add("C2", {"name": "q266chi2", "kind": "torsion", "atoms": [f"{q}:CA", f"{q}:CB", f"{q}:CG", f"{q}:CD"]})
    # ---- C3
    pairs = set()
    for (a_lo, a_hi), groups in ((ALPHA3, [ALPHA6]), (WPD, [ALPHA3, PLOOP, QLOOP])):
        A = heavy(top, a_lo, a_hi)
        for g_lo, g_hi in groups:
            B = heavy(top, g_lo, g_hi)
            for na, an, ia in A:
                for nb, bn, ib in B:
                    if abs(na - nb) < 2:
                        continue
                    if min(np.linalg.norm(xs[s][ia] - xs[s][ib]) for s in ("closed", "open")) < 0.6:
                        pairs.add(((na, an), (nb, bn)))
    pairs = sorted(pairs)
    add("C3", {"name": "cnet", "kind": "contacts", "atoms": [[f"{R(a[0])}:{a[1]}", f"{R(b[0])}:{b[1]}"] for a, b in pairs],
               "r0": 0.5, "nn": 6})
    add("C3", {"name": "a3a6", "kind": "coordination",
               "atoms": [[f"{R(n)}:{a}" for n, a, _ in heavy(top, *ALPHA3)], [f"{R(n)}:{a}" for n, a, _ in heavy(top, *ALPHA6)]],
               "r0": 0.5, "nn": 6})
    # ---- C4 (frames from the two starts)
    base = config_from_dict({"cvs": [c for c in cvs if layer[c["name"]] in ("C1", "C2")]})
    vals = {s: evaluate(resolve(base.cvs, tops[s], len(xs[s])), xs[s], boxes[s], _masses(s)) for s in ("closed", "open")}
    args = PATH_DIH + ["dwpd"]
    v0 = np.array([vals["closed"][a] for a in args])
    v1 = np.array([vals["open"][a] for a in args])
    dv = v1 - v0
    dv[:4] = (dv[:4] + math.pi) % (2 * math.pi) - math.pi      # shorter arc
    K = 10
    frames = [v0 + dv * t for t in np.linspace(0, 1, K)]
    frames = [[(f[j] + math.pi) % (2 * math.pi) - math.pi if j < 4 else f[j] for j in range(5)] for f in frames]
    coef = [1.0, 1.0, 1.0, 1.0, 5.0]
    step = (np.array(coef) * dv / (K - 1)) ** 2
    lam = 2.3 / float(step.sum())
    for comp in ("s", "z"):
        add("C4", {"name": f"pdfg{comp}", "kind": "cvpath", "args": args, "frames": [list(map(float, f)) for f in frames],
                   "coefficients": coef, "lambda": lam, "component": comp})
    pm_atoms = [(n, a) for lo, hi in (WPD, (213, 221)) for n in range(lo, hi + 1) for a in ("N", "CA", "C")]
    idx = {s: [_index(tops[s], n, a) for n, a in pm_atoms] for s in ("closed", "open")}
    P0 = xs["closed"][idx["closed"]]
    P1 = kabsch(P0, xs["open"][idx["open"]])
    # rounded to 1e-4 nm (= the 0.001 A of a PDB file): PLUMED reads the frames from a PDB, so both legs then use the
    # same references (unrounded frames gave pms 5e-5 off PLUMED at lambda 5665 nm^-2, 2026-11-22 bench C4)
    pframes = [np.round(P0 + (P1 - P0) * t, 4).tolist() for t in np.linspace(0, 1, K)]
    msd = float(((P1 - P0) ** 2).sum(1).mean()) / (K - 1) ** 2
    for comp in ("s", "z"):
        add("C4", {"name": f"pm{comp}", "kind": "pathmsd", "atoms": [f"{R(n)}:{a}" for n, a in pm_atoms],
                   "frames": pframes, "lambda": 2.3 / msd, "component": comp})
    # ---- C5
    solute = ([f"{R(181)}:{a}" for _, a, _ in heavy(top, 181, 181)] + [f"{R(215)}:SG"]
              + [f"{R(n)}:N" for n in range(216, 222)] + [f"{R(262)}:{a}" for a in ("CB", "CG", "CD", "OE1", "NE2")])
    water_o = [a.index for a in top.atoms() if a.residue.name == "HOH" and a.name == "O"]
    add("C5", {"name": "hydas", "kind": "hydration", "atoms": [water_o, solute], "r_on": 0.325, "r_off": 0.375})

    # ---- evaluate everything at both starts, write files
    cfg = config_from_dict({"cvs": cvs})
    out = {"cvs": {}, "layers": {}, "states": {}, "lambda_cvpath": lam, "lambda_pathmsd": 2.3 / msd}
    allv = {}
    for s in ("closed", "open"):
        rc = resolve(cfg.cvs, tops[s], len(xs[s]))
        allv[s] = evaluate(rc, xs[s], boxes[s], _masses(s))
    for c in cvs:
        out["cvs"][c["name"]] = {"layer": layer[c["name"]], "kind": c["kind"],
                                 "closed": allv["closed"][c["name"]], "open": allv["open"][c["name"]]}
    rc = {c.name: c for c in resolve(cfg.cvs, top, len(xs["closed"]))}
    for lay in ("C1", "C2", "C3", "C4", "C5"):
        names = [n for n in layer if layer[n] == lay]
        atoms = set()
        for n in names:
            for e in rc[n].atoms:
                for a in (e if isinstance(e, tuple) else (e,)):
                    atoms.add(a)
        out["layers"][lay] = {"cvs": len(names), "atoms": len(atoms),
                              "pairs": sum(len(rc[n].atoms) for n in names if rc[n].kind == "contacts")
                              + sum(len(rc[n].atoms[0]) * len(rc[n].atoms[1]) for n in names
                                    if rc[n].kind in ("coordination", "hydration")),
                              "dihedrals": sum(1 for n in names if rc[n].kind == "torsion"),
                              "frames": sum(len(rc[n].parameters["frames"]) for n in names
                                            if rc[n].kind in ("cvpath", "pathmsd")),
                              "outputs": len(names)}
    for s in ("closed", "open"):
        d, r = allv[s]["dwpd"], allv[s]["rwpd"]
        out["states"][s] = ("closed" if d < 0.8689 and r < 0.0269 else "open" if d > 1.0075 and r > 0.0590
                            else "between")
    json.dump(out, open(os.path.join(HERE, "manifest.json"), "w"), indent=1)
    yaml.safe_dump({"cvs": [dict(c, layer=layer[c["name"]]) for c in cvs]}, open(os.path.join(HERE, "manifest.yaml"), "w"),
                   sort_keys=False, width=200)
    system = {"loader": "openmm_xml", "system": os.path.abspath(os.path.join(SYS, "closed", "system.xml")),
              "pdb": os.path.abspath(os.path.join(SYS, "closed", "start.pdb"))}
    order = ["C1", "C2", "C3", "C4", "C5"]
    for k, lay in enumerate(order):
        sub = [c for c in cvs if order.index(layer[c["name"]]) <= k]
        names = [c["name"] for c in sub]
        # centre between the two starts (plus 0.1 max(1, |v|) where they agree), so every CV carries a force at the
        # closed start (a centre at the start's own values gave zero bias force: a parity that checks nothing)
        at = []
        for n in names:
            a, b = float(allv["closed"][n]), float(allv["open"][n])
            at.append(0.5 * (a + b) if abs(b - a) > 1e-3 * max(1.0, abs(a)) else a + 0.1 * max(1.0, abs(a)))
        biases = [{"name": "frz", "kind": "harmonic", "cvs": names, "kappa": [1.0] * len(names), "at": at}]
        cfgd = {"system": system, "cvs": sub, "biases": biases,
                "run": {"platform": "CUDA", "precision": "mixed", "segment_steps": 500, "temperature_K": 310,
                        "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261122}}
        yaml.safe_dump(cfgd, open(os.path.join(HERE, f"layer_{lay}.yaml"), "w"), sort_keys=False, width=200)
    print(json.dumps({"layers": out["layers"], "states": out["states"],
                      "C1": {s: (allv[s]["dwpd"], allv[s]["rwpd"]) for s in ("closed", "open")}}, indent=1))


def _index(top, native, name):
    return next(a.index for a in list(top.residues())[R(native)].atoms() if a.name == name)


_MASS = {}


def _masses(state):
    if state not in _MASS:
        import openmm as mm
        sysx = mm.XmlSerializer.deserialize(open(os.path.join(SYS, state, "system.xml")).read())
        _MASS[state] = np.array([sysx.getParticleMass(i).value_in_unit(u.dalton) for i in range(sysx.getNumParticles())])
    return _MASS[state]


if __name__ == "__main__":
    main()
