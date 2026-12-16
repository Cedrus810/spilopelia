"""Build a solvated System from a raw PDB with OpenMM's Modeller (2026-12-16, TODOLIST 1215 H92).

    PYTHONPATH=src python -m om_sampling.runtime.build IN.pdb OUTDIR [--forcefield amber14-all.xml,amber14/tip3p.xml]
        [--add-hydrogens --ph 7.0] [--padding-nm 1.0 | --box-nm 4.0] [--ionic-strength-M 0.15]
        [--water-model tip3p] [--positive-ion Na+] [--negative-ion Cl-] [--no-neutralize]
        [--nonbonded-method PME] [--cutoff-nm 0.9] [--constraints HBonds]

Steps (Modeller): optional addHydrogens(force field, pH); existing waters are kept; addSolvent with
either a padding around the solute (cubic box, --padding-nm) or a fixed cubic box (--box-nm), the water model, ions to
neutralize (unless --no-neutralize) plus --ionic-strength-M; then ForceField.createSystem. Output OUTDIR:
solvated.pdb (topology, positions, box), system.xml (XmlSerializer), build.json (atom / residue / water / ion counts,
box, options). Modeller draws the waters replaced by ions (and some added hydrogens) from Python's `random`; it is
seeded with --seed (default 1) before each step, so a build is reproducible for the same inputs and seed. Next: runtime.prep with `system: {loader: openmm_xml, system: OUTDIR/system.xml, pdb:
OUTDIR/solvated.pdb}` (or loader forcefield on solvated.pdb). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def run(pdb_in, outdir, forcefield=("amber14-all.xml", "amber14/tip3p.xml"), add_hydrogens=False, ph=7.0,
        padding_nm=1.0, box_nm=None, ionic_strength=0.0, water_model="tip3p", positive_ion="Na+", negative_ion="Cl-",
        neutralize=True, nonbonded_method="PME", cutoff_nm=0.9, constraints="HBonds", seed=1) -> dict:
    import random
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    pdb = app.PDBFile(pdb_in)
    ff = app.ForceField(*forcefield)
    m = app.Modeller(pdb.topology, pdb.positions)
    if add_hydrogens:
        random.seed(seed)
        m.addHydrogens(ff, pH=ph)
    kw = {"model": water_model, "ionicStrength": ionic_strength * u.molar, "positiveIon": positive_ion,
          "negativeIon": negative_ion, "neutralize": neutralize}
    if box_nm is not None:
        kw["boxSize"] = mm.Vec3(box_nm, box_nm, box_nm) * u.nanometer
    else:
        kw["padding"] = padding_nm * u.nanometer
    random.seed(seed)                                   # Modeller picks the waters it replaces by ions (and some
    m.addSolvent(ff, **kw)                              # hydrogen positions) with Python's random module
    methods = {"PME": app.PME, "CutoffPeriodic": app.CutoffPeriodic, "LJPME": app.LJPME}
    cons = {"HBonds": app.HBonds, "HAngles": app.HAngles, "AllBonds": app.AllBonds, "none": None}
    system = ff.createSystem(m.topology, nonbondedMethod=methods[nonbonded_method],
                             nonbondedCutoff=cutoff_nm * u.nanometer, constraints=cons[constraints])
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "solvated.pdb"), "w") as fh:
        app.PDBFile.writeFile(m.topology, m.positions, fh, keepIds=True)
    with open(os.path.join(outdir, "system.xml"), "w") as fh:
        fh.write(mm.XmlSerializer.serialize(system))
    names = [r.name for r in m.topology.residues()]
    box = m.topology.getPeriodicBoxVectors()
    out = {"atoms": m.topology.getNumAtoms(), "residues": len(names),
           "waters": sum(n in ("HOH", "WAT") for n in names),
           "ions": {n: names.count(n) for n in sorted(set(names)) if n in ("NA", "CL", "K", "Na+", "Cl-", "K+")},
           "box_nm": [[float(x) for x in v.value_in_unit(u.nanometer)] for v in box],
           "options": {"forcefield": list(forcefield), "add_hydrogens": add_hydrogens, "ph": ph,
                       "padding_nm": padding_nm if box_nm is None else None, "box_nm": box_nm,
                       "ionic_strength_M": ionic_strength, "water_model": water_model, "neutralize": neutralize,
                       "nonbonded_method": nonbonded_method, "cutoff_nm": cutoff_nm, "constraints": constraints,
                       "seed": seed}}
    with open(os.path.join(outdir, "build.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pdb")
    ap.add_argument("outdir")
    ap.add_argument("--forcefield", default="amber14-all.xml,amber14/tip3p.xml")
    ap.add_argument("--add-hydrogens", action="store_true")
    ap.add_argument("--ph", type=float, default=7.0)
    ap.add_argument("--padding-nm", type=float, default=1.0)
    ap.add_argument("--box-nm", type=float, default=None)
    ap.add_argument("--ionic-strength-M", type=float, default=0.0)
    ap.add_argument("--water-model", default="tip3p")
    ap.add_argument("--positive-ion", default="Na+")
    ap.add_argument("--negative-ion", default="Cl-")
    ap.add_argument("--no-neutralize", action="store_true")
    ap.add_argument("--nonbonded-method", default="PME")
    ap.add_argument("--cutoff-nm", type=float, default=0.9)
    ap.add_argument("--constraints", default="HBonds")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    r = run(a.pdb, a.outdir, tuple(a.forcefield.split(",")), a.add_hydrogens, a.ph, a.padding_nm, a.box_nm,
            a.ionic_strength_M, a.water_model, a.positive_ion, a.negative_ion, not a.no_neutralize,
            a.nonbonded_method, a.cutoff_nm, a.constraints, a.seed)
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
