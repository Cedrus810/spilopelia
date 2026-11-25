"""PTP1B systems for 1120-02 (docs/design_ptp1b_cv.md §1, §3 P1 / P3 / P6; user 2026-11-22 "往下走就行了").

Follows Yeh et al. 2023 (JCIM, DOI 10.1021/acs.jcim.3c00286) Methods where OpenMM can: closed = 1SUG, open = 2CM2, both
cut to residues 2-284 (native = author numbering), histidines HIE, TIP3P, 0.15 M NaCl neutralizing, 8 nm cubic box.
Differences (recorded, design P3 / P6): force field amber99sbildn.xml (OpenMM; the paper's Amber99SB*-ILDN "*" backbone
correction is not in OpenMM), ion parameters of OpenMM's tip3p.xml (not Aqvist), no SBL restraints, charged termini.
Steps per start: altloc A, waters / heterogens dropped, residues outside 2-284 dropped, PDBFixer adds missing atoms (2CM2:
G283 backbone, the missing residue 284 from SEQRES, OXT), Modeller adds hydrogens (pH 7, HIS -> HIE) and solvent, CPU
minimization (tolerance 10 kJ/mol/nm, 2000 steps). Output per start in <here>/<state>/: start.pdb (minimized, with box),
system.xml, residues.json (topology residue index -> native number / name), build.json (counts, energies).
    python build_system.py      (openmm_dev; CPU only)
"""
import json
import os
import sys

import openmm as mm
import openmm.app as app
import openmm.unit as u
from pdbfixer import PDBFixer

HERE = os.path.dirname(os.path.abspath(__file__))
STARTS = {"closed": "1SUG", "open": "2CM2"}
FIRST, LAST = 2, 284
BOX_NM = 8.0


def trimmed_pdb(pdb_id: str) -> str:
    """ATOM records of chain A, residues FIRST..LAST, altloc blank / A; SEQRES kept for PDBFixer."""
    out = []
    for line in open(os.path.join(HERE, "pdb", f"{pdb_id}.pdb")):
        if line.startswith("SEQRES"):
            out.append(line)
        elif line.startswith("ATOM") and line[21] == "A" and line[16] in " A":
            if FIRST <= int(line[22:26]) <= LAST:
                out.append(line[:16] + " " + line[17:])
    out.append("END\n")
    p = os.path.join(HERE, "pdb", f"{pdb_id}_2-284.pdb")
    open(p, "w").writelines(out)
    return p


def build(state: str, pdb_id: str) -> dict:
    d = os.path.join(HERE, state)
    os.makedirs(d, exist_ok=True)
    fixer = PDBFixer(filename=trimmed_pdb(pdb_id))
    fixer.findMissingResidues()
    # keep only residues up to LAST at the C-terminal gap (2CM2 ends at 283: residue 284 from SEQRES); none at N
    chain = list(fixer.topology.chains())[0]
    nres = len(list(chain.residues()))
    last_num = int(list(chain.residues())[-1].id)
    keep = {}
    for (ci, pos), names in fixer.missingResidues.items():
        if pos == nres and last_num < LAST:
            keep[(ci, pos)] = names[:LAST - last_num]
        elif 0 < pos < nres:
            keep[(ci, pos)] = names                      # internal gaps (none expected)
    fixer.missingResidues = keep
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    missing = {f"{r.name}{r.id}": [a.name for a in atoms] for r, atoms in fixer.missingAtoms.items()}
    terminals = {f"{r.name}{r.id}": names for r, names in fixer.missingTerminals.items()}
    fixer.addMissingAtoms()
    ff = app.ForceField("amber99sbildn.xml", "tip3p.xml")
    mod = app.Modeller(fixer.topology, fixer.positions)
    variants = ["HIE" if r.name == "HIS" else None for r in mod.topology.residues()]
    mod.addHydrogens(ff, pH=7.0, variants=variants)
    nprot = mod.topology.getNumAtoms()
    mod.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(BOX_NM, BOX_NM, BOX_NM) * u.nanometer,
                   ionicStrength=0.15 * u.molar, neutralize=True, positiveIon="Na+", negativeIon="Cl-")
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    integ = mm.LangevinMiddleIntegrator(310 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"))
    ctx.setPositions(mod.positions)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
    st = ctx.getState(getEnergy=True, getPositions=True)
    e1 = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    with open(os.path.join(d, "start.pdb"), "w") as fh:
        app.PDBFile.writeFile(mod.topology, st.getPositions(), fh, keepIds=True)
    with open(os.path.join(d, "system.xml"), "w") as fh:
        fh.write(mm.XmlSerializer.serialize(system))
    residues = [{"index": r.index, "native": int(r.id), "name": r.name} for r in mod.topology.residues()
                if r.chain.index == 0 and r.name not in ("HOH", "NA", "CL")]
    json.dump(residues, open(os.path.join(d, "residues.json"), "w"), indent=0)
    names = [r.name for r in mod.topology.residues()]
    info = {"pdb": pdb_id, "residues_protein": len(residues), "first": residues[0]["native"],
            "last": residues[-1]["native"], "atoms": system.getNumParticles(), "protein_atoms": nprot,
            "waters": names.count("HOH"), "na": names.count("NA"), "cl": names.count("CL"),
            "his": sum(1 for r in mod.topology.residues() if r.name == "HIS"),
            "added_atoms": missing, "added_terminals": terminals, "E_before": e0, "E_min": e1,
            "box_nm": BOX_NM, "force_field": ["amber99sbildn.xml", "tip3p.xml"]}
    json.dump(info, open(os.path.join(d, "build.json"), "w"), indent=1)
    print(state, json.dumps({k: v for k, v in info.items() if k != "added_atoms"}), "added", missing, flush=True)
    return info


if __name__ == "__main__":
    for s, pid in STARTS.items():
        if len(sys.argv) > 1 and s not in sys.argv[1:]:
            continue
        build(s, pid)
