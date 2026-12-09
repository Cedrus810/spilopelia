"""Hydrogen mass repartitioning on an existing System (docs/design_hmr.md H1 / H2, 2026-12-07).

Same rule and operation order as openmm.app.ForceField.createSystem(hydrogenMass=...) (openmm 8.5.2
app/forcefield.py:1335-1344): for every topology bond between a hydrogen and an atom whose element is neither hydrogen
nor None, unless the hydrogen's residue is rigid, the hydrogen gets the given mass and the difference is taken from the
bonded atom. createSystem knows which residues are rigid (rigidWater); a System loaded from XML does not, so a residue
is rigid here when every pair of its atoms is a constraint (SETTLE water: O-H, O-H, H-H), which marks exactly the rigid
waters createSystem skips. Masses do not enter the forces: energies and forces are unchanged.
"""
from __future__ import annotations

import itertools


def _constrained_pairs(system) -> set:
    pairs = set()
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        pairs.add((min(a, b), max(a, b)))
    return pairs


def rigid_residues(system, topology) -> set:
    """Indices of residues with at least two atoms in which every atom pair is constrained."""
    pairs = _constrained_pairs(system)
    out = set()
    for res in topology.residues():
        idx = [a.index for a in res.atoms()]
        if len(idx) >= 2 and all((min(a, b), max(a, b)) in pairs for a, b in itertools.combinations(idx, 2)):
            out.add(res.index)
    return out


def repartition_hydrogen_mass(system, topology, hydrogen_mass_amu: float) -> dict:
    """Repartition in place (pass a copy to keep the original). Returns {hydrogens, skipped_rigid, min_heavy_mass_amu}.
    Needs the topology (bonds)."""
    import openmm.app as app
    import openmm.unit as u
    if topology is None:
        raise ValueError("run.hydrogen_mass_amu: hydrogen mass repartitioning needs a topology (bonds); this System "
                         "has none (e.g. the analytic loader)")
    h_mass = float(hydrogen_mass_amu)
    rigid = rigid_residues(system, topology)
    hydrogen = app.element.hydrogen
    changed, skipped, heavy_touched = 0, 0, set()
    for atom1, atom2 in topology.bonds():
        if atom1.element is hydrogen:
            atom1, atom2 = atom2, atom1
        if atom2.element is hydrogen and atom1.element not in (hydrogen, None):
            if atom2.residue.index in rigid:
                skipped += 1
                continue
            m_h = system.getParticleMass(atom2.index)
            transfer = h_mass * u.dalton - m_h
            system.setParticleMass(atom2.index, h_mass * u.dalton)
            system.setParticleMass(atom1.index, system.getParticleMass(atom1.index) - transfer)
            changed += 1
            heavy_touched.add(atom1.index)
    min_heavy = min((system.getParticleMass(i).value_in_unit(u.dalton) for i in heavy_touched), default=None)
    return {"hydrogens": changed, "skipped_rigid": skipped, "min_heavy_mass_amu": min_heavy}
