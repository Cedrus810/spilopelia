"""Probe: load DHFR (JAC prmtop) and Src (system.xml/state.xml + 1yi6 pdb topology); atom / residue counts; resolve the
ledger CVs (phi/psi, CA rmsd, alpharmsd all, CA coordination) on CPU."""
import os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src")]
import openmm as mm, openmm.app as app, openmm.unit as u
import openmmtools
D = os.path.join(os.path.dirname(openmmtools.__file__), "data")
from om_sampling.cv.selection import resolve
from om_sampling.spec import CVSpec

def dhfr():
    prm = app.AmberPrmtopFile(os.path.join(D, "dhfr", "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(D, "dhfr", "JAC.inpcrd"))
    s = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return s, prm.topology, crd.positions.value_in_unit(u.nanometer), crd.boxVectors.value_in_unit(u.nanometer)

def src():
    s = mm.XmlSerializer.deserialize(open(os.path.join(D, "src-explicit", "system.xml")).read())
    st = mm.XmlSerializer.deserialize(open(os.path.join(D, "src-explicit", "state.xml")).read())
    top = app.PDBFile(os.path.join(D, "src-explicit", "1yi6-minimized.pdb")).topology
    return s, top, st.getPositions(asNumpy=True).value_in_unit(u.nanometer), st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)

for name, f in (("dhfr", dhfr), ("src", src)):
    t = time.time()
    s, top, pos, box = f()
    prot = [r for r in top.residues() if any(a.name == "CA" for a in r.atoms())]
    ca = [a.index for r in prot for a in r.atoms() if a.name == "CA"]
    nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
    print(f"{name}: {s.getNumParticles()} particles, topology {top.getNumAtoms()} atoms, {len(prot)} residues with CA, "
          f"{top.getNumChains()} chains, constraints {s.getNumConstraints()}, NB method {nb.getNonbondedMethod()} cutoff {nb.getCutoffDistance()}, "
          f"forces {[type(x).__name__ for x in s.getForces()]}, box diag {np.round(np.diag(np.array(box)), 3)}")
    print("  residue names sample:", sorted({r.name for r in prot})[:40])
    mid = prot[len(prot) // 2].index
    specs = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {}),
             CVSpec("rmsd", "rmsd", tuple(ca), True, {"type": "optimal", "reference": np.asarray(pos)[ca]}),
             CVSpec("alpha", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"}),
             CVSpec("coord", "coordination", (tuple(ca[:30]), tuple(ca[30:60])), True, {"r0": 0.6, "nn": 6})]
    for sp in specs:
        try:
            c = resolve([sp], top, s.getNumParticles())[0]
            extra = len(c.parameters.get("segments", ())) if c.kind == "alpharmsd" else len(c.atoms)
            print(f"  {sp.name}: ok ({'segments' if c.kind == 'alpharmsd' else 'atoms/groups'} {extra})")
        except Exception as ex:
            print(f"  {sp.name}: ERROR {type(ex).__name__}: {str(ex)[:300]}")
    print(f"  {time.time() - t:.1f} s")
