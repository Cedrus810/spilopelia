"""PLUMED front end @phi- / @psi- shortcuts (2026-12-16, TODOLIST 1215 H136): the ala2 Topology written as the MOLINFO
pdb (residues ACE 1, ALA 2, NME 3, then the waters; chain A); parse_plumed maps TORSION ATOMS=@phi-2 / @psi-A2 to phi:1 / psi:1 and
they resolve to the same atoms as the config's phi / psi. PLUMED itself, given the same input with MOLINFO, prints the
same torsions as our reference on three ala2 frames, both evaluated on the positions as written to the xyz (%.12f nm,
write_xyz) (|diff| <= 1e4 eps64 * pi, the tolerance of test_plumed.py; PLUMED's own MOLINFO lookup decides its atoms)."""
import os
import subprocess

import numpy as np
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]


def test_phi_psi_shortcuts_match_plumed(ala2):
    import openmm.app as app
    import openmm.unit as u
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve
    from om_sampling.diagnostics.plumed_driver import PLUMED_ROOT, write_xyz
    from om_sampling.spec import parse_plumed
    wd = os.path.join(OUT, "molinfo_shortcuts")
    os.makedirs(wd, exist_ok=True)
    pdb = os.path.join(wd, "struct.pdb")
    with open(pdb, "w") as fh:
        app.PDBFile.writeFile(ala2.topology, ala2.frames[0] * u.nanometer, fh)
    text = f"MOLINFO STRUCTURE={pdb}\nphi: TORSION ATOMS=@phi-2\npsi: TORSION ATOMS=@psi-A2\n"
    cfg = parse_plumed(text)
    assert [c.atoms for c in cfg.cvs] == ["phi:1", "psi:1"]
    mine = resolve(cfg.cvs, ala2.topology, len(ala2.masses))
    ref = {c.name: c for c in resolve(ala2.config.cvs, ala2.topology, len(ala2.masses))}
    assert [c.atoms for c in mine] == [ref["phi"].atoms, ref["psi"].atoms]
    for bad in ("TORSION ATOMS=@phi-9999", "TORSION ATOMS=@omega-2", "TORSION ATOMS=@phi-B2"):
        with pytest.raises(ValueError, match="PLUMED line 2:"):
            parse_plumed(f"MOLINFO STRUCTURE={pdb}\nt: {bad}")
    with pytest.raises(ValueError, match="need a MOLINFO"):
        parse_plumed("t: TORSION ATOMS=@phi-2")
    x = write_xyz(os.path.join(wd, "frames.xyz"), ala2.frames[:3], ala2.box)   # ours on the frames PLUMED reads
    with open(os.path.join(wd, "plumed.dat"), "w") as fh:
        fh.write(text + "PRINT ARG=phi,psi FILE=COLVAR FMT=%.15e\n")
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib"))
    r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed",
                        "plumed.dat", "--length-units", "nm"], cwd=wd, env=env, capture_output=True, text=True)
    open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
    assert r.returncode == 0, f"see {wd}/driver.log"
    col = np.atleast_2d(np.loadtxt(os.path.join(wd, "COLVAR"), comments="#"))[:, 1:]
    ours = np.array([[v["phi"], v["psi"]] for v in (evaluate(mine, xi, ala2.box, ala2.masses) for xi in x)])
    d = np.abs(col - ours).max()
    print(f"  @phi-2 / @psi-A2 PLUMED vs ours: max |diff| {d:.1e}")
    assert d <= 1e4 * EPS64 * np.pi
