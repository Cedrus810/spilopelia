"""Fraction of non-empty 32-row mask words per centre (crd structure), with the listed pairs approximated by OpenMM's
padded nonbonded cutoff (0.9 nm * 1.08) and the pairs actually inside the CV cutoff (0.42 nm) for comparison."""
import os, numpy as np, openmm.app as app, openmm.unit as u, openmmtools
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop")); crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
x = np.array(crd.positions.value_in_unit(u.nanometer)); L = np.diag(np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)]))
atoms = list(prm.topology.atoms())
wo = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
heavy = [a.index for a in atoms if a.residue.index < 1000 and a.element.symbol != "H" and a.residue.name not in ("WAT", "HOH")]
for name, A, B in (("q6w2000", wo[:2000], wo[:2000]), ("q4wp", wo[:2000], heavy)):
    dv = x[B][None, :, :] - x[A][:, None, :]
    dv -= np.round(dv / L) * L
    r = np.sqrt((dv ** 2).sum(-1))
    for lab, cut in (("listed (0.972 nm)", 0.9 * 1.08), ("within cutoff (0.42 nm)", 0.42)):
        m = (r < cut) & (r > 0)
        nw = (m.shape[1] + 31) // 32
        words = np.zeros((m.shape[0], nw), bool)
        for w in range(nw):
            words[:, w] = m[:, 32 * w:32 * w + 32].any(1)
        print(f"{name:8s} {lab:24s}: {m.sum(1).mean():7.1f} rows per centre, non-empty words {words.mean() * 100:5.1f} %")
