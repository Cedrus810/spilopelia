"""Feature CVs for TICA / PCA / MSM from a topology: backbone torsions and their cos / sin embeddings (2026-12-16,
TODOLIST 1215 H88). No OpenMM context, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.make_features PDB [--residues 1-20] [--no-trig] [--chi1]
        [--out features.yaml]

For every residue R (0-based Residue.index, optionally restricted by --residues ranges) that has the atoms: phi:R
(C(R-1) N CA C) and psi:R (N CA C N(R+1)) as torsion CVs (the cv.selection shortcuts), with --chi1 also chi1 (N CA CB
XG, XG = the first of CG / OG / OG1 / SG / CG1), and unless --no-trig the trig CVs cos / sin of each torsion (periodic
features must be embedded before TICA: analysis.tica refuses periodic columns). Output: a YAML `cvs:` list to paste
into a config (the torsions are needed by the trig CVs; add `biases: []`, run, then
`analysis.tica RUN --features <the trig names>`); `features` lists the non-periodic feature names. No conclusions.
"""
from __future__ import annotations

import argparse
import sys

CHI1_G = ("CG", "OG", "OG1", "SG", "CG1")


def _ranges(text):
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b) + 1)) if b else {int(a)}
    return out


def features(topology, residues=None, trig=True, chi1=False) -> dict:
    res = list(topology.residues())
    keep = None if residues is None else set(residues)
    names = [{a.name: a.index for a in r.atoms()} for r in res]
    cvs, feats = [], []

    def add_torsion(name, atoms):
        cvs.append({"name": name, "kind": "torsion", "atoms": atoms})
        if trig:
            for f in ("cos", "sin"):
                cvs.append({"name": f"{f[0]}{name}", "kind": "trig", "args": [name], "function": f})
                feats.append(f"{f[0]}{name}")
    for i, r in enumerate(res):
        if keep is not None and r.index not in keep:
            continue
        nm = names[i]
        if i > 0 and "C" in names[i - 1] and all(k in nm for k in ("N", "CA", "C")) and \
                res[i - 1].chain is r.chain:
            add_torsion(f"phi{r.index}", f"phi:{r.index}")
        if i + 1 < len(res) and "N" in names[i + 1] and all(k in nm for k in ("N", "CA", "C")) and \
                res[i + 1].chain is r.chain:
            add_torsion(f"psi{r.index}", f"psi:{r.index}")
        if chi1 and all(k in nm for k in ("N", "CA", "CB")):
            g = next((nm[x] for x in CHI1_G if x in nm), None)
            if g is not None:
                add_torsion(f"chi{r.index}", [nm["N"], nm["CA"], nm["CB"], g])
    return {"cvs": cvs, "features": feats}


def main(argv=None) -> int:
    import openmm.app as app
    import yaml
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pdb")
    ap.add_argument("--residues", default=None)
    ap.add_argument("--no-trig", action="store_true")
    ap.add_argument("--chi1", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    top = app.PDBFile(a.pdb).topology
    out = features(top, None if a.residues is None else _ranges(a.residues), not a.no_trig, a.chi1)
    txt = yaml.safe_dump(out, sort_keys=False)
    if a.out:
        open(a.out, "w").write(txt)
    else:
        sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
