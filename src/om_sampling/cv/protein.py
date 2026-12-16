"""Protein backbone resolution for alpharmsd / antibetarmsd / parabetarmsd (PLUMED MOLINFO semantics).

PLUMED 2.10 references: src/tools/MolDataClass.cpp (backbone = N, CA, CB, C, O per residue; GLY uses HA2 in the
CB slot; ACE / NME / NH2 are terminal groups), src/secondarystructure/AlphaRMSD.cpp (contiguous 6-residue
windows), src/secondarystructure/AntibetaRMSD.cpp (two 3-residue strands: intra-chain [i..i+2] + [j-2..j] with
j >= i+7, and inter-chain window pairs), src/secondarystructure/ParabetaRMSD.cpp (two parallel 3-residue strands:
intra-chain [i..i+2] + [j..j+2] with i < nres-8, i+6 <= j < nres-2 (PLUMED's loop bounds verbatim), inter-chain as
antibeta; two references, the lower RMSD of the two per segment; 2026-12-16, TODOLIST 1215 H98),
src/core/GenericMolInfo.cpp (contiguous runs, terminal groups).
Differences from PLUMED: residues are 0-based indices of the OpenMM Topology, and "all" takes the protein
residues of each chain (terminal groups trimmed at the ends) instead of a MOLINFO pdb's residue numbers;
non-protein residues in other chains contribute nothing (PLUMED never sees them through a solute-only pdb).
"""
from __future__ import annotations

import numpy as np

AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
    # alternative protonation / force-field names PLUMED accepts
    "GLH", "ASH", "HID", "HSD", "HIE", "HSE", "HIP",
    # weird amino acids
    "NLE", "SFO",
}
TERMINAL_GROUPS = {"ACE", "NME", "NH2"}
BACKBONE_ATOMS = ("N", "CA", "CB", "C", "O")           # GLY: HA2 in the CB slot
ALPHA_WINDOW, ANTIBETA_STRAND, ANTIBETA_INTRA_MIN = 6, 3, 8

# Ideal 30-atom references, verbatim from PLUMED 2.10 src/secondarystructure/AlphaRMSD.cpp and
# AntibetaRMSD.cpp (Angstrom there; x0.1 -> nm; rows: N CA CB C O per residue, antibeta strand 2 = j-2 j-1 j).
ALPHA_REFERENCE_NM = 0.1 * np.array([
    [0.733, 0.519, 5.298], [1.763, 0.810, 4.301], [3.166, 0.543, 4.881], [1.527, -0.045, 3.053],
    [1.646, 0.436, 1.928], [1.180, -1.312, 3.254], [0.924, -2.203, 2.126], [0.650, -3.626, 2.626],
    [-0.239, -1.711, 1.261], [-0.190, -1.815, 0.032], [-1.280, -1.172, 1.891], [-2.416, -0.661, 1.127],
    [-3.548, -0.217, 2.056], [-1.964, 0.529, 0.276], [-2.364, 0.659, -0.880], [-1.130, 1.391, 0.856],
    [-0.620, 2.565, 0.148], [0.228, 3.439, 1.077], [0.231, 2.129, -1.032], [0.179, 2.733, -2.099],
    [1.028, 1.084, -0.833], [1.872, 0.593, -1.919], [2.850, -0.462, -1.397], [1.020, 0.020, -3.049],
    [1.317, 0.227, -4.224], [-0.051, -0.684, -2.696], [-0.927, -1.261, -3.713], [-1.933, -2.219, -3.074],
    [-1.663, -0.171, -4.475], [-1.916, -0.296, -5.673]])
ANTIBETA_REFERENCE_NM = 0.1 * np.array([
    [2.263, -3.795, 1.722], [2.493, -2.426, 2.263], [3.847, -1.838, 1.761], [1.301, -1.517, 1.921],
    [0.852, -1.504, 0.739], [0.818, -0.738, 2.917], [-0.299, 0.243, 2.748], [-1.421, -0.076, 3.757],
    [0.273, 1.680, 2.854], [0.902, 1.993, 3.888], [0.119, 2.532, 1.813], [0.683, 3.916, 1.680],
    [1.580, 3.940, 0.395], [-0.394, 5.011, 1.630], [-1.459, 4.814, 0.982], [-2.962, 3.559, -1.359],
    [-2.439, 2.526, -2.287], [-1.189, 3.006, -3.087], [-2.081, 1.231, -1.520], [-1.524, 1.324, -0.409],
    [-2.326, 0.037, -2.095], [-1.858, -1.269, -1.554], [-3.053, -2.199, -1.291], [-0.869, -1.949, -2.512],
    [-1.255, -2.070, -3.710], [0.326, -2.363, -2.072], [1.405, -2.992, -2.872], [2.699, -2.129, -2.917],
    [1.745, -4.399, -2.330], [1.899, -4.545, -1.102]])

# ParabetaRMSD.cpp STRUCTURE1 / STRUCTURE2 (Angstrom there; x0.1 -> nm; rows N CA CB C O of i, i+1, i+2, j, j+1, j+2)
PARABETA_REFERENCES_NM = (0.1 * np.array([
    [1.244, -4.620, -2.127], [-0.016, -4.500, -1.395], [0.105, -5.089, 0.024], [-0.287, -3.000, -1.301],
    [0.550, -2.245, -0.822], [-1.445, -2.551, -1.779], [-1.752, -1.130, -1.677], [-2.113, -0.550, -3.059],
    [-2.906, -0.961, -0.689], [-3.867, -1.738, -0.695], [-2.774, 0.034, 0.190], [-3.788, 0.331, 1.201],
    [-3.188, 0.300, 2.624], [-4.294, 1.743, 0.937], [-3.503, 2.671, 0.821], [4.746, -2.363, 0.188],
    [3.427, -1.839, 0.545], [3.135, -1.958, 2.074], [3.346, -0.365, 0.181], [4.237, 0.412, 0.521],
    [2.261, 0.013, -0.487], [2.024, 1.401, -0.875], [1.489, 1.514, -2.313], [0.914, 1.902, 0.044],
    [-0.173, 1.330, 0.052], [1.202, 2.940, 0.828], [0.190, 3.507, 1.718], [0.772, 3.801, 3.104],
    [-0.229, 4.791, 1.038], [0.523, 5.771, 0.996]]), 0.1 * np.array([
    [-1.439, -5.122, -1.144], [-0.816, -3.803, -1.013], [0.099, -3.509, -2.206], [-1.928, -2.770, -0.952],
    [-2.991, -2.970, -1.551], [-1.698, -1.687, -0.215], [-2.681, -0.613, -0.143], [-3.323, -0.477, 1.267],
    [-1.984, 0.681, -0.574], [-0.807, 0.921, -0.273], [-2.716, 1.492, -1.329], [-2.196, 2.731, -1.883],
    [-2.263, 2.692, -3.418], [-2.989, 3.949, -1.433], [-4.214, 3.989, -1.583], [2.464, -4.352, 2.149],
    [3.078, -3.170, 1.541], [3.398, -3.415, 0.060], [2.080, -2.021, 1.639], [0.938, -2.178, 1.225],
    [2.525, -0.886, 2.183], [1.692, 0.303, 2.346], [1.541, 0.665, 3.842], [2.420, 1.410, 1.608],
    [3.567, 1.733, 1.937], [1.758, 1.976, 0.600], [2.373, 2.987, -0.238], [2.367, 2.527, -1.720],
    [1.684, 4.331, -0.148], [0.486, 4.430, -0.415]]))


def ss_references(kind: str) -> tuple:
    """The ideal 30-atom reference(s) of a secondary-structure kind (parabetarmsd has two)."""
    return {"alpharmsd": (ALPHA_REFERENCE_NM,), "antibetarmsd": (ANTIBETA_REFERENCE_NM,),
            "parabetarmsd": PARABETA_REFERENCES_NM}[kind]


def backbone_of_residue(residue, index: int) -> tuple:
    """The five backbone atom indices of one residue, in PLUMED's order (N, CA, CB|HA2, C, O)."""
    if residue.name not in AMINO_ACIDS and residue.name not in TERMINAL_GROUPS:
        raise ValueError(f"residue {index} ({residue.name}) is not recognized as protein")
    names = ("N", "CA", "HA2", "C", "O") if residue.name == "GLY" else BACKBONE_ATOMS
    out = []
    for name in names:
        hits = [a.index for a in residue.atoms() if a.name == name]
        if len(hits) != 1:
            raise ValueError(f"residue {index} ({residue.name}): {len(hits)} atoms named {name!r} "
                             "(PLUMED: 'could not find required backbone atom')")
        out.append(hits[0])
    return tuple(out)


def _runs(cv, residues):
    """Contiguous same-chain residue-index runs (each a list of (index, residue)), PLUMED's segmentation."""
    sel = cv.parameters["residues"]

    def adjacent(pair, res):
        return res.index == pair[0] + 1 and res.chain is pair[1].chain

    def explicit(idx):
        res = residues[idx]
        if res.name in TERMINAL_GROUPS:
            raise ValueError(f"CV {cv.name}: residue {idx} appears to be a terminal group")
        if res.name not in AMINO_ACIDS:
            raise ValueError(f"CV {cv.name}: residue {idx} ({res.name}) is not recognized as protein")
        return (idx, res)

    runs, current = [], []
    if sel != "all":
        for pair in map(explicit, sorted(int(r) for r in sel)):
            if current and adjacent(current[-1], pair[1]):
                current.append(pair)
            else:
                if current:
                    runs.append(current)
                current = [pair]
        if current:
            runs.append(current)
        return runs
    for res in residues:
        protein = res.name in AMINO_ACIDS or res.name in TERMINAL_GROUPS
        if protein and current and adjacent(current[-1], res):
            current.append((res.index, res))
            continue
        if current:
            runs.append(current)
            current = []
        if protein:
            current = [(res.index, res)]
    if current:
        runs.append(current)
    trimmed = []
    for run in runs:
        if run[0][1].name in TERMINAL_GROUPS:
            run = run[1:]
        if run and run[-1][1].name in TERMINAL_GROUPS:
            run = run[:-1]
        interior = [i for i, (_, r) in enumerate(run) if r.name in TERMINAL_GROUPS]
        if interior:
            raise ValueError(f"CV {cv.name}: residue {run[interior[0]][0]} appears to be a terminal group")
        if run:
            trimmed.append(run)
    return trimmed


def _flat(run):
    return [a for idx, r in run for a in backbone_of_residue(r, idx)]


def _alpha_segments(cv, runs):
    segs = []
    for run in runs:
        n = len(run)
        if n < ALPHA_WINDOW:
            raise ValueError(f"CV {cv.name}: run starting at residue {run[0][0]} has {n} residues; "
                             f"alpharmsd needs at least {ALPHA_WINDOW}")
        for ires in range(n - ALPHA_WINDOW + 1):
            segs.append(tuple(_flat(run[ires:ires + ALPHA_WINDOW])))
    return segs


def _antibeta_segments(cv, runs):
    style = cv.parameters["style"]
    segs = []
    if style in ("all", "intra"):
        for run in runs:
            n = len(run)
            if n < ANTIBETA_INTRA_MIN:
                raise ValueError(f"CV {cv.name}: run starting at residue {run[0][0]} has {n} residues; "
                                 f"antibetarmsd intra needs at least {ANTIBETA_INTRA_MIN}")
            for ires in range(n - ANTIBETA_INTRA_MIN + 1):
                for jres in range(ires + ANTIBETA_INTRA_MIN - 1, n):
                    segs.append(tuple(_flat(run[ires:ires + ANTIBETA_STRAND] +
                                            run[jres - ANTIBETA_STRAND + 1:jres + 1])))
    if style in ("all", "inter"):
        for i in range(1, len(runs)):
            for j in range(i):
                ni, nj = len(runs[i]), len(runs[j])
                for ires in range(ni - ANTIBETA_STRAND + 1):
                    for jres in range(nj - ANTIBETA_STRAND + 1):
                        segs.append(tuple(_flat(runs[i][ires:ires + ANTIBETA_STRAND] +
                                                runs[j][jres:jres + ANTIBETA_STRAND])))
    if not segs:
        raise ValueError(f"CV {cv.name}: no antibetarmsd segments to investigate")
    return segs


def _parabeta_segments(cv, runs):
    style = cv.parameters["style"]
    segs = []
    if style in ("all", "intra"):
        for run in runs:
            n = len(run)
            if n < ANTIBETA_INTRA_MIN:
                raise ValueError(f"CV {cv.name}: run starting at residue {run[0][0]} has {n} residues; "
                                 f"parabetarmsd intra needs at least {ANTIBETA_INTRA_MIN}")
            for ires in range(n - 8):
                for jres in range(ires + 6, n - 2):
                    segs.append(tuple(_flat(run[ires:ires + ANTIBETA_STRAND] + run[jres:jres + ANTIBETA_STRAND])))
    if style in ("all", "inter"):
        for i in range(1, len(runs)):
            for j in range(i):
                ni, nj = len(runs[i]), len(runs[j])
                for ires in range(ni - ANTIBETA_STRAND + 1):
                    for jres in range(nj - ANTIBETA_STRAND + 1):
                        segs.append(tuple(_flat(runs[i][ires:ires + ANTIBETA_STRAND] +
                                                runs[j][jres:jres + ANTIBETA_STRAND])))
    if not segs:
        raise ValueError(f"CV {cv.name}: no parabetarmsd segments to investigate")
    return segs


def resolve_ss(cv, topology):
    """Return the CV with parameters["segments"] set (one 30-atom tuple per segment, declaration order)."""
    import dataclasses

    residues = list(topology.residues())
    runs = _runs(cv, residues)
    segments = {"alpharmsd": _alpha_segments, "antibetarmsd": _antibeta_segments,
                "parabetarmsd": _parabeta_segments}[cv.kind](cv, runs)
    if cv.kind == "alpharmsd" and not segments:
        raise ValueError(f"CV {cv.name}: no alpharmsd segments to investigate")
    return dataclasses.replace(cv, parameters={**cv.parameters, "segments": tuple(segments)})
