"""Asn41 chi1 (N 647, CA 649, CB 651, CG 654) vs the N-CG distance on the stored HSP90-25 window-3 frames
(read only; same files as experiments/2026-11-01_hydration_cv/accept1_frames.py). Purpose: is d(N, CG), a
non-periodic monotone function of cos(chi1) for rigid bond geometry, able to separate the -75 and -170 deg states?
Also the within-state SD of d (sigma for OPES) and of chi1."""
import json, os
import numpy as np
import openmm.app as app
RUNS = "/home/ruigengji/fragment-opt-abfe-benchmark/openmmIBS/cvdw2ns/runs/HSP90_ligand-25"
IDX = [647, 649, 651, 654]
top = app.PDBxFile(os.path.join(RUNS, "rep1", "topology.cif")).topology
atoms = list(top.atoms())
print("atoms:", [(i, atoms[i].name, atoms[i].residue.name, atoms[i].residue.id, atoms[i].residue.index) for i in IDX])

def torsion(p):
    b0, b1, b2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    return np.arctan2(np.linalg.norm(b1, axis=1) * (b0 * n2).sum(1), (n1 * n2).sum(1))

rows, allc, alld = [], [], []
for rep in ("rep1", "rep2", "rep3"):
    for sub in ("vanishing", "vanishing_2", "vanishing_3"):
        c = np.load(os.path.join(RUNS, rep, sub, "dual_window_3_vdw_coords.npz"))
        pos = {int(a): k for k, a in enumerate(c["atom_indices"])}
        p = c["xyz"][:, [pos[i] for i in IDX]].astype(np.float64)
        chi = np.degrees(torsion(p))
        d = np.linalg.norm(p[:, 3] - p[:, 0], axis=1)
        allc.append(chi); alld.append(d)
        st = np.where(np.abs(((chi + 75 + 180) % 360) - 180) < 50, "m75", np.where(np.abs(((chi + 170 + 180) % 360) - 180) < 50, "t", np.where(np.abs(((chi - 60 + 180) % 360) - 180) < 50, "p60", "other")))
        rows.append((rep, sub, {k: int((st == k).sum()) for k in ("m75", "t", "p60", "other")},
                     int((np.diff((st == "m75").astype(int)) != 0).sum())))
for r in rows:
    print(r[0], r[1], "state counts", r[2], "m75 enter/leave events", r[3])
chi, d = np.concatenate(allc), np.concatenate(alld)
for name, lo, hi in (("m75 (-125..-25)", -125, -25), ("t (|chi|>=120 around -170)", None, None), ("p60 (10..110)", 10, 110)):
    if lo is None:
        m = np.abs(((chi + 170 + 180) % 360) - 180) < 50
    else:
        m = (chi > lo) & (chi < hi)
    if m.sum():
        print(f"{name}: n {m.sum()}, chi mean {chi[m].mean():.1f} sd {chi[m].std():.1f} deg; d(N,CG) mean {d[m].mean():.4f} sd {d[m].std():.4f} nm, min {d[m].min():.4f} max {d[m].max():.4f}")
print("corr(d^2, cos chi1) =", np.corrcoef(d * d, np.cos(np.radians(chi)))[0, 1])
print("d range all frames:", d.min(), d.max())
