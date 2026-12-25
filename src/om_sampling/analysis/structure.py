"""Standard structural time series of a trajectory: RMSD to a reference, RMSF per atom and per residue, radius of
gyration (2026-12-16, TODOLIST 1215 H97). MDTraj.

    PYTHONPATH=src python -m om_sampling.analysis.structure TRAJ --top PDB --sel "sel:protein name=CA" \
        [--ref REF.pdb] [--stride 1] [--sasa] [--dssp] [--out structure.json]

Selected atoms (cv.selection "sel:"): RMSD(t) after optimal superposition on the reference (--ref, default the first
frame; MDTraj rmsd, nm); RMSF per atom = sqrt(<|x - <x>|^2>) over the frames after superposing every frame on the
reference with the selected atoms (nm), and per residue the mean over its selected atoms; Rg(t) of the selected atoms
(unit weights, nm; MDTraj compute_rg). --sasa (2026-12-16, TODOLIST 1215 H100): Shrake-Rupley SASA (MDTraj
shrake_rupley, probe 0.14 nm, 960 points per atom, MDTraj's vdW radii) of the selected atoms computed on the selection
alone (atoms outside it do not occlude), total per frame and mean per residue (nm^2). --dssp (H100): MDTraj
compute_dssp (simplified codes H helix, E strand, C coil) of the residues of the selected atoms, computed on the whole
topology; per residue the fraction of frames in H / E / C. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def run(traj, top, sel, ref=None, stride=1, sasa=False, dssp=False) -> dict:
    import mdtraj as md
    from ..cv.selection import resolve_entry
    t = md.load(traj, top=top, stride=stride)
    g = resolve_entry(sel, t.topology.to_openmm())
    idx = np.array(list(g) if isinstance(g, tuple) else [g])
    r = md.load(ref, top=top) if ref else t[0]
    rmsd = md.rmsd(t, r, atom_indices=idx)
    s = t.atom_slice(idx)
    s.superpose(r.atom_slice(idx))
    mean = s.xyz.mean(axis=0)
    rmsf = np.sqrt(((s.xyz - mean) ** 2).sum(axis=2).mean(axis=0))
    res = {}
    for k, a in enumerate(idx):
        rid = t.topology.atom(int(a)).residue.index
        res.setdefault(rid, []).append(float(rmsf[k]))
    rg = md.compute_rg(s)
    out = {"frames": int(t.n_frames), "atoms": idx.tolist(), "rmsd_nm": rmsd.tolist(), "rmsf_nm": rmsf.tolist(),
           "rmsf_residue_nm": {int(k): float(np.mean(v)) for k, v in sorted(res.items())}, "rg_nm": rg.tolist(),
           "rmsd_mean": float(rmsd.mean()), "rg_mean": float(rg.mean())}
    if sasa:
        ts = t.atom_slice(idx)          # one frame per call: MDTraj 1.11.1 gives +0.13 % from a thread's second frame on
        a = np.concatenate([md.shrake_rupley(ts[i], probe_radius=0.14, n_sphere_points=960, mode="atom")
                            for i in range(ts.n_frames)])
        per_res = {}
        for k, i in enumerate(idx):
            rid = t.topology.atom(int(i)).residue.index
            per_res[rid] = per_res.get(rid, 0.0) + a[:, k]
        out["sasa_total_nm2"] = a.sum(axis=1).tolist()
        out["sasa_residue_nm2"] = {int(k): float(v.mean()) for k, v in sorted(per_res.items())}
    if dssp:
        codes = md.compute_dssp(t, simplified=True)
        rids = sorted({t.topology.atom(int(i)).residue.index for i in idx})
        out["dssp_fraction"] = {int(r): {c: float(np.mean(codes[:, r] == c)) for c in "HEC"} for r in rids
                                if codes[0, r] != "NA"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--sasa", action="store_true")
    ap.add_argument("--dssp", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = run(a.traj, a.top, a.sel, a.ref, a.stride, a.sasa, a.dssp)
    txt = json.dumps(r, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(json.dumps({k: r[k] for k in ("frames", "rmsd_mean", "rg_mean")}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
