"""RMSD clustering of trajectory frames, GROMOS algorithm (Daura et al., Angew. Chem. 38, 236 (1999)); 2026-12-16,
TODOLIST 1215 H96. MDTraj for the trajectory and RMSD.

    PYTHONPATH=src python -m om_sampling.analysis.cluster TRAJ --top PDB --sel "sel:not_water heavy" \
        [--cutoff 0.15] [--stride 1] [--max-clusters 20] [--outdir clusters]

The selected atoms (cv.selection "sel:" syntax) of every frame are superposed on each frame (MDTraj rmsd: optimal
rotation and translation) to give the pairwise RMSD matrix (nm; n_frames^2 memory: stride long trajectories). GROMOS:
the frame with the most neighbours (RMSD < cutoff, itself included) is the first centre; it and its neighbours form
cluster 0 and are removed; repeat on the rest. Output OUTDIR: clusters.json (per cluster: size, fraction, centre
frame, members), assignment.dat (frame, cluster), centre<k>.pdb (all atoms of each centre frame, first
--max-clusters clusters). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def gromos(D: np.ndarray, cutoff: float) -> list:
    """Clusters [(centre, members)] of a symmetric distance matrix."""
    left = np.ones(len(D), dtype=bool)
    adj = D < cutoff
    out = []
    while left.any():
        counts = (adj & left[None, :]).sum(axis=1)
        counts[~left] = -1
        c = int(np.argmax(counts))
        members = np.flatnonzero(adj[c] & left)
        out.append((c, members.tolist()))
        left[members] = False
    return out


def run(traj, top, sel, cutoff=0.15, stride=1, max_clusters=20, outdir="clusters") -> dict:
    import mdtraj as md
    from ..cv.selection import resolve_entry
    t = md.load(traj, top=top, stride=stride)
    g = resolve_entry(sel, t.topology.to_openmm())
    idx = np.array(list(g) if isinstance(g, tuple) else [g])
    D = np.zeros((t.n_frames, t.n_frames))
    for k in range(t.n_frames):
        D[k] = md.rmsd(t, t, frame=k, atom_indices=idx)
    D = 0.5 * (D + D.T)
    cl = gromos(D, cutoff)
    os.makedirs(outdir, exist_ok=True)
    assign = np.empty(t.n_frames, dtype=int)
    for k, (_, mem) in enumerate(cl):
        assign[mem] = k
    np.savetxt(os.path.join(outdir, "assignment.dat"), np.column_stack([np.arange(t.n_frames) * stride, assign]),
               fmt="%d", header="frame cluster")
    for k, (c, _) in enumerate(cl[:max_clusters]):
        t[c].save_pdb(os.path.join(outdir, f"centre{k}.pdb"))
    res = {"frames": int(t.n_frames), "cutoff_nm": cutoff, "atoms": int(len(idx)), "n_clusters": len(cl),
           "clusters": [{"size": len(m), "fraction": len(m) / t.n_frames, "centre_frame": int(c * stride),
                         "members": [int(x * stride) for x in m]} for c, m in cl]}
    with open(os.path.join(outdir, "clusters.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--cutoff", type=float, default=0.15)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-clusters", type=int, default=20)
    ap.add_argument("--outdir", default="clusters")
    a = ap.parse_args(argv)
    r = run(a.traj, a.top, a.sel, a.cutoff, a.stride, a.max_clusters, a.outdir)
    print(json.dumps({k: v for k, v in r.items() if k != "clusters"} |
                     {"sizes": [c["size"] for c in r["clusters"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
