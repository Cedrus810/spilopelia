"""Contact frequencies between two atom selections over a trajectory, and a ready CV block of the pairs whose
frequency lies in a band (2026-12-16, TODOLIST 1215 H87). MDTraj for the trajectory.

    PYTHONPATH=src python -m om_sampling.analysis.contact_freq TRAJ --top PDB --sel1 "sel:resid=0-2 heavy" \
        --sel2 "sel:water name=O" [--cutoff 0.45] [--band 0.2,0.8] [--max-pairs 50] [--stride 1] [--out cf.json]

Pairs (i in sel1, j in sel2, i != j, each unordered pair once) are in contact in a frame when their minimum-image
distance (MDTraj, the trajectory's unit cell) is below --cutoff; frequency = fraction of frames. The output lists the
pairs sorted by frequency and a ready `contactmap_dist` CV entry for the pairs whose frequency lies inside --band (at
most --max-pairs, those nearest the band's middle first: the contacts that form and break, the informative ones):
atoms = the pairs, r0 = --cutoff, reference_distances = each pair's mean distance over the frames where it is in
contact (the formed-contact reference). Selections use the
cv.selection "sel:" syntax. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def run(traj, top, sel1, sel2, cutoff=0.45, band=(0.2, 0.8), max_pairs=50, stride=1) -> dict:
    import mdtraj as md
    from ..cv.selection import resolve_entry
    t = md.load(traj, top=top, stride=stride)
    omm_top = t.topology.to_openmm()
    g1, g2 = (resolve_entry(s, omm_top) for s in (sel1, sel2))
    g1 = list(g1) if isinstance(g1, tuple) else [g1]
    g2 = list(g2) if isinstance(g2, tuple) else [g2]
    pairs = sorted({(min(i, j), max(i, j)) for i in g1 for j in g2 if i != j})
    if not pairs:
        raise ValueError("contact_freq: no pairs")
    d = md.compute_distances(t, np.array(pairs), periodic=t.unitcell_vectors is not None)   # (frames, pairs) nm
    inc = d < cutoff
    freq = inc.mean(axis=0)
    with np.errstate(invalid="ignore"):
        mean_in = np.where(inc.any(axis=0), (d * inc).sum(axis=0) / np.maximum(inc.sum(axis=0), 1), np.nan)
    order = np.argsort(-freq)
    sel = [k for k in order if band[0] <= freq[k] <= band[1]]
    mid = 0.5 * (band[0] + band[1])
    sel = sorted(sel, key=lambda k: abs(freq[k] - mid))[:max_pairs]
    cv = {"name": "cmap", "kind": "contactmap_dist", "atoms": [list(pairs[k]) for k in sel], "r0": cutoff,
          "reference_distances": [float(mean_in[k]) for k in sel]} if sel else None
    return {"frames": int(t.n_frames), "pairs": len(pairs), "cutoff_nm": cutoff, "band": list(band),
            "top": [{"pair": list(pairs[k]), "freq": float(freq[k])} for k in order[:max_pairs] if freq[k] > 0],
            "cv": cv}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--sel1", required=True)
    ap.add_argument("--sel2", required=True)
    ap.add_argument("--cutoff", type=float, default=0.45)
    ap.add_argument("--band", default="0.2,0.8")
    ap.add_argument("--max-pairs", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    lo, hi = (float(v) for v in a.band.split(","))
    res = run(a.traj, a.top, a.sel1, a.sel2, a.cutoff, (lo, hi), a.max_pairs, a.stride)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
