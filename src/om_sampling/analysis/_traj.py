"""Shared by the trajectory analyses of 2026-12-23 (water_exchange, permeation, water_wire, observables): frames read in
chunks with only the atoms needed, minimum image, group centres, and lifetimes of intervals cut off by the ends of the
trajectory."""
from __future__ import annotations

import os

import numpy as np

from ..cv.reference import make_whole
from ..cv.reference import mic as _mic


def topology(top):
    """MDTraj topology of a PDB / prmtop / ... file"""
    import mdtraj as md
    return md.load_topology(top)


def select(entry, omm_top) -> np.ndarray:
    """atom indices of one cv.selection entry ("sel:...", "12:CA"), an atom index (int, or its digits from a command line) or a list"""
    from ..cv.selection import resolve_entry
    g = resolve_entry(int(entry) if isinstance(entry, str) and entry.isdigit() else entry, omm_top)
    return np.array(g if isinstance(g, tuple) else (g,), dtype=int)


def frames(traj, top=None, atoms=None, stride=1, chunk=200):
    """yields (index in the file, xyz (len(atoms), 3) float64 nm in the order of `atoms`, box (3, 3) or None).
    traj: anything MDTraj reads, or a .npy (n_frames, n_atoms, 3) in nm with an optional <stem>.boxes.npy."""
    if str(traj).endswith(".npy"):
        x = np.load(traj, mmap_mode="r")
        b = os.path.splitext(traj)[0] + ".boxes.npy"
        boxes = np.load(b) if os.path.exists(b) else None
        for k in range(0, len(x), stride):
            y = np.asarray(x[k], dtype=np.float64)
            yield k, y if atoms is None else y[np.asarray(atoms)], None if boxes is None else np.asarray(boxes[k], float)
        return
    import mdtraj as md
    uniq, back = (None, None) if atoms is None else np.unique(np.asarray(atoms), return_inverse=True)
    k = 0
    for t in md.iterload(traj, chunk=chunk, stride=stride, atom_indices=uniq, top=top):
        for i in range(t.n_frames):
            y = np.asarray(t.xyz[i], dtype=np.float64)
            yield k * stride, y if back is None else y[back], \
                None if t.unitcell_vectors is None else np.asarray(t.unitcell_vectors[i], dtype=np.float64)
            k += 1


def mic(d, box):
    return np.asarray(d, dtype=np.float64) if box is None else _mic(d, box)


def centre(x, box) -> np.ndarray:
    """geometric centre of a group, made whole by chaining in the given order (cv.reference.point)"""
    return (x if box is None else make_whole(x, box)).mean(0)


def runs(mask) -> list:
    """[(first, last)] of the stretches of True"""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def lifetime(length, left, right, dt=1.0) -> dict:
    """Lifetime of intervals seen for `length` frames; left / right: already running at the first frame / still running
    at the last one. tau = observed time / number of ends seen (maximum likelihood for an exponential, or geometric in
    frames, lifetime: unfinished intervals count with the time they were seen), se = tau / sqrt(ends); None without an
    end, when only tau > observed time can be said. survival: Kaplan-Meier over the intervals whose start was seen."""
    n = np.asarray(length, dtype=np.float64)
    left, right = np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)
    ends = int((~right).sum())
    out = {"intervals": len(n), "cut_at_start": int(left.sum()), "cut_at_end": int(right.sum()), "ends": ends,
           "observed": float(n.sum() * dt), "tau": float(n.sum() * dt / ends) if ends else None,
           "tau_se": float(n.sum() * dt / ends ** 1.5) if ends else None, "longest": float(n.max() * dt) if len(n) else 0.0}
    m, r = n[~left], right[~left]
    s, t_, s_ = 1.0, [0.0], [1.0]
    for t in np.unique(m[~r]):
        s *= 1.0 - ((m == t) & ~r).sum() / (m >= t).sum()
        t_.append(float(t * dt))
        s_.append(float(s))
    out["survival"] = {"t": t_, "S": s_}
    return out
