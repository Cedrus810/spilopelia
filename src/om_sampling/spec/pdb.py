"""PLUMED-style reference PDB files for RMSD / PATHMSD (docs/rmsd_path.md). numpy only.

Fixed columns as in PLUMED's PDB reader: serial 7-11, x/y/z 31-54 (Angstrom, converted to nm), occupancy 55-60
(alignment weight), beta 61-66 (displacement weight); a missing occupancy / beta reads as 1. Only ATOM / HETATM lines
count; END or ENDMDL closes a frame (PATHMSD reads several frames from one file).
"""
from __future__ import annotations

import numpy as np


def _field(line: str, a: int, b: int, default: float) -> float:
    t = line[a:b].strip()
    return float(t) if t else default


def read_frames(path: str) -> list:
    """[{"atoms": 0-based indices, "xyz": (n, 3) nm, "align": (n,), "displace": (n,)}, ...] in file order."""
    frames, cur = [], []
    for line in open(path):
        rec = line[:6].strip()
        if rec in ("ATOM", "HETATM"):
            cur.append((int(line[6:11]) - 1, float(line[30:38]), float(line[38:46]), float(line[46:54]),
                        _field(line, 54, 60, 1.0), _field(line, 60, 66, 1.0)))
        elif rec in ("END", "ENDMDL") and cur:
            frames.append(cur)
            cur = []
    if cur:
        frames.append(cur)
    out = []
    for f in frames:
        a = np.array(f, dtype=np.float64)
        out.append({"atoms": [int(v) for v in a[:, 0]], "xyz": a[:, 1:4] * 0.1, "align": a[:, 4], "displace": a[:, 5]})
    if not out:
        raise ValueError(f"{path}: no ATOM/HETATM records")
    return out


def frames_text(atoms, frames, align=None, displace=None) -> str:
    """Frames (list of (n, 3) nm arrays) in PLUMED's format (Angstrom %8.3f, weights %6.2f, END after each frame)."""
    out = []
    for k, xyz in enumerate(frames):
        al = np.ones(len(atoms)) if align is None else np.asarray(align[k], dtype=np.float64)
        di = np.ones(len(atoms)) if displace is None else np.asarray(displace[k], dtype=np.float64)
        for i, (a, x) in enumerate(zip(atoms, np.asarray(xyz, dtype=np.float64) * 10.0)):
            # columns: serial 7-11, name 13-16, resName 18-20, chain 22, resSeq 23-26, x/y/z 31-54, occ 55-60, beta 61-66
            out.append(f"ATOM  {a + 1:5d} {'X':<4s} {'RES':3s} {'A'}{1:4d}    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}"
                       f"{al[i]:6.2f}{di[i]:6.2f}")
        out.append("END")
    return "\n".join(out) + "\n"


def write_frames(path: str, atoms, frames, align=None, displace=None) -> None:
    with open(path, "w") as fh:
        fh.write(frames_text(atoms, frames, align, displace))
