"""Where a path-sampling start comes from: one record shared by committor, aimless and tps (2026-12-22, plan 12-16 T148).

    {"source": "loader" | "pdb" | "frames", "file", "index",                 the structure that was used
     "selected_from": {"run_dir", "trajectory_frame", "step", "cvs"}}        if analysis.select_frames wrote the file
                                                                             (F.json next to F.npy)
Every shot records its velocity seed, integrator seed(s) and "stop" per trajectory: "A" / "B" (reached), or "max_steps" (cut
off undecided). analysis.path_trace follows a shot or path back to this record.
"""
from __future__ import annotations

import json
import os

import numpy as np


def frame_record(npy: str, index: int) -> dict:
    out = {"source": "frames", "file": os.path.abspath(npy), "index": int(index)}
    meta = os.path.splitext(npy)[0] + ".json"
    if os.path.exists(meta):
        with open(meta) as fh:
            m = json.load(fh)
        if "frames" in m and index < len(m["frames"]):
            out["selected_from"] = {"run_dir": os.path.abspath(m["run_dir"]), "trajectory_frame": m["frames"][index],
                                    "step": m["steps"][index], "cvs": m["rows"][index]}
    return out


def record(pdb=None, npy=None, index: int = 0) -> dict:
    if npy is not None:
        return frame_record(npy, index)
    return {"source": "loader"} if pdb is None else {"source": "pdb", "file": os.path.abspath(pdb)}


def load_frame(npy: str, index: int, boxes: str | None = None):
    """(positions (N, 3), box (3, 3) or None), nm; the boxes file select_frames writes is found by name"""
    x = np.load(npy)
    if x.ndim != 3 or not 0 <= index < len(x):
        raise ValueError(f"{npy}: (frames, atoms, 3) needed and frame {index} in it, got {x.shape}")
    b = boxes or os.path.splitext(npy)[0] + ".boxes.npy"
    return np.asarray(x[index], dtype=np.float64), (np.asarray(np.load(b)[index], dtype=np.float64) if os.path.exists(b) else None)


def stop(outcome) -> str:
    return outcome if outcome in ("A", "B") else "max_steps"
