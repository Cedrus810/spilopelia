"""Frames of a run whose CVs fall in a box, as a positions array for runtime.committor --frames-npy (or any other
restart); 2026-12-16, TODOLIST 1215 H65. MDTraj for the trajectory.

    PYTHONPATH=src python -m om_sampling.analysis.select_frames RUN_DIR --box "TS:x=-0.05,0.05[&y=lo,hi]" \
        [--top PDB] [--max 50] [--seed 1] [--out frames.npy]

RUN_DIR: an api run with run.trajectory (trajectory.dcd, frame k at step first_step + k * interval from the DCD
header) and colvar.dat (rows at segment boundaries). Frames whose colvar row (same step) lies in the box
(opes_dg.parse_state syntax) are kept; with more than --max of them, --max are drawn uniformly without replacement
(seeded). The trajectory must hold all atoms (a run.trajectory atom subset cannot restart a full System; refused if
--top / the topology disagree with the DCD). Output: frames.npy (n, n_atoms, 3) nm, frames.boxes.npy (n, 3, 3) nm when
the DCD has a unit cell, frames.json (the frame indices, steps, CV rows). --top default: the run's loader topology
(api config in RUN_DIR/config.resolved.yaml). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

from .opes_dg import parse_state, read_colvar


def run(run_dir, box_text, top=None, max_frames=50, seed=1, out=None) -> dict:
    import mdtraj as md
    dcd = os.path.join(run_dir, "trajectory.dcd")
    head = open(dcd, "rb").read(24)
    n_frames, first, interval, _ = struct.unpack("<4i", head[8:24])
    if top is None:
        import dataclasses
        from ..runtime.api import Job
        from ..spec.config import load_config
        cfg = load_config(os.path.join(run_dir, "config.resolved.yaml"))
        job = Job.from_config(dataclasses.replace(cfg, biases=(), extra={k: v for k, v in cfg.extra.items()
                                                                          if k != "sidecar"}),
                              outdir=os.path.join(os.path.dirname(os.path.abspath(out or dcd)), "_select_job"))
        if job.topology is None:
            raise ValueError("select_frames: the loader has no topology; give --top")
        t = md.load_dcd(dcd, top=md.Topology.from_openmm(job.topology))
    else:
        t = md.load_dcd(dcd, top=top)
    names, data = read_colvar(os.path.join(run_dir, "colvar.dat"))
    rows = {int(r[names.index("step")]): r for r in data}
    _, box = parse_state(box_text)
    keep = []
    for k in range(t.n_frames):
        st = first + k * interval
        r = rows.get(st)
        if r is None:
            continue
        if all(lo <= r[names.index(cv)] <= hi for cv, lo, hi in box):
            keep.append((k, st))
    n_cand = len(keep)
    if len(keep) > max_frames:
        rng = np.random.default_rng(seed)
        pick = sorted(rng.choice(len(keep), size=max_frames, replace=False))
        keep = [keep[i] for i in pick]
    out = out or os.path.join(run_dir, "frames.npy")
    idx = [k for k, _ in keep]
    np.save(out, t.xyz[idx].astype(np.float64))
    stem = os.path.splitext(out)[0]
    if t.unitcell_vectors is not None:
        np.save(stem + ".boxes.npy", t.unitcell_vectors[idx].astype(np.float64))
    meta = {"run_dir": run_dir, "box": box_text, "frames": idx, "steps": [s for _, s in keep],
            "n_candidates": n_cand, "n_trajectory_frames": int(t.n_frames),
            "rows": [{n: float(rows[s][names.index(n)]) for n in names} for _, s in keep]}
    with open(stem + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--box", required=True)
    ap.add_argument("--top", default=None)
    ap.add_argument("--max", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = run(a.run_dir, a.box, a.top, a.max, a.seed, a.out)
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
