"""Committor (p_B) shooting from one configuration (2026-12-16, TODOLIST 1215 H21).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.committor CONFIG OUTDIR --shots 32 \
        --A "A:x=-2,-0.3" --B "B:x=0.3,2" [--max-steps 20000] [--check-every 50] [--threads 4] [--pdb start.pdb]

CONFIG is an api config (system loader, cvs, run:); its biases are ignored (shots are unbiased: committors are
properties of the unbiased dynamics). Start: the loader's positions, or --pdb (positions and box from a PDB file, e.g.
a frame written from a trajectory). Shot k: its own Context on the same System, integrator seed run.seed + k, velocities
from Maxwell-Boltzmann with seed run.seed + 1000000 + k (fresh velocities each shot: the usual committor estimate),
run until the CVs (read every --check-every steps, float64 readout) fall inside box A or box B
(analysis.opes_dg.parse_state syntax), or --max-steps (undecided). p_B = n_B / (n_A + n_B), standard error
sqrt(p (1 - p) / n) over decided shots. --threads > 1 (CUDA / OpenCL only, as runtime.reus) steps shots concurrently.
Output OUTDIR/committor.json (per shot: outcome, steps, final CVs). No conclusions are written.

Many starting points (2026-12-16, TODOLIST 1215 H64): --frames-npy F.npy (array (n_frames, n_atoms, 3), nm; e.g. frames
selected near a putative transition state by analysis.select_frames, with --boxes-npy F.boxes.npy) or --traj TRAJ [--top PDB] [--frame-list i,j,...] (MDTraj; the frames'
unit cells as boxes): every frame gets --shots shots in OUTDIR/frame<i>/, and
OUTDIR/pb_histogram.json holds p_B per frame, its mean and standard deviation, a 10-bin histogram on [0, 1], and
sd_binomial = sqrt(mean p_B (1 - p_B) / n): the spread a perfect reaction coordinate would give from the finite number
of shots alone (Peters, J. Chem. Phys. 2006; the p_B histogram test). No conclusions are written.
--frame-seeds shared (default): shot k uses the seeds above in every frame, so frames are compared under the same noise and
their p_B are correlated. independent (2026-12-24): frame i (its number in the file, not its place in --frame-list) uses the
seeds run.seed + i * shots + k (velocities + 1000000), so a subset of frames repeats the shots of the full run exactly;
take this one for the histogram test, whose sd_binomial assumes independent frames.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .path_start import frame_record, record, stop


def _nm(v):
    """positions / box vectors with units: as given if they carry units (Quantity, or a list of Quantities), else nm."""
    import openmm.unit as u
    if isinstance(v, u.Quantity) or (len(v) and isinstance(v[0], u.Quantity)):
        return v
    return np.asarray(v, dtype=np.float64) * u.nanometer


def _in_box(vals: dict, box) -> bool:
    return all(lo <= vals[cv] <= hi for cv, lo, hi in box)


def shoot(config_path, outdir, shots, a_box, b_box, max_steps=20000, check_every=50, threads=1, pdb=None,
          positions=None, box_nm=None, start=None, seed_offset=0) -> dict:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from ..spec.config import load_config
    from .api import Job
    from .openmm_torchforce import PathABias
    cfg = load_config(config_path)
    import dataclasses
    cfg = dataclasses.replace(cfg, biases=(), extra={k: v for k, v in cfg.extra.items() if k not in ("sidecar",)})
    job = Job.from_config(cfg, outdir=os.path.join(outdir, "_job"))
    ro = job.run_opts
    seed = ro["seed"] + int(seed_offset)
    if threads > 1 and ro["platform"] not in ("CUDA", "OpenCL"):
        raise ValueError("--threads > 1 only on CUDA / OpenCL (Reference / CPU Langevin random numbers are shared)")
    pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
    names = pa.cv_names
    for cv, _, _ in list(a_box) + list(b_box):
        if cv not in names:
            raise ValueError(f"state CV {cv!r} not in the config's CVs {names}")
    if positions is not None:                          # one frame of --frames-npy / --traj (nm)
        pos = np.asarray(positions, dtype=np.float64)
        box = job.box if box_nm is None else np.asarray(box_nm, dtype=np.float64)
    elif pdb is not None:
        f = app.PDBFile(pdb)
        pos, box = f.getPositions(), f.topology.getPeriodicBoxVectors()
    else:
        pos, box = job.positions, job.box
    plat = mm.Platform.getPlatformByName(ro["platform"])
    props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}

    def one(k):
        integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                            ro["timestep_ps"] * u.picoseconds)
        integ.setRandomNumberSeed(seed + k)
        c = mm.Context(job.system, integ, plat, props)
        if box is not None:
            c.setPeriodicBoxVectors(*_nm(box))
        c.setPositions(_nm(pos))
        c.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, seed + 1000000 + k)
        steps, outcome = 0, None
        vals = dict(zip(names, pa.cv_values(c)))
        while steps < max_steps:
            integ.step(check_every)
            steps += check_every
            vals = dict(zip(names, pa.cv_values(c)))
            if _in_box(vals, a_box):
                outcome = "A"
                break
            if _in_box(vals, b_box):
                outcome = "B"
                break
        del c
        return {"shot": k, "outcome": outcome, "stop": stop(outcome), "velocity_seed": seed + 1000000 + k,
                "integrator_seed": seed + k, "steps": steps, "cvs": {n: float(v) for n, v in vals.items()}}

    if threads > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as pool:
            res = list(pool.map(one, range(shots)))
    else:
        res = [one(k) for k in range(shots)]
    na = sum(r["outcome"] == "A" for r in res)
    nb = sum(r["outcome"] == "B" for r in res)
    n = na + nb
    p = nb / n if n else None
    out = {"shots": shots, "n_A": na, "n_B": nb, "undecided": shots - n, "p_B": p,
           "p_B_se": None if not n else math.sqrt(p * (1 - p) / n), "max_steps": max_steps,
           "check_every": check_every, "start": pdb or "loader positions",
           "start_record": start or record(pdb), "per_shot": res}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "committor.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def shoot_frames(config_path, outdir, shots, a_box, b_box, frames, boxes=None, max_steps=20000, check_every=50,
                 threads=1, labels=None, npy=None, frame_seeds="shared") -> dict:
    """Committor of every frame (positions (n_frames, n_atoms, 3) nm) and the p_B histogram summary. labels: the frames' own
    numbers (default 0, 1, ...); with frame_seeds "independent" they set the seeds."""
    if frame_seeds not in ("shared", "independent"):
        raise ValueError(f"frame_seeds must be 'shared' or 'independent', got {frame_seeds!r}")
    pbs, per = [], []
    for i, x in enumerate(frames):
        lab = i if labels is None else labels[i]
        r = shoot(config_path, os.path.join(outdir, f"frame{lab}"), shots, a_box, b_box, max_steps, check_every,
                  threads, positions=x, box_nm=None if boxes is None else boxes[i],
                  start=frame_record(npy, lab) if npy else {"source": "frames", "file": None, "index": int(lab)},
                  seed_offset=int(lab) * shots if frame_seeds == "independent" else 0)
        per.append({"frame": int(lab), "p_B": r["p_B"], "n_A": r["n_A"], "n_B": r["n_B"], "undecided": r["undecided"]})
        if r["p_B"] is not None:
            pbs.append(r["p_B"])
    pb = np.array(pbs)
    n_dec = [q["n_A"] + q["n_B"] for q in per if q["p_B"] is not None]
    out = {"frames": per, "shots": shots, "frame_seeds": frame_seeds}
    if len(pb):
        m = float(pb.mean())
        out.update({"p_B_mean": m, "p_B_sd": float(pb.std(ddof=1)) if len(pb) > 1 else None,
                    "sd_binomial": math.sqrt(m * (1 - m) / float(np.mean(n_dec))),
                    "histogram": np.histogram(pb, bins=10, range=(0.0, 1.0))[0].tolist()})
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "pb_histogram.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    from ..analysis.opes_dg import parse_state
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--shots", type=int, default=32)
    ap.add_argument("--A", dest="a", required=True)
    ap.add_argument("--B", dest="b", required=True)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--check-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pdb", default=None)
    ap.add_argument("--frames-npy", default=None, help="(n_frames, n_atoms, 3) nm: one committor per frame")
    ap.add_argument("--boxes-npy", default=None, help="(n_frames, 3, 3) nm boxes for --frames-npy (default the loader's)")
    ap.add_argument("--traj", default=None, help="trajectory (MDTraj): one committor per frame")
    ap.add_argument("--top", default=None)
    ap.add_argument("--frame-list", default=None, help="i,j,... frames of --traj / --frames-npy (default all)")
    ap.add_argument("--frame-seeds", choices=("shared", "independent"), default="shared",
                    help="the same seeds in every frame, or a frame's own seeds from its number")
    a = ap.parse_args(argv)
    if a.frames_npy or a.traj:
        boxes = None
        if a.frames_npy:
            frames = np.load(a.frames_npy)
            boxes = None if a.boxes_npy is None else np.load(a.boxes_npy)
        else:
            import mdtraj as md
            t = md.load(a.traj, top=a.top)
            frames = t.xyz.astype(np.float64)
            boxes = None if t.unitcell_vectors is None else t.unitcell_vectors.astype(np.float64)
        idx = list(range(len(frames))) if a.frame_list is None else [int(v) for v in a.frame_list.split(",")]
        r = shoot_frames(a.config, a.outdir, a.shots, parse_state(a.a)[1], parse_state(a.b)[1], frames[idx],
                         None if boxes is None else boxes[idx], a.max_steps, a.check_every, a.threads, idx, a.frames_npy or a.traj,
                         a.frame_seeds)
        print(json.dumps({k: v for k, v in r.items() if k != "frames"}))
        return 0
    r = shoot(a.config, a.outdir, a.shots, parse_state(a.a)[1], parse_state(a.b)[1], a.max_steps, a.check_every,
              a.threads, a.pdb)
    print(json.dumps({k: v for k, v in r.items() if k != "per_shot"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
