"""Transition path sampling, two-way shooting with flexible path length (Dellago, Bolhuis & Chandler, J. Chem. Phys.
108, 9236 (1998); acceptance for flexible length: Bolhuis et al., Annu. Rev. Phys. Chem. 53, 291 (2002)); 2026-12-16,
TODOLIST 1215 H104. One process, two resident Contexts (forward / backward half).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.tps CONFIG OUTDIR --A "A:x=-2,-0.3" \
        --B "B:x=0.3,2" [--trials 100] [--init-shots 50] [--max-steps 20000] [--frame-every 10] [--pdb start.pdb]

CONFIG: an api config (system loader, cvs, run:); biases ignored (unbiased Langevin dynamics, run.temperature_K /
friction_per_ps / timestep_ps). A path is a list of frames (positions, every --frame-every steps) from A to B.
Initial path: shots from the loader's positions or --pdb (fresh velocities, both halves) until one half ends in A and
the other in B (at most --init-shots). Trial move: a shooting frame drawn uniformly among the n interior frames (CVs
outside A and B) of the current path; fresh Maxwell-Boltzmann velocities v (seed run.seed + 1000000 + trial); half 1
runs with v, half 2 with -v, each until A or B (checked every --frame-every steps) or --max-steps; the new path is
half 2 reversed + the shooting frame + half 1, oriented A -> B. Accepted when one half ends in A and the other in B and
a uniform draw < min(1, n_old / n_new) (full velocity resampling with stochastic dynamics: the generation
probabilities cancel up to the uniform choice of the shooting frame). Langevin halves are not exact time reverses
(stated, as in runtime.aimless).

Output (OUTDIR): tps.json (per trial: shooting frame index and CVs, outcomes, path frames, accepted; summary:
acceptance, mean path length in steps), paths.dat (rows `trial frame <cvs>` of every accepted path, the initial path
as trial -1), checkpoint/ (current path positions npz, the two Contexts' OpenMM checkpoints (integrator noise state),
state.json with the RNG state and the trial counter; rerunning
the same command continues up to --trials). Path frames are kept in memory and on disk as float32 positions of all
atoms (frames x atoms x 3): size the run accordingly. No conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np

from .committor import _in_box, _nm
from .path_start import load_frame, record, stop


def run(config_path, outdir, a_box, b_box, trials=100, init_shots=50, max_steps=20000, frame_every=10, pdb=None,
        seed=1, frames_npy=None, frame=0) -> dict:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from ..spec.config import load_config
    from .api import Job
    from .openmm_torchforce import PathABias
    cfg = load_config(config_path)
    cfg = dataclasses.replace(cfg, biases=(), extra={k: v for k, v in cfg.extra.items() if k != "sidecar"})
    os.makedirs(outdir, exist_ok=True)
    job = Job.from_config(cfg, outdir=os.path.join(outdir, "_job"))
    ro = job.run_opts
    pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
    names = pa.cv_names
    for cv, _, _ in list(a_box) + list(b_box):
        if cv not in names:
            raise ValueError(f"state CV {cv!r} not in the config's CVs {names}")
    plat = mm.Platform.getPlatformByName(ro["platform"])
    props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
    T = ro["temperature_K"] * u.kelvin
    ctx = []
    for h in range(2):
        integ = mm.LangevinMiddleIntegrator(T, ro["friction_per_ps"] / u.picosecond, ro["timestep_ps"] * u.picoseconds)
        integ.setRandomNumberSeed(ro["seed"] + h)
        ctx.append(mm.Context(job.system, integ, plat, props))
    if frames_npy is not None:
        x, b = load_frame(frames_npy, frame)
        pos0, box = _nm(x), (_nm(b) if b is not None else None if job.box is None else _nm(job.box))
    elif pdb is not None:
        f = app.PDBFile(pdb)
        pos0, box = _nm(f.getPositions()), f.topology.getPeriodicBoxVectors()
    else:
        pos0, box = _nm(job.positions), (None if job.box is None else _nm(job.box))
    for c in ctx:
        if box is not None:
            c.setPeriodicBoxVectors(*box)
        c.setPositions(pos0)

    def cvs_of(c):
        return [float(v) for v in pa.cv_values(c)]

    def state_of(cv):
        d = dict(zip(names, cv))
        return "A" if _in_box(d, a_box) else ("B" if _in_box(d, b_box) else None)

    def half(c, pos, vel):
        c.setPositions(pos * u.nanometer)
        c.setVelocities(vel * u.nanometer / u.picosecond)
        frames, cvl, steps, outcome = [], [], 0, None
        while steps < max_steps:
            c.getIntegrator().step(frame_every)
            steps += frame_every
            frames.append(c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
                          .astype(np.float32))
            cvl.append(cvs_of(c))
            outcome = state_of(cvl[-1])
            if outcome is not None:
                break
        return outcome, frames, cvl

    def shoot(pos, k):
        c0 = ctx[0]
        c0.setPositions(pos * u.nanometer)
        c0.setVelocitiesToTemperature(T, ro["seed"] + 1000000 + k)
        v = c0.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
        cv0 = cvs_of(c0)
        o1, f1, c1 = half(ctx[0], pos, v)
        o2, f2, c2 = half(ctx[1], pos, -v)
        if {o1, o2} != {"A", "B"}:
            return o1, o2, None, None, cv0
        frames = f2[::-1] + [pos.astype(np.float32)] + f1
        cvl = c2[::-1] + [cv0] + c1
        if o1 == "A":                                      # orient A -> B
            frames, cvl = frames[::-1], cvl[::-1]
        return o1, o2, frames, cvl, cv0

    ck = os.path.join(outdir, "checkpoint")
    os.makedirs(ck, exist_ok=True)
    st_path, path_npz = os.path.join(ck, "state.json"), os.path.join(ck, "path.npz")
    paths_dat = os.path.join(outdir, "paths.dat")
    rng = np.random.default_rng(seed)
    if os.path.exists(st_path):                          # resume
        st = json.load(open(st_path))
        rng.bit_generator.state = st["rng"]
        log, done = st["log"], st["trials_done"]
        path_id, initial = st.get("path_id"), st.get("initial")          # None in a checkpoint from before T148
        z = np.load(path_npz)
        frames, cvl = list(z["frames"]), [list(r) for r in z["cvs"]]
        for h, c in enumerate(ctx):                      # integrator RNG state (Langevin noise) with the checkpoint
            c.loadCheckpoint(open(os.path.join(ck, f"half{h}.chk"), "rb").read())
        lines = open(paths_dat).readlines()[:st["paths_lines"]]
        open(paths_dat, "w").writelines(lines)
    else:
        frames, path_id, initial = None, -1, {"shots": []}
        p0 = np.asarray(pos0.value_in_unit(u.nanometer) if isinstance(pos0, u.Quantity) else pos0, dtype=np.float64)
        for k in range(init_shots):
            o1, o2, fr, cl, _ = shoot(p0, -1 - k)
            initial["shots"].append({"velocity_seed": ro["seed"] + 999999 - k, "outcomes": [o1, o2], "stop": [stop(o1), stop(o2)]})
            if fr is not None:
                frames, cvl = fr, cl
                break
        if frames is None:
            raise RuntimeError(f"tps: no reactive path from the start configuration in {init_shots} shots")
        log, done = [], 0
        with open(paths_dat, "w") as fh:
            fh.write("#! FIELDS trial frame " + " ".join(names) + "\n")
            for j, cv in enumerate(cvl):
                fh.write(f"-1 {j} " + " ".join(f"{v:.10e}" for v in cv) + "\n")

    def save():
        for h, c in enumerate(ctx):
            with open(os.path.join(ck, f"half{h}.chk.tmp"), "wb") as f:
                f.write(c.createCheckpoint())
            os.replace(os.path.join(ck, f"half{h}.chk.tmp"), os.path.join(ck, f"half{h}.chk"))
        np.savez(path_npz + ".tmp.npz", frames=np.array(frames), cvs=np.array(cvl))
        os.replace(path_npz + ".tmp.npz", path_npz)
        st = {"path_id": path_id, "initial": initial, "rng": rng.bit_generator.state, "log": log, "trials_done": done,
              "paths_lines": sum(1 for _ in open(paths_dat))}
        with open(st_path + ".tmp", "w") as f:
            json.dump(st, f)
        os.replace(st_path + ".tmp", st_path)

    save()
    while done < trials:
        interior = [j for j, cv in enumerate(cvl) if state_of(cv) is None]
        j = interior[int(rng.integers(len(interior)))]
        o1, o2, fr, cl, cv0 = shoot(frames[j].astype(np.float64), done)
        ok = False
        n_new = None
        if fr is not None:
            n_new = sum(1 for cv in cl if state_of(cv) is None)
            ok = rng.random() < min(1.0, len(interior) / max(n_new, 1))
        log.append({"trial": done, "shooting_frame": j, "shooting_point": dict(zip(names, cv0)),
                    "outcomes": [o1, o2], "frames": None if fr is None else len(fr), "accepted": bool(ok),
                    "path_from": path_id, "stop": [stop(o1), stop(o2)], "velocity_seed": ro["seed"] + 1000000 + done,
                    "integrator_seeds": [ro["seed"], ro["seed"] + 1]})
        if ok:
            frames, cvl, path_id = fr, cl, done
            with open(paths_dat, "a") as fh:
                for jj, cv in enumerate(cvl):
                    fh.write(f"{done} {jj} " + " ".join(f"{v:.10e}" for v in cv) + "\n")
        done += 1
        save()
    acc = [e for e in log if e["accepted"]]
    lens = [e["frames"] for e in acc]
    out = {"trials": len(log), "accepted": len(acc), "acceptance": len(acc) / len(log) if log else None,
           "mean_path_steps": float(np.mean(lens)) * frame_every if lens else None, "frame_every": frame_every,
           "start_record": record(pdb, frames_npy, frame), "initial": initial,
           "log": log}
    with open(os.path.join(outdir, "tps.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    from ..analysis.opes_dg import parse_state
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--A", dest="a", required=True)
    ap.add_argument("--B", dest="b", required=True)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--init-shots", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--frame-every", type=int, default=10)
    ap.add_argument("--pdb", default=None)
    ap.add_argument("--frames-npy", default=None, help="start from frame --frame of analysis.select_frames output")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir, parse_state(a.a)[1], parse_state(a.b)[1], a.trials, a.init_shots, a.max_steps,
            a.frame_every, a.pdb, a.seed, a.frames_npy, a.frame)
    print(json.dumps({k: v for k, v in r.items() if k != "log"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
