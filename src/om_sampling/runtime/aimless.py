"""Aimless shooting transition path sampling (Peters & Trout, J. Chem. Phys. 125, 054108 (2006)); 2026-12-16,
TODOLIST 1215 H27. One process, two resident Contexts (forward / backward half).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.aimless CONFIG OUTDIR --A "A:x=-2,-0.3" \
        --B "B:x=0.3,2" [--shots 50] [--dt-steps 10] [--max-steps 20000] [--check-every 10] [--pdb start.pdb]

CONFIG: an api config (system loader, cvs, run:); biases ignored (unbiased dynamics). The first shooting point is the
loader's positions or --pdb (ideally near the barrier). One shot: fresh Maxwell-Boltzmann velocities v at the
shooting point (seed run.seed + 1000000 + shot), half 1 integrated with v and half 2 with -v (each its own Context,
integrator seeds run.seed and run.seed + 1), each until its CVs (every --check-every steps) fall in A or B or
--max-steps; the shot is accepted when one half ends in A and the other in B. After an accepted shot the next shooting
point is, with probability 1/2 each (seeded numpy RNG), the configuration of half 1 or half 2 after --dt-steps steps
(the "+- dt" points of the aimless scheme); after a rejected shot the shooting point is kept. Output OUTDIR/aimless.json:
per shot the shooting point's CVs, the two outcomes, accepted, path length; summary acceptance. The shooting points
with outcomes are the input of a likelihood-maximization reaction-coordinate analysis (not done here). Langevin
dynamics is stochastic, so the two halves are not exact time reverses: the usual aimless-shooting practice with
thermostatted dynamics, stated here. No conclusions are written.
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


def run(config_path, outdir, a_box, b_box, shots=50, dt_steps=10, max_steps=20000, check_every=10, pdb=None,
        seed=1, frames_npy=None, frame=0) -> dict:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from ..spec.config import load_config
    from .api import Job
    from .openmm_torchforce import PathABias
    cfg = load_config(config_path)
    cfg = dataclasses.replace(cfg, biases=(), extra={k: v for k, v in cfg.extra.items() if k != "sidecar"})
    job = Job.from_config(cfg, outdir=os.path.join(outdir, "_job"))
    ro = job.run_opts
    pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
    names = pa.cv_names
    for cv, _, _ in list(a_box) + list(b_box):
        if cv not in names:
            raise ValueError(f"state CV {cv!r} not in the config's CVs {names}")
    if check_every > dt_steps and dt_steps > 0 and check_every % dt_steps:
        raise ValueError("--check-every must be a multiple of --dt-steps or smaller than it")
    plat = mm.Platform.getPlatformByName(ro["platform"])
    props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
    ctx = []
    for h in range(2):
        integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                            ro["timestep_ps"] * u.picoseconds)
        integ.setRandomNumberSeed(ro["seed"] + h)
        ctx.append(mm.Context(job.system, integ, plat, props))
    if frames_npy is not None:
        x, b = load_frame(frames_npy, frame)
        pos, box = _nm(x), (_nm(b) if b is not None else None if job.box is None else _nm(job.box))
    elif pdb is not None:
        f = app.PDBFile(pdb)
        pos, box = _nm(f.getPositions()), f.topology.getPeriodicBoxVectors()
    else:
        pos, box = _nm(job.positions), (None if job.box is None else _nm(job.box))
    rng = np.random.default_rng(seed)

    def half(c, state):
        c.setState(state)
        steps, dt_state, outcome = 0, None, None
        while steps < max_steps:
            n = min(check_every, dt_steps - steps) if dt_state is None and steps < dt_steps else check_every
            c.getIntegrator().step(n)
            steps += n
            if dt_state is None and steps >= dt_steps:
                dt_state = c.getState(getPositions=True, getVelocities=True)
            vals = dict(zip(names, pa.cv_values(c)))
            if _in_box(vals, a_box):
                outcome = "A"
                break
            if _in_box(vals, b_box):
                outcome = "B"
                break
        return outcome, steps, dt_state

    c0 = ctx[0]
    if box is not None:
        c0.setPeriodicBoxVectors(*box)
    c0.setPositions(pos)
    sp = c0.getState(getPositions=True)                         # shooting point (positions; velocities drawn per shot)
    log, acc, src = [], 0, {"shot": None, "half": None}          # src: the accepted shot whose +-dt point is shot from
    for k in range(shots):
        c0.setState(sp)
        c0.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, ro["seed"] + 1000000 + k)
        fwd = c0.getState(getPositions=True, getVelocities=True)
        sp_cvs = {n: float(v) for n, v in zip(names, pa.cv_values(c0))}
        c0.setVelocities(-fwd.getVelocities(asNumpy=True))
        bwd = c0.getState(getPositions=True, getVelocities=True)
        o1, n1, s1 = half(ctx[0], fwd)
        o2, n2, s2 = half(ctx[1], bwd)
        ok = {o1, o2} == {"A", "B"}
        log.append({"shot": k, "shooting_point": sp_cvs, "outcomes": [o1, o2], "accepted": ok,
                    "path_steps": n1 + n2, "stop": [stop(o1), stop(o2)], "point_from": src,
                    "velocity_seed": ro["seed"] + 1000000 + k, "integrator_seeds": [ro["seed"], ro["seed"] + 1]})
        if ok:
            acc += 1
            h = 1 if rng.random() < 0.5 else 2
            nxt = s1 if h == 1 else s2
            if nxt is not None:
                sp, src = nxt, {"shot": k, "half": h}
    out = {"shots": shots, "accepted": acc, "acceptance": acc / shots if shots else None, "dt_steps": dt_steps,
           "start_record": record(pdb, frames_npy, frame),
           "log": log}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "aimless.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    from ..analysis.opes_dg import parse_state
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--A", dest="a", required=True)
    ap.add_argument("--B", dest="b", required=True)
    ap.add_argument("--shots", type=int, default=50)
    ap.add_argument("--dt-steps", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--pdb", default=None)
    ap.add_argument("--frames-npy", default=None, help="start from frame --frame of analysis.select_frames output")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir, parse_state(a.a)[1], parse_state(a.b)[1], a.shots, a.dt_steps, a.max_steps,
            a.check_every, a.pdb, a.seed, a.frames_npy, a.frame)
    print(json.dumps({k: v for k, v in r.items() if k != "log"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
