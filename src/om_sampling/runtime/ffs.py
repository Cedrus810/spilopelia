"""Forward flux sampling (Allen, Warren & ten Wolde, PRL 94, 018104 (2005); direct FFS); 2026-12-16,
TODOLIST 1215 H29. One process, one resident Context.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.ffs CONFIG OUTDIR --cv x \
        --interfaces=-0.35,-0.2,0.0,0.2,0.35 [--basin-steps 200000] [--trials 50] [--check-every 10]
        [--max-trial-steps 50000] [--seed 1]

CONFIG: an api config (system loader, cvs, run:); biases ignored. State A = cv < lambda_0, B = cv >= lambda_n
(interfaces strictly increasing). Stage 0: one unbiased run in A from the loader's positions for --basin-steps, CVs
every --check-every steps; an exit = the first check with cv >= lambda_0 after having been below it (re-entering A
re-arms); the configurations at exits are stored and the flux Phi_0 = exits / simulated time (ps^-1). If the basin
run reaches B (cv >= lambda_n) it is put back to its last check inside A, so no time is spent in B (the flux is per
unit time in the A ensemble). Stage i
(i = 0 .. n-1): --trials shots, each from a configuration chosen uniformly (seeded numpy RNG) among the stored ones at
lambda_i, with its stored velocities (the outward crossing velocity matters; trials from the same configuration
differ through the Langevin noise, the Context's random stream advancing from trial to trial), until cv >= lambda_{i+1} (success; its configuration is stored
for stage i+1) or cv < lambda_0 (back in A) or --max-trial-steps (counted as failure). P_i = successes / trials;
k_AB = Phi_0 prod_i P_i. A stage with no success ends the run (k_AB = 0, reported as such). Output OUTDIR/ffs.json
(flux, P_i, successes, k_AB). The checks every --check-every steps discretize crossings (an excursion between checks
is not seen), as in any FFS on stored frames. No conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np

from .committor import _nm


def run(config_path, outdir, cv, interfaces, basin_steps=200000, trials=50, check_every=10,
        max_trial_steps=50000, seed=1) -> dict:
    import openmm as mm
    import openmm.unit as u
    from ..spec.config import load_config
    from .api import Job
    from .openmm_torchforce import PathABias
    lam = [float(v) for v in interfaces]
    if len(lam) < 2 or any(b <= a for a, b in zip(lam, lam[1:])):
        raise ValueError("--interfaces: at least two, strictly increasing")
    cfg = load_config(config_path)
    cfg = dataclasses.replace(cfg, biases=(), extra={k: v for k, v in cfg.extra.items() if k != "sidecar"})
    job = Job.from_config(cfg, outdir=os.path.join(outdir, "_job"))
    ro = job.run_opts
    pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
    if cv not in pa.cv_names:
        raise ValueError(f"--cv {cv!r} not in the CVs {pa.cv_names}")
    ci = pa.cv_names.index(cv)
    plat = mm.Platform.getPlatformByName(ro["platform"])
    props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
    integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                        ro["timestep_ps"] * u.picoseconds)
    integ.setRandomNumberSeed(ro["seed"])
    c = mm.Context(job.system, integ, plat, props)
    if job.box is not None:
        c.setPeriodicBoxVectors(*_nm(job.box))
    c.setPositions(_nm(job.positions))
    c.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, ro["seed"] + 1000000)
    rng = np.random.default_rng(seed)
    q = lambda: float(pa.cv_values(c)[ci])                       # noqa: E731
    # stage 0: flux out of A through lambda_0
    if q() >= lam[0]:
        raise ValueError(f"the start has {cv} = {q():.4f} >= lambda_0: start in A")
    confs, armed, steps, resets = [], False, 0, 0
    last_a = c.getState(getPositions=True, getVelocities=True)
    while steps < basin_steps:
        integ.step(check_every)
        steps += check_every
        x = q()
        if x < lam[0]:
            armed = True
            last_a = c.getState(getPositions=True, getVelocities=True)
            continue
        if armed:
            confs.append(c.getState(getPositions=True, getVelocities=True))
            armed = False
        if x >= lam[-1]:                     # reached B: back to the last check in A (time in B must not count)
            c.setState(last_a)
            resets += 1
    t_ps = steps * float(ro["timestep_ps"])
    flux = len(confs) / t_ps
    stages, k = [], flux
    for i in range(len(lam) - 1):
        if not confs:
            k = 0.0
            break
        nxt, succ = [], 0
        for _ in range(trials):
            c.setState(confs[int(rng.integers(len(confs)))])   # stored positions AND velocities (the crossing
            n = 0
            while n < max_trial_steps:
                integ.step(check_every)
                n += check_every
                x = q()
                if x >= lam[i + 1]:
                    succ += 1
                    nxt.append(c.getState(getPositions=True, getVelocities=True))
                    break
                if x < lam[0]:
                    break
        p = succ / trials
        stages.append({"from": lam[i], "to": lam[i + 1], "trials": trials, "successes": succ, "P": p})
        k *= p
        confs = nxt
    out = {"cv": cv, "interfaces": lam, "basin_ps": t_ps, "basin_resets_from_B": resets, "exits": int(round(flux * t_ps)), "flux_per_ps": flux,
           "stages": stages, "k_AB_per_ps": k, "complete": len(stages) == len(lam) - 1}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "ffs.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--cv", required=True)
    ap.add_argument("--interfaces", required=True)
    ap.add_argument("--basin-steps", type=int, default=200000)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--max-trial-steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir, a.cv, [float(v) for v in a.interfaces.split(",")], a.basin_steps, a.trials,
            a.check_every, a.max_trial_steps, a.seed)
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
