"""Steered MD: constant-velocity pulling of one harmonic bias's centre, K independent replicas, Jarzynski work
summary (2026-12-16, TODOLIST 1215 H127).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.smd CONFIG OUTDIR [--replicas K]

CONFIG is an api config (system, cvs, static biases, run:) plus an `smd:` block:
    smd: {bias: <harmonic bias>, at_to: [...] (one value per CV of the bias, or one value), at_from: [...]
          (default the bias's at), steps: N (pulling steps; default run.steps), replicas: 8, seed_stride: 1}
The bias gets update_schedule [{step 0, at_from}, {step N, at_to}] (linear in step, applied at every run.segment_steps
boundary: spec/bias.py; the bias must have no schedule of its own); replica k runs OUTDIR/rep<k> with run.seed + k x
seed_stride and run.steps = N, through the normal resume path (rerunning continues unfinished replicas). Then
analysis.smd_work over the replicas (protocol work of the piecewise-constant switching, Jarzynski / cumulant dF with a
bootstrap se) -> OUTDIR/smd.json. No conclusions are written.

reverse: true + equil_steps: E (2026-12-16, TODOLIST 1215 H128): also K reverse replicas OUTDIR/rev<k> (seed + 1000 +
k x seed_stride): each first equilibrates E steps with the bias held at at_to (an in-process Context with the run's
Langevin settings and path A biases, starting from the loader's positions; the end positions kept in rev<k>/equil.npy,
reused on a rerun), then pulls at_to -> at_from over the same steps from there. smd_work's Crooks / BAR estimate over
forward + reverse final works goes into smd.json "bar".
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys


def _plan(cfg):
    o = dict(cfg.extra.get("smd") or {})
    unknown = set(o) - {"bias", "at_to", "at_from", "steps", "replicas", "seed_stride", "reverse", "equil_steps"}
    if unknown:
        raise ValueError(f"smd: unknown keys {sorted(unknown)}")
    byname = {b.name: b for b in cfg.biases}
    b = byname.get(o.get("bias"))
    if b is None or b.kind != "harmonic":
        raise ValueError(f"smd.bias must name a harmonic bias of the config, got {o.get('bias')!r}")
    if b.update_schedule:
        raise ValueError(f"smd: bias {b.name} already has an update_schedule")
    n = len(b.cvs)

    def vec(v, what):
        v = [float(v)] * n if isinstance(v, (int, float)) else [float(x) for x in v]
        if len(v) != n:
            raise ValueError(f"smd.{what}: one value or one per CV of {b.name} ({n})")
        return v
    if "at_to" not in o:
        raise ValueError("smd.at_to is required")
    at_to = vec(o["at_to"], "at_to")
    at_from = vec(o["at_from"], "at_from") if "at_from" in o else [float(x) for x in b.parameters["at"]]
    ro = dict(cfg.extra.get("run") or {})
    steps = int(o.get("steps", ro.get("steps", 0)))
    if steps < 1:
        raise ValueError("smd.steps (or run.steps) must be >= 1")
    if "seed" not in ro:
        raise ValueError("smd: the config needs run.seed (replica k uses seed + k * seed_stride)")
    rev = bool(o.get("reverse", False))
    eq = int(o.get("equil_steps", 0))
    if rev and eq < 1:
        raise ValueError("smd.reverse needs equil_steps >= 1 (equilibration at at_to before pulling back)")
    return b, at_from, at_to, steps, int(o.get("replicas", 8)), int(o.get("seed_stride", 1)), ro, rev, eq


def _equilibrate(cfg, held, steps, seed, out_npy):
    """Positions (nm, numpy) after `steps` Langevin steps with the bias held (no schedule); cached in out_npy."""
    import numpy as np
    if os.path.exists(out_npy):
        return np.load(out_npy)
    import openmm as mm
    import openmm.unit as u
    from .api import Job
    from .openmm_torchforce import PathABias
    biases = tuple(held if x.name == held.name else x for x in cfg.biases)
    extra = {kk: v for kk, v in cfg.extra.items() if kk != "smd"}
    extra["run"] = dict(extra.get("run") or {}, seed=seed)
    job = Job.from_config(dataclasses.replace(cfg, biases=biases, extra=extra),
                          outdir=os.path.join(os.path.dirname(out_npy), "_equil_job"))
    ro = job.run_opts
    PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
    integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                        ro["timestep_ps"] * u.picoseconds)
    integ.setRandomNumberSeed(seed)
    plat = mm.Platform.getPlatformByName(ro["platform"])
    props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
    c = mm.Context(job.system, integ, plat, props)
    if job.box is not None:
        c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                  else np.asarray(job.box, dtype=np.float64) * u.nanometer))
    c.setPositions(job.positions if isinstance(job.positions, u.Quantity)
                   else np.asarray(job.positions, dtype=np.float64) * u.nanometer)
    c.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, seed + 1000000)
    integ.step(steps)
    x = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, x)
    return x


def run(config_path, outdir, replicas=None) -> dict:
    from ..analysis.smd_work import run as work
    from ..spec.config import load_config
    from .api import Job
    cfg = load_config(config_path)
    b, at_from, at_to, steps, nrep, stride, ro, rev, eq = _plan(cfg)
    nrep = int(replicas or nrep)
    if nrep < 1:
        raise ValueError("smd: replicas must be >= 1")
    sched = ({"step": 0, "at": at_from}, {"step": steps, "at": at_to})
    pulled = type(b)(b.name, b.kind, b.cvs, dict(b.parameters, at=tuple(at_from)), update_schedule=sched)
    biases = tuple(pulled if x.name == b.name else x for x in cfg.biases)
    dirs = []
    for k in range(nrep):
        d = os.path.join(outdir, f"rep{k}")
        extra = {kk: v for kk, v in cfg.extra.items() if kk != "smd"}
        extra["run"] = dict(ro, steps=steps, seed=int(ro["seed"]) + k * stride)
        Job.from_config(dataclasses.replace(cfg, biases=biases, extra=extra), outdir=d).run(steps)
        dirs.append(d)
    rdirs = []
    if rev:
        import openmm.unit as u
        held = type(b)(b.name, b.kind, b.cvs, dict(b.parameters, at=tuple(at_to)))
        back = type(b)(b.name, b.kind, b.cvs, dict(b.parameters, at=tuple(at_to)),
                       update_schedule=({"step": 0, "at": at_to}, {"step": steps, "at": at_from}))
        rbiases = tuple(back if x.name == b.name else x for x in cfg.biases)
        for k in range(nrep):
            d = os.path.join(outdir, f"rev{k}")
            seed = int(ro["seed"]) + 1000 + k * stride
            x0 = _equilibrate(cfg, held, eq, seed, os.path.join(d, "equil.npy"))
            extra = {kk: v for kk, v in cfg.extra.items() if kk != "smd"}
            extra["run"] = dict(ro, steps=steps, seed=seed)
            Job.from_config(dataclasses.replace(cfg, biases=rbiases, extra=extra), outdir=d,
                            positions=x0 * u.nanometer).run(steps)
            rdirs.append(d)
    res = work(dirs, reverse=rdirs or None)
    last = res["series"][-1]
    out = {"bias": b.name, "at_from": at_from, "at_to": at_to, "steps": steps, "replicas": nrep,
           "dF_jarzynski": last["dF_jarzynski"], "dF_jarzynski_se": last.get("dF_jarzynski_se"),
           "W_mean": last["W_mean"], "W_sd": last["W_sd"], "work_final": res["work_final"], "runs": dirs,
           **({"bar": res["bar"], "reverse_runs": rdirs} if rdirs else {})}
    with open(os.path.join(outdir, "smd.json"), "w") as fh:
        json.dump(dict(out, series=res["series"]), fh, indent=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--replicas", type=int, default=None)
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir, a.replicas)
    print(json.dumps({k: v for k, v in r.items() if k != "runs"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
