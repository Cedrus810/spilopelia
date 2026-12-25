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

reverse: true: also K reverse replicas OUTDIR/rev<k>, pulled at_to -> at_from over the same steps (2026-12-16, H128);
smd_work's Crooks / BAR estimate over forward + reverse final works goes into smd.json "bar".

Starting structures (2026-12-22, plan 12-16 tickets T138 / T139). The work estimators assume that every pull starts from
the canonical ensemble of its own end point:
    start: fixed        (default, as before) forward replicas start from the loader's positions with new velocities. That
                        is ONE configuration, not an ensemble: right only if the first segments relax it, or if the
                        loader's structure was meant as a fixed start. Reverse replicas always equilibrate.
    start: equilibrate  forward replicas too: equil_steps Langevin steps with the bias held at their end point, each with
                        its own seed, from the loader's positions.
    starts: {forward: a.npz, reverse: b.npz}   already equilibrated structures: positions (m, N, 3) nm and optionally box
                        (m, 3, 3) nm; replica k takes entry k, so m >= replicas (no structure is used twice). A
                        direction that is not listed follows `start`.
Equilibrated starts are kept in <replica>/equil.npz with the box and what they were made from (EQUIL_KEYS and the
initial positions). A rerun uses the file only if all of that is unchanged; otherwise, or if the file cannot be read, it
is made again - unless the pull itself has already started, then the changed fields are an error.

Seeds: forward pull seed + k x seed_stride, reverse pull + 1000, forward equilibration + 2000000, reverse equilibration
+ 3000000; the integrator seeds of one plan must all differ (checked before anything runs).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys


def _plan(cfg):
    o = dict(cfg.extra.get("smd") or {})
    unknown = set(o) - {"bias", "at_to", "at_from", "steps", "replicas", "seed_stride", "reverse", "equil_steps", "start",
                        "starts"}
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
    start, files = o.get("start", "fixed"), dict(o.get("starts") or {})
    if start not in ("fixed", "equilibrate"):
        raise ValueError(f"smd.start: fixed or equilibrate, got {start!r}")
    if set(files) - {"forward", "reverse"} or ("reverse" in files and not rev):
        raise ValueError("smd.starts takes forward and, with reverse: true, reverse")
    if eq < 1 and ((rev and "reverse" not in files) or (start == "equilibrate" and "forward" not in files)):
        raise ValueError("smd: equilibrated starts need equil_steps >= 1 (reverse replicas and start: equilibrate)")
    return b, at_from, at_to, steps, int(o.get("replicas", 8)), int(o.get("seed_stride", 1)), ro, rev, eq, start, files


SEED_OFFSET = {"rep": 0, "rev": 1000, "equil_rep": 2_000_000, "equil_rev": 3_000_000}
EQUIL_KEYS = ("system", "particles", "cvs", "biases", "end_point", "seed", "equil_steps", "run")


def seed_plan(seed: int, nrep: int, stride: int, reverse: bool, equil_forward: bool) -> dict:
    """{(role, k): integrator seed}; refuses a plan in which two trajectories would get the same noise."""
    roles = ["rep"] + (["rev", "equil_rev"] if reverse else []) + (["equil_rep"] if equil_forward else [])
    out = {(r, k): seed + SEED_OFFSET[r] + k * stride for r in roles for k in range(nrep)}
    seen = {}
    for key, v in out.items():
        if v in seen:
            raise ValueError(f"smd: {seen[v][0]}{seen[v][1]} and {key[0]}{key[1]} would both use seed {v} (replicas "
                             f"{nrep}, seed_stride {stride}); choose another seed_stride")
        seen[v] = key
    return out


def _equil_meta(cfg, held, steps, seed, n_particles) -> dict:
    ro = dict(cfg.extra.get("run") or {})
    d = {"system": cfg.extra.get("system") or cfg.extra.get("system_loader"), "particles": int(n_particles),
         "cvs": [c.to_dict() for c in cfg.cvs],
         "biases": [(held if x.name == held.name else x).to_dict() for x in cfg.biases],
         "end_point": [float(v) for v in held.parameters["at"]], "seed": int(seed), "equil_steps": int(steps),
         "run": {k: ro.get(k) for k in ("temperature_K", "friction_per_ps", "timestep_ps", "hydrogen_mass_amu",
                                        "platform", "precision")}}
    return json.loads(json.dumps(d, default=str))


def _read_equil(path: str):
    """(positions, box or None, meta, initial positions), or None if the file is unreadable / incomplete."""
    import zipfile
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as z:
            return (z["positions"], z["box"] if "box" in z.files else None, json.loads(str(z["meta"])), z["initial"])
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def _equilibrate(cfg, held, steps, seed, rep_dir):
    """(positions, box or None; nm) after `steps` Langevin steps with the bias held at its end point; kept in
    rep_dir/equil.npz (module docstring). None: the pull has already started and needs no positions."""
    import numpy as np
    import openmm as mm
    import openmm.unit as u
    from .api import Job
    from .openmm_torchforce import PathABias
    path = os.path.join(rep_dir, "equil.npz")
    started = os.path.exists(os.path.join(rep_dir, "state.json"))
    biases = tuple(held if x.name == held.name else x for x in cfg.biases)
    extra = {kk: v for kk, v in cfg.extra.items() if kk != "smd"}
    extra["run"] = dict(extra.get("run") or {}, seed=seed)
    job = Job.from_config(dataclasses.replace(cfg, biases=biases, extra=extra), outdir=os.path.join(rep_dir, "_equil_job"))
    x_ini = job.positions if isinstance(job.positions, u.Quantity) else np.asarray(job.positions, dtype=np.float64) * u.nanometer
    initial = np.array([[float(c) for c in v] for v in x_ini.value_in_unit(u.nanometer)])
    meta = _equil_meta(cfg, held, steps, seed, job.system.getNumParticles())
    old = _read_equil(path) if os.path.exists(path) else None
    if old is not None:
        diff = [k for k in EQUIL_KEYS if old[2].get(k) != meta[k]]
        if not np.array_equal(old[3], initial):
            diff.append("initial positions")
        if not diff:
            return old[0], old[1]
        if started:
            raise ValueError(f"smd: {path} was equilibrated with other {diff} and its pull has started; use a new OUTDIR")
        print(f"smd: {path} was made with other {diff}: equilibrating again", file=sys.stderr)
    elif started:
        return None                                       # an older run (equil.npy) or a lost file: resume needs neither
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
    c.setPositions(x_ini)
    c.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, seed + 1000000)
    integ.step(steps)
    st = c.getState(getPositions=True)
    x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) if job.system.usesPeriodicBoundaryConditions() else None
    os.makedirs(rep_dir, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, positions=x, meta=np.array(json.dumps(meta)), initial=initial, **({} if box is None else {"box": box}))
    os.replace(tmp, path)
    return x, box


def _load_starts(path: str, nrep: int):
    """[(positions, box or None)] for replicas 0 .. nrep - 1 from a `starts` file."""
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        x, box = z["positions"], (z["box"] if "box" in z.files else None)
    if x.ndim != 3 or x.shape[2] != 3 or len(x) < nrep:
        raise ValueError(f"smd.starts {path}: positions must be (structures, particles, 3) with at least {nrep} "
                         f"structures (one per replica), got {x.shape}")
    if box is not None and box.shape != (len(x), 3, 3):
        raise ValueError(f"smd.starts {path}: box must be ({len(x)}, 3, 3), got {box.shape}")
    return [(x[k], None if box is None else box[k]) for k in range(nrep)]


def run(config_path, outdir, replicas=None) -> dict:
    from ..analysis.smd_work import run as work
    from ..spec.config import load_config
    from .api import Job
    cfg = load_config(config_path)
    b, at_from, at_to, steps, nrep, stride, ro, rev, eq, start, files = _plan(cfg)
    nrep = int(replicas or nrep)
    if nrep < 1:
        raise ValueError("smd: replicas must be >= 1")
    import openmm.unit as u
    how = {"rep": "file" if "forward" in files else start, "rev": "file" if "reverse" in files else "equilibrate"}
    seeds = seed_plan(int(ro["seed"]), nrep, stride, rev, how["rep"] == "equilibrate")
    done = {}
    for role, key, lo, hi in (("rep", "forward", at_from, at_to),) + ((("rev", "reverse", at_to, at_from),) if rev else ()):
        held = type(b)(b.name, b.kind, b.cvs, dict(b.parameters, at=tuple(lo)))
        pulled = type(b)(b.name, b.kind, b.cvs, dict(b.parameters, at=tuple(lo)),
                         update_schedule=({"step": 0, "at": lo}, {"step": steps, "at": hi}))
        biases = tuple(pulled if x.name == b.name else x for x in cfg.biases)
        given = _load_starts(files[key], nrep) if how[role] == "file" else None
        done[role] = []
        for k in range(nrep):
            d = os.path.join(outdir, f"{role}{k}")
            x0 = given[k] if given else (_equilibrate(cfg, held, eq, seeds[f"equil_{role}", k], d)
                                         if how[role] == "equilibrate" else None)
            kw = {} if x0 is None else {"positions": x0[0] * u.nanometer,
                                        **({} if x0[1] is None else {"box": x0[1]})}
            extra = {kk: v for kk, v in cfg.extra.items() if kk != "smd"}
            extra["run"] = dict(ro, steps=steps, seed=seeds[role, k])
            Job.from_config(dataclasses.replace(cfg, biases=biases, extra=extra), outdir=d, **kw).run(steps)
            done[role].append(d)
    dirs, rdirs = done["rep"], done.get("rev", [])
    res = work(dirs, reverse=rdirs or None)
    last = res["series"][-1]
    out = {"bias": b.name, "at_from": at_from, "at_to": at_to, "steps": steps, "replicas": nrep,
           "starts": {"forward": how["rep"], **({"reverse": how["rev"]} if rev else {})},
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
