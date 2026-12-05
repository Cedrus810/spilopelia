"""Same-configuration performance benchmark of the force backends (docs/design_ptp1b_base.md §3, B3; TODOLIST 1120-04).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.bench CONFIG --outdir DIR \
        [--backends openmm,torch,molink,plumed] [--steps N] [--warmup W] [--rounds R] [--chunk C] \
        [--plumed-threads 1,4,8,16] [--skip-parity]

CONFIG is an api.Job config (system: loader, cvs:, run:) whose biases are all STATIC (harmonic / upper_wall /
lower_wall: a frozen bias, B3); an optional top-level `bench:` block gives the same keys as the options (backends,
steps, warmup, rounds, chunk, plumed_threads, plumed_python); options win. Backends, each a fresh System from the
config's loader and a fresh Context with the run: block's integrator (LangevinMiddle), platform and precision:
  openmm  the System alone (no CV force)                           -> the MD floor
  torch   + PathABias (TorchForce leg)
  molink  + PathAMolink (MOLINK leg; OM_ES_MOLINK_BUILD, modules from OM_ES_MOLINK_MODULES or build/molink)
  molink_noshare  the same with CVGraph pair sharing off (ablation arm of TODOLIST 1120-07)
  plumed  + openmm-plumed PlumedForce(diagnostics.plumed_driver.plumed_input), one entry per PLUMED_NUM_THREADS
          value; build = experiments/2026-11-16_plumed_all/build_all/python (local project notes: never rebuild PLUMED). A CV
          plumed_input cannot express, or a missing openmmplumed, makes this backend "unsupported"; the rest still run.
The forces a backend adds go to force group 31.

1. Parity (unless --skip-parity), on the loader's coordinates (no minimization), every backend once in its own process:
   group-31 energy and forces of torch(double) [reference], torch(run precision) [noise scale], molink, plumed; CV
   values of the torch float64 readout (§5.5; the molink leg reads the same readout) vs PLUMED's COLVAR.
   Bounds: E, F: 3 x |torch(run precision) - torch(double)| + a rounding floor of 1e3 eps64 max|ref| for molink (as
   tests/molink and experiments/2026-11-16_sert_opes/parity_bias.py) and 1e4 eps64 max|ref| for plumed (an independent
   implementation; as tests/plumed_driver); CVs vs PLUMED: 1e4 eps64 max(1, |x|) (tests/plumed_driver).
   A backend outside its bound stops the benchmark (exit 1, bench.json written) before any timing.
2. Timing: R rounds; round r runs the backends in the order rotated by r; each (round, backend) is one process:
   build (System + force + Context), minimize if run.minimize, velocities from run.seed, W warm-up steps, then N steps
   in chunks of C, each chunk closed by a getState(positions) (device sync). Recorded: build / context / warm-up
   seconds, ms per step per chunk, total ms/step and ns/day; per backend the median over rounds and min / max.
Output: DIR/bench.json (versions, device, precision, threads, every raw timing, medians); no conclusions.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLUMED_PY = os.path.join(ROOT, "experiments", "2026-11-16_plumed_all", "build_all", "python")
GROUP = 31
EPS64 = float(np.finfo(np.float64).eps)
DEFAULTS = {"backends": ["openmm", "torch", "molink", "plumed"], "steps": 2000, "warmup": 200, "rounds": 3,
            "chunk": None, "plumed_threads": [1], "plumed_python": PLUMED_PY}


# ------------------------------------------------------------------------------------------------ worker side
def _load_job(spec: dict):
    """The api.Job of one backend (System from the config's loader; run from the original cwd so relative paths hold).
    OM_ES_BENCH_PERTURB=<leg>:<factor> multiplies every bias kappa of that backend by factor: a test hook that makes
    one backend apply a wrong bias, so the parity step can be shown to stop it (design §6 T-V3)."""
    import yaml
    from .runtime import api
    raw = yaml.safe_load(open(spec["config"]))
    pert = os.environ.get("OM_ES_BENCH_PERTURB")
    if pert and pert.split(":")[0] == spec["leg"]:
        f = float(pert.split(":")[1])
        for b in raw.get("biases", []):
            k = b["kappa"]
            b["kappa"] = [f * float(x) for x in k] if isinstance(k, list) else f * float(k)
    raw.pop("bench", None)
    return api.Job.from_config(raw, outdir=spec["legdir"], precision=spec["precision"])


def _build(spec: dict, job):
    """(system, context, integrator, readout or None, plumed dir or None) of one backend."""
    import openmm as mm
    import openmm.unit as u
    from .runtime import api
    leg = spec["leg"]
    if any(b.kind not in ("harmonic", "upper_wall", "lower_wall") for b in job.config.biases):
        raise ValueError("bench: static biases only (harmonic / upper_wall / lower_wall), design B3")
    ro, system = job.run_opts, job.system
    n0 = system.getNumForces()
    pa, pdir = None, None
    if leg == "torch":
        from .runtime.openmm_torchforce import PathABias
        pa = PathABias.from_config(job.config, system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]),
                                   readout_device="cpu")
    elif leg in ("molink", "molink_noshare"):
        # molink_noshare: the same module with CVGraph sharing off (pair_share false: every pair term evaluated on
        # its own; identical rmsd CVs not merged) - the 1120-07 ablation arm; molink follows run.cv_sharing
        from .runtime.molink_force import PathAMolink
        nl = {k: ro[k] for k in api.NEIGHBOR_KEYS}
        share = leg == "molink" and ro["cv_sharing"] is not False
        pa = PathAMolink.from_config(job.config, system, job.topology, merge=False, readout_device="cpu",
                                     pair_share=share, **nl)
    elif leg == "plumed":
        from openmmplumed import PlumedForce
        from .diagnostics.plumed_driver import plumed_input
        files: dict = {}
        from .cv.selection import resolve
        cvs = resolve(job.config.cvs, job.topology, system.getNumParticles())   # atom names -> indices, as PathABias
        script = plumed_input(cvs, job.config.biases, files=files, topology=job.topology)
        if spec["mode"] == "parity":
            script += "FLUSH STRIDE=1\n"
        pdir = spec["legdir"]
        for name, text in files.items():
            with open(os.path.join(pdir, name), "w") as fh:
                fh.write(text)
        with open(os.path.join(pdir, "plumed.dat"), "w") as fh:
            fh.write(script)
        system.addForce(PlumedForce(script))
    elif leg != "openmm":
        raise ValueError(f"unknown backend {leg!r}")
    for i in range(n0, system.getNumForces()):
        system.getForce(i).setForceGroup(GROUP)
    if spec.get("molink_async"):
        # 2026-11-24 (user "跑"): molink's optional MOLINKForce async execution (module, neighbor lists, scatter on a
        # side stream, overlapping OpenMM's bonded / nonbonded; molink/docs/MOLINK_ASYNC_EXECUTION_DESIGN.md); needs
        # molink's async build. Default off: nothing changes without the key.
        n_async = 0
        forces = [getattr(pa, "force", None)] if hasattr(getattr(pa, "force", None), "setAsyncExecution") else \
            [system.getForce(i) for i in range(n0, system.getNumForces())]
        for f in forces:
            if hasattr(f, "setAsyncExecution"):
                f.setAsyncExecution(True)
                if spec.get("molink_async_high_priority"):   # molink build async-20261124T202508+: side stream priority
                    f.setAsyncStreamHighPriority(True)
                n_async += 1
        if n_async == 0:
            raise RuntimeError("bench: molink_async set but no force with setAsyncExecution (molink async build?)")
    integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                        ro["timestep_ps"] * u.picoseconds)
    integ.setRandomNumberSeed(ro["seed"])
    plat = mm.Platform.getPlatformByName(ro["platform"])
    props = {"Precision": spec["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
    ctx = mm.Context(system, integ, plat, props)
    if job.box is not None:
        box = job.box if isinstance(job.box, u.Quantity) else np.asarray(job.box, dtype=np.float64) * u.nanometer
        ctx.setPeriodicBoxVectors(*box)
    pos = job.positions
    ctx.setPositions(pos if isinstance(pos, u.Quantity) else np.asarray(pos, dtype=np.float64) * u.nanometer)
    return system, ctx, integ, pa, pdir


def _device(ctx) -> str | None:
    try:
        return ctx.getPlatform().getPropertyValue(ctx, "DeviceName")
    except Exception:
        return None


def _plumed_colvar(path: str):
    names, row = None, None
    with open(path) as fh:
        for line in fh:
            if line.startswith("#! FIELDS"):
                names = line.split()[2:]
            elif not line.startswith("#") and line.strip():
                row = [float(v) for v in line.split()]
                break
    return dict(zip(names, row)) if names and row else {}


def worker(spec: dict) -> dict:
    import openmm.unit as u
    os.makedirs(spec["legdir"], exist_ok=True)
    cwd = os.getcwd()
    t0 = time.perf_counter()
    job = _load_job(spec)
    if spec["leg"] == "plumed":
        os.chdir(spec["legdir"])    # PLUMED reads reference files and writes COLVAR relative to the cwd
    try:
        system, ctx, integ, pa, pdir = _build(spec, job)
        t_build = time.perf_counter() - t0
        out = {"leg": spec["leg"], "mode": spec["mode"], "precision": spec["precision"], "device": _device(ctx),
               "platform": job.run_opts["platform"], "atoms": system.getNumParticles(),
               "plumed_threads": os.environ.get("PLUMED_NUM_THREADS"), "build_s": t_build}
        if spec["mode"] == "parity":
            if spec["leg"] == "plumed":
                # openmm-plumed calls PLUMED's update (PRINT, FLUSH) only when the step number changed since its last
                # call (PlumedForceImpl::computeForce, lastStepIndex): a fresh step number, same coordinates
                ctx.setStepCount(1)
            st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={GROUP})
            e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
            np.save(os.path.join(spec["legdir"], "forces.npy"), np.asarray(f, dtype=np.float64))
            out["energy"] = float(e)
            if spec["leg"] == "torch":
                x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
                box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) \
                    if system.usesPeriodicBoundaryConditions() else None
                out["cvs"] = dict(zip([c.name for c in job.config.cvs],
                                      np.asarray(pa.evaluate_cvs(np.asarray(x), box), dtype=float).ravel().tolist()))
            if spec["leg"] == "plumed":
                import gc
                del ctx, integ, st                # PLUMED writes COLVAR when its Context is destroyed
                gc.collect()
                out["plumed_colvar"] = _plumed_colvar(os.path.join(pdir, "COLVAR"))
            return out
        ro = job.run_opts
        t1 = time.perf_counter()
        if ro["minimize"] is not None:
            import openmm as mm
            mm.LocalEnergyMinimizer.minimize(ctx, ro["minimize"]["tolerance"], ro["minimize"]["max_steps"])
        ctx.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, ro["seed"] + 1_000_000)
        integ.step(spec["warmup"])
        ctx.getState(getPositions=True)
        t2 = time.perf_counter()
        chunk = spec["chunk"] or spec["steps"]
        done, per = 0, []
        while done < spec["steps"]:
            n = min(chunk, spec["steps"] - done)
            t = time.perf_counter()
            integ.step(n)
            ctx.getState(getPositions=True)
            per.append({"steps": n, "s": time.perf_counter() - t})
            done += n
        total = sum(c["s"] for c in per)
        ms = 1e3 * total / spec["steps"]
        out.update({"minimize_and_warmup_s": t2 - t1, "warmup": spec["warmup"], "steps": spec["steps"],
                    "chunks_ms_per_step": [1e3 * c["s"] / c["steps"] for c in per], "ms_per_step": ms,
                    "ns_per_day": ro["timestep_ps"] * 1e-3 / (ms * 1e-3) * 86400.0})
        return out
    finally:
        os.chdir(cwd)


# ------------------------------------------------------------------------------------------------ driver side
def _run_worker(spec: dict, env_extra: dict, log) -> dict:
    env = dict(os.environ, **{k: str(v) for k, v in env_extra.items()})
    src = os.path.join(ROOT, "src")
    paths = [src] + ([env_extra["_plumed_python"]] if spec["leg"] == "plumed" else [])
    env.pop("_plumed_python", None)
    env["PYTHONPATH"] = os.pathsep.join(paths + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    p_res = os.path.join(spec["legdir"], f"result_{spec['mode']}_{spec.get('round', 0)}.json")
    if os.path.exists(p_res):
        os.remove(p_res)   # a stale file from an earlier run must not count
    t = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "om_sampling.bench", "--worker", json.dumps(spec)], env=env,
                       capture_output=True, text=True)
    wall = time.perf_counter() - t
    with open(os.path.join(spec["legdir"], f"{spec['mode']}_{spec.get('round', 0)}.log"), "w") as fh:
        fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0 or not os.path.exists(p_res):
        tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
        res = {"leg": spec["leg"], "mode": spec["mode"], "error": " | ".join(tail), "rc": p.returncode}
        unsupported = ("NotImplementedError", "ModuleNotFoundError: No module named 'openmmplumed'", "KeyError")
        if spec["leg"] == "plumed" and any(u in (p.stderr or "") for u in unsupported):
            res["unsupported"] = True
    else:
        res = json.load(open(p_res))
    res["process_wall_s"] = wall
    log(f"{spec['mode']} {spec['leg']}" + (f" threads {env_extra.get('PLUMED_NUM_THREADS')}" if spec["leg"] == "plumed"
                                           else "") + f" {spec['precision']}: "
        + (f"ERROR {res['error']}" if "error" in res else
           (f"{res['ms_per_step']:.3f} ms/step" if "ms_per_step" in res else f"E {res.get('energy')}")))
    return res


def parity(cfg_path: str, outdir: str, precision: str, backends, plumed_python: str, log) -> dict:
    base = {"config": cfg_path, "mode": "parity"}
    runs = {}

    def one(key, leg, prec, env=None):
        legdir = os.path.join(outdir, "parity", key)
        os.makedirs(legdir, exist_ok=True)
        runs[key] = _run_worker({**base, "leg": leg, "precision": prec, "legdir": legdir},
                                {"_plumed_python": plumed_python, "PLUMED_NUM_THREADS": 1, **(env or {})}, log)
        if "error" not in runs[key]:
            runs[key]["forces"] = np.load(os.path.join(legdir, "forces.npy"))

    one("torch_double", "torch", "double")
    if "error" in runs["torch_double"]:
        return {"ok": False, "reason": f"reference torch(double) failed: {runs['torch_double']['error']}"}
    if precision != "double":
        one(f"torch_{precision}", "torch", precision)
    for leg in backends:
        if leg in ("molink", "molink_noshare", "plumed"):
            one(f"{leg}_{precision}", leg, precision)
    ref = runs["torch_double"]
    noise = runs[f"torch_{precision}"]
    out = {"ok": True, "reference": "torch_double", "legs": {}}
    if "error" in noise:
        return {"ok": False, "reason": f"torch({precision}) failed: {noise['error']}"}
    ne = abs(noise["energy"] - ref["energy"])
    nf = float(np.abs(noise["forces"] - ref["forces"]).max())
    out["noise"] = {"E": ne, "F": nf}
    out["reference_cvs"] = ref["cvs"]
    out["reference_energy"] = ref["energy"]
    for key, r in runs.items():
        if key in ("torch_double", f"torch_{precision}") and not key.startswith(("molink", "plumed")):
            continue
        if "error" in r:
            out["legs"][key] = {"error": r["error"], "unsupported": bool(r.get("unsupported"))}
            if not r.get("unsupported"):
                out["ok"] = False
            continue
        de, df = abs(r["energy"] - ref["energy"]), float(np.abs(r["forces"] - ref["forces"]).max())
        fl = 1e4 if key.startswith("plumed") else 1e3     # rounding floor: tests/plumed_driver vs tests/molink
        be = 3 * ne + fl * EPS64 * abs(ref["energy"])
        bf = 3 * nf + fl * EPS64 * float(np.abs(ref["forces"]).max())
        leg = {"dE": de, "dF_max": df, "energy": r["energy"], "bound": {"E": be, "F": bf},
               "within": bool(de <= be and df <= bf)}
        if "plumed_colvar" in r:
            pc, dcv, okcv = r["plumed_colvar"], {}, bool(r["plumed_colvar"])   # an empty COLVAR checks nothing
            for name, x in ref["cvs"].items():
                if name in pc:
                    d = abs(pc[name] - x)
                    tol = 1e4 * EPS64 * max(1.0, abs(x))
                    dcv[name] = {"plumed": pc[name], "d": d, "tol": tol}
                    okcv &= d <= tol
            leg["cvs"] = dcv
            leg["within"] = bool(leg["within"] and okcv)
        out["legs"][key] = leg
        out["ok"] = bool(out["ok"] and leg["within"])
        log(f"parity {key}: dE {de:.2e} (bound {be:.2e}), dF {df:.2e} (bound {bf:.2e})"
            + ("" if "cvs" not in leg else f", CVs vs PLUMED max d {max([v['d'] for v in leg['cvs'].values()] or [0]):.2e}")
            + f" -> {'within' if leg['within'] else 'OUTSIDE'}")
    return out


def _summary(results: list) -> dict:
    by: dict = {}
    for r in results:
        key = r["leg"] + (f"@{r['plumed_threads']}" if r["leg"] == "plumed" else "")
        by.setdefault(key, []).append(r)
    out = {}
    for key, rs in by.items():
        ok = [r for r in rs if "ms_per_step" in r]
        if not ok:
            out[key] = {"error": rs[0].get("error"), "unsupported": bool(rs[0].get("unsupported"))}
            continue
        ms = np.array([r["ms_per_step"] for r in ok])
        nd = np.array([r["ns_per_day"] for r in ok])
        out[key] = {"rounds": len(ok), "ms_per_step_median": float(np.median(ms)), "ms_per_step_min": float(ms.min()),
                    "ms_per_step_max": float(ms.max()), "ns_per_day_median": float(np.median(nd)),
                    "build_s_median": float(np.median([r["build_s"] for r in ok]))}
    pl = {k: v for k, v in out.items() if k.startswith("plumed@") and "ms_per_step_median" in v}
    if pl:
        best = min(pl, key=lambda k: pl[k]["ms_per_step_median"])
        out["plumed_best"] = {"threads": best.split("@")[1], **pl[best]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m om_sampling.bench", description=__doc__.split("\n")[0])
    ap.add_argument("config", nargs="?")
    ap.add_argument("--outdir")
    ap.add_argument("--backends")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--plumed-threads")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        spec = json.loads(a.worker)
        res = worker(spec)
        p = os.path.join(spec["legdir"], f"result_{spec['mode']}_{spec.get('round', 0)}.json")
        with open(p + ".tmp", "w") as fh:   # a file, not stdout: PLUMED writes to stdout from C++ (interleaved)
            json.dump(res, fh)
        os.replace(p + ".tmp", p)
        return 0
    if not a.config or not a.outdir:
        ap.error("CONFIG and --outdir are required")
    import yaml
    from .runtime import api
    raw = yaml.safe_load(open(a.config))
    opts = dict(DEFAULTS, **(raw.get("bench") or {}))
    for k in ("steps", "warmup", "rounds", "chunk"):
        if getattr(a, k) is not None:
            opts[k] = getattr(a, k)
    if a.backends:
        opts["backends"] = a.backends.split(",")
    if a.plumed_threads:
        opts["plumed_threads"] = [int(t) for t in a.plumed_threads.split(",")]
    bad = sorted(set(opts) - set(DEFAULTS))
    if bad:
        raise ValueError(f"bench: unknown keys {bad}; allowed {sorted(DEFAULTS)}")
    outdir = os.path.abspath(a.outdir)
    os.makedirs(outdir, exist_ok=True)
    cfg_path = os.path.abspath(a.config)
    run = raw.get("run", {}) or {}
    precision = run.get("precision", "mixed")
    logf = open(os.path.join(outdir, "bench.log"), "a")

    def log(m):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rec = {"tool": "om_sampling.bench", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg_path,
           "options": opts, "precision": precision, "host": os.uname().nodename, "python": sys.executable,
           "env": {k: os.environ.get(k) for k in ("OM_ES_MOLINK_BUILD", "OM_ES_MOLINK_MODULES", "CUDA_VISIBLE_DEVICES",
                                                   "OMP_NUM_THREADS")},
           "versions": api._library_versions()}
    p_out = os.path.join(outdir, "bench.json")

    def dump():
        with open(p_out + ".tmp", "w") as fh:
            json.dump(rec, fh, indent=1, default=float)
        os.replace(p_out + ".tmp", p_out)

    if not a.skip_parity:
        rec["parity"] = parity(cfg_path, outdir, precision, opts["backends"], opts["plumed_python"], log)
        dump()
        if not rec["parity"]["ok"]:
            log(f"parity failed: {rec['parity'].get('reason', 'a backend outside its bound')}; no timing (bench.json)")
            return 1
    unsupported = {k.split("_")[0] for k, v in rec.get("parity", {}).get("legs", {}).items() if v.get("unsupported")}
    legs = []
    for leg in opts["backends"]:
        if leg in unsupported:
            continue
        legs += [(leg, t) for t in opts["plumed_threads"]] if leg == "plumed" else [(leg, None)]
    results = []
    for r in range(int(opts["rounds"])):
        order = legs[r % len(legs):] + legs[:r % len(legs)]
        for leg, threads in order:
            legdir = os.path.join(outdir, "time", leg + (f"_t{threads}" if threads else ""))
            os.makedirs(legdir, exist_ok=True)
            spec = {"config": cfg_path, "mode": "time", "leg": leg, "precision": precision, "legdir": legdir,
                    "steps": int(opts["steps"]), "warmup": int(opts["warmup"]), "chunk": opts["chunk"], "round": r}
            env = {"_plumed_python": opts["plumed_python"]}
            if threads:
                env.update(PLUMED_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
            res = _run_worker(spec, env, log)
            res["round"] = r
            results.append(res)
            rec["timing"] = results
            dump()
    rec["summary"] = _summary(results)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dump()
    log(f"done -> {p_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
