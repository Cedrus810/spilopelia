"""ala2 well-tempered MetaD, single walker, path B + Sidecar (Phase 3 example; no user TorchScript).

    PYTHONPATH=src python examples/wtmetad_single_walker/wtmetad.py configs/ala2_wtmetad.yaml --outdir runs/ala2_wtmetad \
        [--steps N] [--mode strict|async] [--platform CUDA] [--sidecar-work-base DIR] [--walkers K]

--walkers K (K > 1): K walkers sharing one Sidecar (multiple-walker MetaD, decision D2). This command becomes the
launcher (runtime.multiwalker): it starts the Sidecar and K copies of itself (--walker-id k) as separate processes,
writing to <outdir>/w<k>/ and <outdir>/sidecar/. Walker k starts from the minimized structure with velocity seed
104729 + k and integrator seed 7919 + k. Re-running the same command resumes every walker from their newest common
checkpoint.

Writes <outdir>/ (colvar.dat, bias_versions.jsonl, state.json, checkpoint, sidecar_sync.jsonl) and <outdir>/sidecar/
(hills.jsonl, samples.jsonl, results.jsonl, commits.jsonl, stats.json, sidecar.log). The Sidecar works in /dev/shm by
default and mirrors its logs to <outdir>/sidecar/. Re-running the same command resumes from the last checkpoint;
a larger --steps extends a finished run.
"""
import argparse
import json
import os
import sys
import time

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
ALA2 = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", type=int, help="override run.steps")
    ap.add_argument("--mode", help="override run.mode (strict | async)")
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--sidecar-work-base", help="base of the Sidecar's fast work directory (default /dev/shm)")
    ap.add_argument("--walkers", type=int, default=1, help="number of walkers sharing one Sidecar")
    ap.add_argument("--walker-id", type=int, help=argparse.SUPPRESS)      # set by the launcher
    ap.add_argument("--endpoint", help=argparse.SUPPRESS)                 # set by the launcher
    ap.add_argument("--resume-from", type=int, help=argparse.SUPPRESS)    # set by the launcher
    a = ap.parse_args()
    log(f"START {' '.join(sys.argv)}")
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD, SidecarRunner
    from om_sampling.spec import load_config

    cfg = load_config(a.config)
    run = cfg.extra["run"]
    steps = a.steps or int(run["steps"])
    mode = a.mode or run.get("mode", "strict")
    if a.walkers > 1 and a.walker_id is None:
        return launch(a, cfg, steps, mode)
    k = a.walker_id or 0
    if a.walkers > 1:
        cfg.extra.setdefault("sidecar", {})["walkers"] = a.walkers
    outdir = os.path.join(a.outdir, f"w{k}") if a.walkers > 1 else a.outdir
    st = os.path.join(outdir, "state.json")
    if os.path.exists(st) and json.load(open(st))["step"] >= steps and a.resume_from is None:
        log(f"already done: {st} is at step {json.load(open(st))['step']} >= {steps}")
        return
    prmtop = app.AmberPrmtopFile(os.path.join(ALA2, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(ALA2, "alanine-dipeptide.crd"))
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    graphs = bool(run.get("cuda_graphs", True))
    pa = PathABias.from_config(cfg, system, prmtop.topology, cuda_graphs=graphs)  # static biases (if any) + readout
    mspec = next(b for b in cfg.biases if b.kind == "metad")
    metad = PathBMetaD(pa, mspec, system, cuda_graphs=graphs)
    integ = mm.LangevinMiddleIntegrator(run["temperature_K"] * u.kelvin, run["friction_per_ps"] / u.picosecond,
                                        run["timestep_ps"] * u.picoseconds)
    integ.setRandomNumberSeed(7919 + k)
    platform = mm.Platform.getPlatformByName(a.platform)
    props = {"Precision": run.get("precision", "mixed")} if a.platform in ("CUDA", "OpenCL") else {}
    ctx = mm.Context(system, integ, platform, props)
    ctx.setPeriodicBoxVectors(*crd.boxVectors)
    if not os.path.exists(st):
        ctx.setPositions(crd.positions)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(run["temperature_K"] * u.kelvin, 104729 + k)
    p = mspec.parameters
    log(f"WT-MetaD {mspec.name} on {list(mspec.cvs)}: sigma {list(p['sigma'])} height {p['height']} pace {p['pace']} "
        f"biasfactor {p.get('biasfactor')} grid {list(p['grid_bin'])}; mode {mode}; -> {outdir}"
        + (f" (walker {k} of {a.walkers})" if a.walkers > 1 else ""))
    multi = dict(walker_id=k, endpoint=a.endpoint, launch=False, resume_from=a.resume_from) if a.walkers > 1 else {}
    runner = SidecarRunner(ctx, pa, int(run["segment_steps"]), outdir, config=cfg, mode=mode, run_id="ala2_wtmetad",
                           checkpoint_every=int(run.get("checkpoint_every", 100)), metad=metad,
                           sidecar_work_base=a.sidecar_work_base, log=log, **multi)
    runner.run(steps)
    log(f"END {steps} steps")


def launch(a, cfg, steps, mode):
    """Launcher for --walkers K: the shared Sidecar + K walker processes (this script with --walker-id)."""
    from om_sampling.runtime.multiwalker import common_resume_step, run_walkers
    cfg.extra.setdefault("sidecar", {})["walkers"] = a.walkers
    done = common_resume_step(a.outdir, a.walkers)
    if done is not None and done >= steps:
        log(f"already done: every walker has a checkpoint at step {done} >= {steps}")
        return

    def argv(k, endpoint, resume):
        cmd = [sys.executable, os.path.abspath(__file__), a.config, "--outdir", a.outdir, "--steps", str(steps),
               "--mode", mode, "--platform", a.platform, "--walkers", str(a.walkers), "--walker-id", str(k),
               "--endpoint", endpoint]
        if a.sidecar_work_base:
            cmd += ["--sidecar-work-base", a.sidecar_work_base]
        return cmd + (["--resume-from", str(resume)] if resume is not None else [])
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    rc = run_walkers(cfg, a.walkers, a.outdir, argv, run_id="ala2_wtmetad", env=env, log=log,
                     work_base=a.sidecar_work_base)
    log(f"END launcher rc {rc}; walker logs in {a.outdir}/w<k>/walker.log")
    if rc:
        sys.exit(rc)


if __name__ == "__main__":
    main()
