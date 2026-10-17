"""ala2 umbrella sampling windows from a YAML config (Phase 1 completion example; no user TorchScript).

    PYTHONPATH=src python examples/ala2_phi_psi/umbrella.py configs/ala2_umbrella.yaml --outdir runs/ala2_us \
        --windows 0 1 2 [--steps N] [--platform CUDA]
    --windows all  runs every window of the grid in sequence.

Each window writes <outdir>/w<index>/ (colvar.dat, bias_versions.jsonl, state.json, checkpoint, config.resolved.yaml).
Re-running the same command resumes unfinished windows from their checkpoints and skips finished ones.
WHAM/MBAR over the windows is offline analysis (v0.3 §7.2), not part of this script.
"""
import argparse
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
    ap.add_argument("--windows", nargs="+", required=True)
    ap.add_argument("--steps", type=int, help="override run.steps")
    ap.add_argument("--platform", default="CUDA")
    a = ap.parse_args()
    log(f"START {' '.join(sys.argv)}")
    import json

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    from om_sampling.runtime.openmm_torchforce import PathABias, SegmentRunner
    from om_sampling.spec import Config, load_config, umbrella_windows

    cfg = load_config(a.config)
    run, us = cfg.extra["run"], cfg.extra["umbrella"]
    steps = a.steps or int(run["steps"])
    bias0 = next(b for b in cfg.biases if b.name == us["bias"])
    windows = umbrella_windows(bias0, us["centers"])
    idx = range(len(windows)) if a.windows == ["all"] else [int(w) for w in a.windows]
    log(f"{len(windows)} windows in the grid; running {list(idx)} for {steps} steps each")
    prmtop = app.AmberPrmtopFile(os.path.join(ALA2, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(ALA2, "alanine-dipeptide.crd"))
    for i in idx:
        wb = windows[i]
        out = os.path.join(a.outdir, f"w{i:03d}")
        st = os.path.join(out, "state.json")
        if os.path.exists(st) and json.load(open(st))["step"] >= steps:
            log(f"window {i} already done ({out})")
            continue
        system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        wcfg = Config(cfg.cvs, [wb if b.name == wb.name else b for b in cfg.biases], cfg.extra)
        bias = PathABias.from_config(wcfg, system, prmtop.topology, cuda_graphs=bool(run.get("cuda_graphs", True)))
        integ = mm.LangevinMiddleIntegrator(run["temperature_K"] * u.kelvin, run["friction_per_ps"] / u.picosecond,
                                            run["timestep_ps"] * u.picoseconds)
        integ.setRandomNumberSeed(7919 + i)
        platform = mm.Platform.getPlatformByName(a.platform)
        props = {"Precision": run.get("precision", "mixed")} if a.platform in ("CUDA", "OpenCL") else {}
        ctx = mm.Context(system, integ, platform, props)
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        if not os.path.exists(st):
            ctx.setPositions(crd.positions)
            mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
            ctx.setVelocitiesToTemperature(run["temperature_K"] * u.kelvin, 104729 + i)
        log(f"window {i}: centers {dict(zip(wb.cvs, wb.parameters['at']))} kappa {wb.parameters['kappa']} -> {out}")
        runner = SegmentRunner(ctx, bias, int(run["segment_steps"]), out, run_id=f"ala2_us_w{i:03d}",
                               checkpoint_every=int(run.get("checkpoint_every", 20)), config=wcfg, log=log)
        t = time.time()
        runner.run(steps)
        log(f"window {i} done in {time.time() - t:.1f}s")
        del ctx, integ
    log("END")


if __name__ == "__main__":
    main()
