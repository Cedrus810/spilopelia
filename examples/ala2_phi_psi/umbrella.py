"""ala2 umbrella windows through api.Job (v1 tooling T5; Phase 1 completion example).

    PYTHONPATH=src python examples/ala2_phi_psi/umbrella.py configs/ala2_umbrella.yaml --outdir runs/ala2_us \
        --windows 0 1 2 [--steps N] [--platform CUDA] [--ala2-dir DIR]
    --windows all  runs every window of the grid in sequence.

Each window is its own Job in <outdir>/w<index>/ (colvar.dat, bias_versions.jsonl, state.json, identity.json,
run.json, checkpoint); window i derives its seeds from seed + i (T4). Re-running the same command resumes
unfinished windows from their checkpoints and skips finished ones. The ala2 files are located via openmmtools
(ala2_data_dir), overridable by --ala2-dir / $OM_ES_ALA2_DIR — no absolute paths. WHAM/MBAR over the windows is
offline analysis (v0.3 §7.2), not part of this script.
"""
import argparse
import json
import os
import sys
import time

T0 = time.time()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--windows", nargs="+", required=True)
    ap.add_argument("--steps", type=int, help="override run.steps")
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--ala2-dir")
    a = ap.parse_args()
    log(f"START {' '.join(sys.argv)}")
    import openmm.app as app
    import openmm.unit as u

    from om_sampling.runtime.api import Job, ala2_data_dir
    from om_sampling.spec import Config, load_config, umbrella_windows

    cfg = load_config(a.config)
    run, us = cfg.extra["run"], cfg.extra["umbrella"]
    steps = a.steps or int(run["steps"])
    bias0 = next(b for b in cfg.biases if b.name == us["bias"])
    windows = umbrella_windows(bias0, us["centers"])
    idx = range(len(windows)) if a.windows == ["all"] else [int(w) for w in a.windows]
    log(f"{len(windows)} windows in the grid; running {list(idx)} for {steps} steps each")
    ala2 = ala2_data_dir(a.ala2_dir)
    prmtop = app.AmberPrmtopFile(os.path.join(ala2, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(ala2, "alanine-dipeptide.crd"))
    for i in idx:
        out = os.path.join(a.outdir, f"w{i:03d}")
        st = os.path.join(out, "state.json")
        if os.path.exists(st) and json.load(open(st))["step"] >= steps:
            log(f"window {i} already done ({out})")
            continue
        system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                     constraints=app.HBonds)
        wcfg = Config(cfg.cvs, [windows[i] if b.name == windows[i].name else b for b in cfg.biases], cfg.extra)
        log(f"window {i}: centers {dict(zip(windows[i].cvs, windows[i].parameters['at']))} "
            f"kappa {windows[i].parameters['kappa']} -> {out}")
        job = Job.from_config(wcfg, system=system, topology=prmtop.topology, positions=crd.positions,
                              box=crd.boxVectors, outdir=out, platform=a.platform,
                              seed=int(run.get("seed", 20261025)) + i, run_id=f"ala2_us_w{i:03d}", log=log)
        job.run(steps)
        log(f"window {i} done")
    log("END")


if __name__ == "__main__":
    main()
