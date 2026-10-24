"""S-V2 run (docs/design_string.md §3): finite-temperature restrained string on the Mueller-Brown particle (CVs x, y),
images as walkers of one shared Sidecar (runtime.multiwalker), Reference platform, Langevin 300 K.
Resumable: rerunning the same command resumes every image from the newest common checkpoint.
Run (project root, openmm_dev):
  PYTHONPATH=src python experiments/2026-10-21_string/sv2_run.py --outdir DIR --images 16 --total STEPS
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "string"))
import string_case as C  # noqa: E402

SEG = C.N_SEG               # 25 steps per segment (readout + metric)
STRIDE = 80                 # 2000 steps per string iteration
DISCARD = 500               # steps discarded after each centre update
KAPPA = 2000.0              # kJ/mol/nm^2 (smoothing sigma sqrt(kT / kappa) = 0.035 nm)
FRACTION = 0.3              # step fraction lambda = h kappa / m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--images", type=int, default=16)
    ap.add_argument("--total", type=int, required=True)
    a = ap.parse_args()
    from om_sampling.runtime.multiwalker import run_walkers
    from om_sampling.spec import config_from_dict, dump_config
    cd = C.config_dict(a.images, kappa=KAPPA, h=FRACTION * C.MASS / KAPPA, discard=DISCARD, stride=STRIDE)
    os.makedirs(a.outdir, exist_ok=True)
    cfg = config_from_dict(cd)
    p = os.path.join(a.outdir, "config.yaml")
    dump_config(cfg, p)
    json.dump(cd, open(os.path.join(a.outdir, "config.json"), "w"))
    walker = os.path.join(ROOT, "tests", "string", "sw_walker.py")

    def argv(k, ep, resume):
        out = [sys.executable, walker, "--config", p, "--cfgjson", os.path.join(a.outdir, "config.json"),
               "--outdir", os.path.join(a.outdir, f"w{k}"), "--walker-id", str(k), "--endpoint", ep,
               "--total", str(a.total), "--integrator", "langevin", "--run-id", "sv2",
               "--checkpoint-every", str(STRIDE)]   # one checkpoint per string iteration (each is an NFS write per image)
        return out + (["--resume-from", str(resume)] if resume is not None else [])
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    sys.exit(run_walkers(cfg, a.images, a.outdir, argv, run_id="sv2", env=env))


if __name__ == "__main__":
    main()
