"""S-V3 run (docs/design_string.md §3, metric check): finite-temperature restrained string on the Mueller-Brown
particle with polar CVs (r nm, phi rad) about the point P of the reference file (sv3_case), images as walkers of one
shared Sidecar, Reference platform, Langevin 300 K. kappa, h, scales, P, alpha0, end points come from --ref (the same
values as the reference MFEP). Resumable: rerunning the same command resumes from the newest common checkpoint.
Run (project root, openmm_dev):
  PYTHONPATH=src python experiments/2026-10-21_string/sv3_run.py --outdir DIR --total STEPS [--ref sv3_reference.json]
      [--wrong-metric]   (negative control: M = I / m)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import sv3_case as C  # noqa: E402

STRIDE = 80                 # 2000 steps per string iteration (as S-V2)
DISCARD = 500               # steps discarded after each centre update (as S-V2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--ref", default=os.path.join(HERE, "sv3_reference.json"))
    ap.add_argument("--wrong-metric", action="store_true",
                    help="negative control (docs/STATUS.md T2): every image evolves with M = I / m instead of the readout "
                         "metric (StringMethod fixed_metric); the reference for it is the 'identity' string of --ref")
    a = ap.parse_args()
    from om_sampling.runtime.multiwalker import run_walkers
    from om_sampling.spec import config_from_dict, dump_config
    ref = C.load_reference(a.ref)
    fm = [[1.0 / ref["mass"], 0.0], [0.0, 1.0 / ref["mass"]]] if a.wrong_metric else None
    cd = C.config_dict(ref, ref["n"], discard=DISCARD, stride=STRIDE, fixed_metric=fm)
    os.makedirs(a.outdir, exist_ok=True)
    cfg = config_from_dict({k: v for k, v in cd.items() if not k.startswith("_")})
    p = os.path.join(a.outdir, "config.yaml")
    dump_config(cfg, p)
    json.dump(cd, open(os.path.join(a.outdir, "config.json"), "w"))
    walker = os.path.join(HERE, "sv3_walker.py")
    run_id = "sv3w" if a.wrong_metric else "sv3"

    def argv(k, ep, resume):
        out = [sys.executable, walker, "--config", p, "--cfgjson", os.path.join(a.outdir, "config.json"),
               "--outdir", os.path.join(a.outdir, f"w{k}"), "--walker-id", str(k), "--endpoint", ep,
               "--total", str(a.total), "--run-id", run_id, "--checkpoint-every", str(STRIDE)]
        return out + (["--resume-from", str(resume)] if resume is not None else [])
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    sys.exit(run_walkers(cfg, ref["n"], a.outdir, argv, run_id=run_id, env=env))


if __name__ == "__main__":
    main()
