"""One S-V3 string image = one walker MD process (started by sv3_run.py through runtime.multiwalker.run_walkers);
tests/string/sw_walker.py with the polar case sv3_case.
    python sv3_walker.py --config CFG.yaml --cfgjson CFG.json --outdir DIR --walker-id K --endpoint EP --total T
        [--resume-from STEP] [--run-id ID] [--checkpoint-every C]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sv3_case as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--config", "--cfgjson", "--outdir", "--endpoint"):
        ap.add_argument(k, required=True)
    ap.add_argument("--walker-id", type=int, required=True)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--resume-from", type=int)
    ap.add_argument("--run-id", default="sv3")
    ap.add_argument("--checkpoint-every", type=int, required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)   # one core per image
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.spec import load_config
    cfg = load_config(a.config)
    cd = json.load(open(a.cfgjson))
    k = a.walker_id
    fresh = not os.path.exists(os.path.join(a.outdir, "state.json"))
    pa, ctx = C.setup(cfg, cd, k, positions=fresh, z0=C.image_start(cd, k))
    SidecarRunner(ctx, pa, C.N_SEG, a.outdir, config=cfg, run_id=a.run_id, walker_id=k, endpoint=a.endpoint,
                  launch=False, checkpoint_every=a.checkpoint_every, resume_from=a.resume_from).run(a.total)


if __name__ == "__main__":
    main()
