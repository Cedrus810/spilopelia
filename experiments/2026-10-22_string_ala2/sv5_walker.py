"""One S-V5 string image = one walker MD process on CUDA (started by sv5_run.py through runtime.multiwalker).
    python sv5_walker.py --config CFG.yaml --cfgjson CFG.json --outdir DIR --walker-id K --endpoint EP --total T
        --checkpoint-every C [--resume-from STEP] [--run-id ID] [--no-graphs] [--deterministic]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sv5_case as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--config", "--cfgjson", "--outdir", "--endpoint"):
        ap.add_argument(k, required=True)
    ap.add_argument("--walker-id", type=int, required=True)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--resume-from", type=int)
    ap.add_argument("--run-id", default="sv5")
    ap.add_argument("--checkpoint-every", type=int, required=True)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.spec import load_config
    cfg = load_config(a.config)
    k = a.walker_id
    fresh = not os.path.exists(os.path.join(a.outdir, "state.json"))
    pa, ctx = C.setup(cfg, k, positions=fresh, cuda_graphs=not a.no_graphs, deterministic=a.deterministic)
    SidecarRunner(ctx, pa, C.N_SEG, a.outdir, config=cfg, run_id=a.run_id, walker_id=k, endpoint=a.endpoint,
                  launch=False, checkpoint_every=a.checkpoint_every, resume_from=a.resume_from).run(a.total)


if __name__ == "__main__":
    main()
