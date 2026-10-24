"""One string image = one walker MD process (started by runtime.multiwalker.run_walkers), tests/string.
    python tests/string/sw_walker.py --config CFG.yaml --cfgjson CFG.json --outdir DIR --walker-id K --endpoint EP
        --total T [--resume-from STEP] [--crash-at STEP]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import string_case as C  # noqa: E402

CK = 4


def main():
    ap = argparse.ArgumentParser()
    for k in ("--config", "--cfgjson", "--outdir", "--endpoint"):
        ap.add_argument(k, required=True)
    ap.add_argument("--walker-id", type=int, required=True)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--resume-from", type=int)
    ap.add_argument("--crash-at", type=int)
    ap.add_argument("--integrator", default="langevin")
    ap.add_argument("--run-id", default="sw")
    ap.add_argument("--checkpoint-every", type=int, default=CK)
    a = ap.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(1)   # one core per image (16 images: torch's default intra-op threads oversubscribe the node)
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.spec import load_config
    cfg = load_config(a.config)
    cd = json.load(open(a.cfgjson))
    k = a.walker_id
    fresh = not os.path.exists(os.path.join(a.outdir, "state.json"))
    pa, ctx = C.setup(cfg, k, positions=fresh, z0=C.image_start(cd, k), integrator=a.integrator)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if a.crash_at is not None and step == a.crash_at and k == 1:
                print(f"walker {k}: injected crash at {step}", flush=True)
                os._exit(3)

    R(ctx, pa, C.N_SEG, a.outdir, config=cfg, run_id=a.run_id, walker_id=k, endpoint=a.endpoint, launch=False,
      checkpoint_every=a.checkpoint_every, resume_from=a.resume_from).run(a.total)
    st = ctx.getState(getPositions=True, getVelocities=True)
    np.save(os.path.join(a.outdir, "final_pos.npy"), st.getPositions(asNumpy=True)._value)
    np.save(os.path.join(a.outdir, "final_vel.npy"), st.getVelocities(asNumpy=True)._value)


if __name__ == "__main__":
    main()
