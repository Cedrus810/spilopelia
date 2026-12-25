"""One walker MD process for tests/metad/test_metad_multiwalker.py (started by runtime.multiwalker.run_walkers).

    python tests/metad/mw_walker.py --config CFG.yaml --outdir DIR --walker-id K --endpoint EP --total T
        [--resume-from STEP] [--mode strict|async] [--crash-at STEP] [--crash-before-checkpoint STEP]
Walker k: ala2 frame k, velocities seed 11 + k, integrator seed 20261015 + k, CUDA mixed, DeterministicForces.
--crash-at: the MD raises right after the boundary at that step (exit code 3), i.e. after its last checkpoint.
--crash-before-checkpoint: exit 3 after the joint Sidecar checkpoint of that step (DONE received) but before this
walker writes its own MD checkpoint, so the walkers end up at different checkpoints.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

N, CK = 25, 3


def setup(ala2, cfg, k, positions=True):
    import openmm as mm
    import openmm.unit as u
    from ala2_case import context
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD, PathBMulti
    system = ala2.make_system()
    pa = PathABias.from_config(cfg, system, ala2.topology)
    if dict(cfg.extra.get("sidecar", {}) or {}).get("method") == "composite":   # docs/design_multibias.md §3a
        mt = PathBMulti([PathBMetaD(pa, b, system) for b in cfg.biases])
    else:
        mt = PathBMetaD(pa, cfg.biases[0], system)
    ctx = context(system, "mixed", deterministic=True, seed=20261015 + k)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    if positions:
        ctx.setPositions(ala2.frames[k] * u.nanometer)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11 + k)
    return pa, mt, ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--walker-id", type=int, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--resume-from", type=int)
    ap.add_argument("--mode", default="strict")
    ap.add_argument("--crash-at", type=int)
    ap.add_argument("--crash-before-checkpoint", type=int)
    a = ap.parse_args()
    import ala2_case
    from om_sampling.runtime.openmm_torchforce import SegmentRunner, SidecarRunner
    if a.crash_before_checkpoint is not None:
        # R2: SidecarRunner._checkpoint's super() chain is molink.runtime.segment.SegmentRunner (openmm-ES's SegmentRunner
        # is a sibling subclass, not on that chain), so the injection patches the molink base class
        from molink.runtime.segment import SegmentRunner
        base = SegmentRunner._checkpoint

        def patched(self, step, *rest):
            if step == a.crash_before_checkpoint:
                print(f"walker {a.walker_id}: injected crash before writing checkpoint {step}", flush=True)
                os._exit(3)
            base(self, step, *rest)
        SegmentRunner._checkpoint = patched
    from om_sampling.spec import load_config
    cfg = load_config(a.config)
    ala2 = ala2_case.load()
    k = a.walker_id
    fresh = not os.path.exists(os.path.join(a.outdir, "state.json"))
    pa, mt, ctx = setup(ala2, cfg, k, positions=fresh)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if a.crash_at is not None and step == a.crash_at:
                print(f"walker {k}: injected crash at {step}", flush=True)
                os._exit(3)

    R(ctx, pa, N, a.outdir, config=cfg, mode=a.mode, run_id="mw", walker_id=k, endpoint=a.endpoint, launch=False,
      checkpoint_every=CK, metad=mt, resume_from=a.resume_from).run(a.total)
    st = ctx.getState(getPositions=True, getVelocities=True)
    import numpy as np
    np.save(os.path.join(a.outdir, "final_pos.npy"), st.getPositions(asNumpy=True)._value)
    np.save(os.path.join(a.outdir, "final_vel.npy"), st.getVelocities(asNumpy=True)._value)


if __name__ == "__main__":
    main()
