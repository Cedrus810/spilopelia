"""Two-particle distance umbrella with no input topology and automatic checkpoint resume.

PYTHONPATH=src python examples/harmonic_distance/run.py --steps 40
Repeat with --steps 80 (a total step count) to extend the same run.
"""
import argparse
import json
from pathlib import Path

import openmm as mm
import openmm.unit as u

from om_sampling.runtime.openmm_torchforce import PathABias, SegmentRunner, SidecarRunner
from om_sampling.spec import config_from_dict


def main(sidecar=False):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--platform", default="Reference")
    name = "sidecar_restart" if sidecar else "harmonic_distance"
    ap.add_argument("--outdir", default=f"experiments/2026-10-18_{name}/run")
    a = ap.parse_args()
    if a.steps < 1:
        ap.error("steps must be positive")
    out = Path(a.outdir)
    state = out/"state.json"
    if state.exists() and json.loads(state.read_text())["step"] >= a.steps:
        print(f"already at or beyond {a.steps}: {state}")
        return
    cfg = config_from_dict({
        "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1], "pbc": False}],
        "biases": [{"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": 100, "at": .4,
                    **({"update_schedule": [{"step": 0, "at": .4}, {"step": 100, "at": .6}]} if sidecar else {})}],
        "sidecar": {"method": "schedule", "update_stride": 1}})
    system = mm.System()
    system.addParticle(0)  # fixed anchor at the origin
    system.addParticle(1)
    confinement = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
    confinement.addParticle(1, [])
    system.addForce(confinement)
    bias = PathABias.from_config(cfg, system, cuda_graphs=a.platform == "CUDA", readout_device="cpu")
    integ = mm.LangevinMiddleIntegrator(300*u.kelvin, 10/u.picosecond, .001*u.picoseconds)
    integ.setRandomNumberSeed(31415)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName(a.platform))
    if not state.exists():
        ctx.setPositions([[0, 0, 0], [.4, 0, 0]])
        ctx.setVelocitiesToTemperature(300*u.kelvin, 27182)
    # A resume initializes positions and velocities exclusively from the checkpoint.
    opts = dict(run_id=name, config=cfg, checkpoint_every=2)
    runner = (SidecarRunner(ctx, bias, 10, str(out), mode="strict", **opts) if sidecar
              else SegmentRunner(ctx, bias, 10, str(out), **opts))
    runner.run(a.steps)
    print(f"{name}: step {ctx.getStepCount()}, d={bias.cv_values(ctx)[0]:.8f} nm; {state}")


if __name__ == "__main__":
    main()
