"""Two-particle distance umbrella with no input topology and automatic checkpoint resume (api.Job, T5).

PYTHONPATH=src:${MOLINK_DIR:-../molink} python examples/harmonic_distance/run.py --steps 40
Repeat with --steps 80 (a total step count) to extend the same run.

This is the python-object path of api.Job: the System is built here and passed to from_config (the loader path —
"change the system without copying scripts" — is examples/user_system/). sidecar_restart/run.py calls
main(sidecar=True) for the Sidecar schedule variant.
"""
import argparse

import openmm as mm

from om_sampling.runtime.api import Job
from om_sampling.spec import config_from_dict


def main(sidecar=False):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--platform", default="Reference")
    name = "sidecar_restart" if sidecar else "harmonic_distance"
    ap.add_argument("--outdir", default=f"experiments/2026-10-18_{name}/run")
    a = ap.parse_args()
    cfg = config_from_dict({
        "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1], "pbc": False}],
        "biases": [{"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": 100, "at": .4,
                    **({"update_schedule": [{"step": 0, "at": .4}, {"step": 100, "at": .6}]} if sidecar else {})}],
        **({"sidecar": {"method": "schedule", "update_stride": 1}} if sidecar else {}),
        "run": {"steps": a.steps, "segment_steps": 10, "checkpoint_every": 2, "platform": a.platform,
                "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": 31415}})
    system = mm.System()
    system.addParticle(0)  # fixed anchor at the origin
    system.addParticle(1)
    confinement = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
    confinement.addParticle(1, [])
    system.addForce(confinement)
    job = Job.from_config(cfg, system=system, positions=[[0, 0, 0], [.4, 0, 0]], outdir=a.outdir, run_id=name)
    job.run()
    print(f"{name}: {a.outdir}")


if __name__ == "__main__":
    main()
