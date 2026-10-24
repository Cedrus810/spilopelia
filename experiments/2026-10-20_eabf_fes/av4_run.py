"""A-V4 (docs/design_abf.md §4): subsampled eABF + CZAR on the analytic double well vs the exact F(x); the eABF twin
of V6 / O-V4 (same system, CV, thermostat). One replica = one strict SidecarRunner run (method "eabf").
Resumable: the same command continues from the last checkpoint; --steps is the total.
Run (project root, openmm_dev):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python experiments/2026-10-20_eabf_fes/av4_run.py \
      --replica 0 --steps 100000 [--outdir ...] [--seg 50]
"""
import argparse
import os
import time

import openmm as mm
import openmm.unit as u
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
L = 2.0
STRIDE = 10                               # table commit every SEG * STRIDE steps
CK = 4000                                 # checkpoint every CK segments
GRID = (-1.2, 1.2, 96)                    # as V6; width 0.025 nm -> default kappa = kT / width^2
TEMP = 300.0


def config(seg):
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
    b = {"name": "ea", "kind": "eabf", "cvs": ["x"], "grid_min": [GRID[0]], "grid_max": [GRID[1]],
         "grid_bin": [GRID[2]], "temperature": TEMP, "pace": seg * STRIDE}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "eabf", "update_stride": STRIDE}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True, help="total steps (a rerun extends / resumes)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--seg", type=int, default=50, help="segment length = sampling interval of the eABF statistics")
    ap.add_argument("--barrier", type=float, default=20.0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF, SidecarRunner
    cfg = config(a.seg)
    system = DoubleWell2D(barrier=a.barrier).create_system()
    system.addParticle(0.0)
    system.addParticle(0.0)
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    ea = PathBEABF(pa, cfg.biases[0], system, cuda_graphs=False)
    integ = mm.LangevinMiddleIntegrator(TEMP * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(1000 + a.replica)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    out = os.path.join(a.outdir, f"r{a.replica}")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(out, "state.json")):
        ctx.setPositions([mm.Vec3(-0.5, 0, 0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)] + ea.dummy_positions(-0.5))
        ctx.setVelocitiesToTemperature(TEMP * u.kelvin, 2000 + a.replica)
    t0 = time.time()
    SidecarRunner(ctx, pa, a.seg, out, run_id=f"av4r{a.replica}", checkpoint_every=CK, config=cfg, metad=ea).run(a.steps)
    print(f"replica {a.replica}: reached step {ctx.getStepCount()} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
