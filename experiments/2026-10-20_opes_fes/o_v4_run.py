"""O-V4 (docs/design_opes.md §4): OPES_METAD FES on the analytic double well vs the exact F(x); the OPES twin of V6
(experiments/2026-10-19_wtmetad_fes). Same system, CV, thermostat, grid and pace as V6; only the bias differs.

One replica = one strict SidecarRunner run of path B OPES_METAD (method "opes") on the exact x of the DoubleWell2D
particle. Replicas differ only in the Langevin seed and the initial velocities.
Resumable: the same command continues from the last checkpoint; --steps is the total.
Run (project root, openmm_dev):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python experiments/2026-10-20_opes_fes/o_v4_run.py \
      --replica 0 --steps 100000 [--outdir ...]
Output: <outdir>/r<k>/ (colvar.dat, sidecar/hills.jsonl = deposited kernels, sidecar/samples.jsonl, state.json).
"""
import argparse
import os
import time

import openmm as mm
import openmm.unit as u
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
L = 2.0
SEG, STRIDE = 250, 2                      # PACE = 500 steps = 1 ps (as V6)
PACE = SEG * STRIDE
CK = 800                                  # checkpoint every 200 000 steps (as V6)
GRID = (-1.2, 1.2, 96)                    # as V6; U_x(+-1.2) = 181 kJ/mol, never reached
SIGMA, BARRIER, TEMP = 0.05, 30.0, 300.0  # OPES BARRIER 30 kJ/mol >= the 20 kJ/mol well barrier and the U <= 30 region


def config():
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
    b = {"name": "op", "kind": "opes_metad", "cvs": ["x"], "sigma": [SIGMA], "barrier": BARRIER, "pace": PACE,
         "temperature": TEMP, "grid_min": [GRID[0]], "grid_max": [GRID[1]], "grid_bin": [GRID[2]]}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "opes", "update_stride": STRIDE}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True, help="total steps (a rerun extends / resumes)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--barrier", type=float, default=20.0, help="DoubleWell2D barrier, kJ/mol (as V6)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD, SidecarRunner
    cfg = config()
    system = DoubleWell2D(barrier=a.barrier).create_system()
    system.addParticle(0.0)
    system.addParticle(0.0)
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    mt = PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False)
    integ = mm.LangevinMiddleIntegrator(TEMP * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(1000 + a.replica)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    out = os.path.join(a.outdir, f"r{a.replica}")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(out, "state.json")):    # fresh start; a resume loads the checkpoint
        ctx.setPositions([mm.Vec3(-0.5, 0, 0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)])
        ctx.setVelocitiesToTemperature(TEMP * u.kelvin, 2000 + a.replica)
    t0 = time.time()
    SidecarRunner(ctx, pa, SEG, out, run_id=f"ov4r{a.replica}", checkpoint_every=CK, config=cfg, metad=mt).run(a.steps)
    print(f"replica {a.replica}: reached step {ctx.getStepCount()} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
