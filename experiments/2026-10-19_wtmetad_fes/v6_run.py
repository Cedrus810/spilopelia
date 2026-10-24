"""V6 (docs/design_nonperiodic_tables.md §6): WT-MetaD FES on the analytic double well vs the exact F(x).

One replica = one strict SidecarRunner run of path B WT-MetaD on the exact x coordinate of the DoubleWell2D particle
(x = (d_A^2 - d_B^2) / (4 L) with fixed anchors at (+-L, 0, 0); same construction as tests/metad/test_metad_nonperiodic.py).
Barrier 20 kJ/mol (8 kT at 300 K) by default. F_x(x) = U_x(x) + C exactly (src/om_sampling/models/analytic.py), so the WT estimate -(gamma/(gamma-1)) V(x) + C can be
compared with it point by point. Replicas differ only in the Langevin seed and the initial velocities.

Resumable: the same command continues from the last checkpoint (SidecarRunner state.json); --steps is the total.
Run (project root, openmm_dev):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python experiments/2026-10-19_wtmetad_fes/v6_run.py \
      --replica 0 --steps 1000000
Output: experiments/2026-10-19_wtmetad_fes/runs/r<k>/ (colvar.dat, sidecar/hills.jsonl, state.json, ...).
"""
import argparse
import os
import time

import openmm as mm
import openmm.unit as u
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
L = 2.0
SEG, STRIDE = 250, 2                      # PACE = 500 steps = 1 ps
PACE = SEG * STRIDE
CK = 800                                  # checkpoint every 800 segments = 200 000 steps (state.json grows with the hills)
GRID = (-1.2, 1.2, 96)                    # dx 0.025 nm; U_x(+-1.2) = 8 (5.76 - 1)^2 = 181 kJ/mol: never reached
SIGMA, HEIGHT, BIASFACTOR, TEMP = 0.05, 1.0, 8.0, 300.0


def config():
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
    b = {"name": "mtd", "kind": "metad", "cvs": ["x"], "sigma": [SIGMA], "height": HEIGHT, "pace": PACE,
         "biasfactor": BIASFACTOR, "temperature": TEMP, "grid_min": [GRID[0]], "grid_max": [GRID[1]],
         "grid_bin": [GRID[2]]}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "metad", "update_stride": STRIDE}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True, help="total steps (a rerun extends / resumes)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--barrier", type=float, default=20.0, help="kJ/mol (DoubleWell2D default 8 = 3.2 kT is crossed "
                    "by plain MD; 20 = 8 kT needs the bias)")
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
    SidecarRunner(ctx, pa, SEG, out, run_id=f"v6r{a.replica}", checkpoint_every=CK, config=cfg, metad=mt).run(a.steps)
    print(f"replica {a.replica}: reached step {ctx.getStepCount()} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
