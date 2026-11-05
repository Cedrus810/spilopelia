"""B-V6 (docs/design_abf_2d.md §5): two-CV subsampled eABF + CZAR on MullerBrown2D vs the exact F(x, y) = U(x, y) + C
(CVs = the particle's x and y; z is separable). The 2D twin of A-V4 (experiments/2026-10-20_eabf_fes). One replica =
one strict SidecarRunner run (method "eabf", EABF2DMethod). Resumable: the same command continues from the last
checkpoint; --steps is the total.
Run (project root, openmm_dev):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python experiments/2026-11-04_eabf_2d_fes/bv6_run.py \
      --replica 0 --steps 100000 [--outdir ...] [--seg 50]
"""
import argparse
import os
import time

import openmm as mm
import openmm.unit as u
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STRIDE = 10                               # table commit every SEG * STRIDE steps
CK = 4000                                 # checkpoint every CK segments
GX, GY = (-0.8, 0.6, 28), (-0.3, 1.05, 27)  # width 0.05 nm; covers minima A, B, state C and both saddles
TEMP = 300.0
START = (-0.28, 0.72)                     # minimum A


def config(seg, fullsamples=None):
    from om_sampling.spec import config_from_dict
    cvs = [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
           {"name": "y", "kind": "position", "atoms": [0], "pbc": False, "component": "y"}]
    b = {"name": "ea", "kind": "eabf", "cvs": ["x", "y"], "grid_min": [GX[0], GY[0]], "grid_max": [GX[1], GY[1]],
         "grid_bin": [GX[2], GY[2]], "temperature": TEMP, "pace": seg * STRIDE}
    if fullsamples is not None:
        b["fullsamples"] = fullsamples
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "eabf", "update_stride": STRIDE}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True, help="total steps (a rerun extends / resumes)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--seg", type=int, default=50, help="segment length = sampling interval of the eABF statistics")
    ap.add_argument("--fullsamples", type=float, default=None, help="default: PLUMED's 500 (decision B4)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    from om_sampling.models import MullerBrown2D
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF, SidecarRunner
    cfg = config(a.seg, a.fullsamples)
    system = MullerBrown2D().create_system()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    ea = PathBEABF(pa, cfg.biases[0], system, cuda_graphs=False)
    integ = mm.LangevinMiddleIntegrator(TEMP * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(3000 + a.replica)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    out = os.path.join(a.outdir, f"r{a.replica}")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(out, "state.json")):
        ctx.setPositions([mm.Vec3(START[0], START[1], 0.0)] + ea.dummy_positions(list(START)))
        ctx.setVelocitiesToTemperature(TEMP * u.kelvin, 4000 + a.replica)
    t0 = time.time()
    n0 = ctx.getStepCount()
    SidecarRunner(ctx, pa, a.seg, out, run_id=f"bv6r{a.replica}", checkpoint_every=CK, config=cfg, metad=ea).run(a.steps)
    dt = time.time() - t0
    print(f"replica {a.replica}: reached step {ctx.getStepCount()} in {dt:.1f} s "
          f"({(ctx.getStepCount() - n0) / dt:.0f} steps/s incl. start-up)", flush=True)


if __name__ == "__main__":
    main()
