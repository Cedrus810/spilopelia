"""B-V6 v2 (2026-11-04; user "可以试试"): two-CV subsampled eABF + CZAR on the smooth curved double well of surface.py
vs the exact F(x, y) = U(x, y) + C. Same as ../2026-11-04_eabf_2d_fes/bv6_run.py except the surface and the grid
(width 0.06 nm, chosen so the wells are 1.8-3 bins wide: candidates2.py). One replica = one strict SidecarRunner run.
Resumable: the same command continues from the last checkpoint; --steps is the total.
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python experiments/2026-11-04_eabf_2d_fes_v2/bv6v2_run.py \
      --replica 0 --steps 100000 [--outdir ...] [--seg 50] [--check-forces]
"""
import argparse
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import surface  # noqa: E402

STRIDE, CK, TEMP = 10, 4000, 300.0
GX, GY = surface.grid()
START = (-0.508, -0.52)                    # one minimum (u = -a on the valley; the other is at (0.508, 0.52))


def config(seg, fullsamples=None):
    from om_sampling.spec import config_from_dict
    cvs = [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
           {"name": "y", "kind": "position", "atoms": [0], "pbc": False, "component": "y"}]
    b = {"name": "ea", "kind": "eabf", "cvs": ["x", "y"], "grid_min": [GX[0], GY[0]], "grid_max": [GX[1], GY[1]],
         "grid_bin": [GX[2], GY[2]], "temperature": TEMP, "pace": seg * STRIDE}
    if fullsamples is not None:
        b["fullsamples"] = fullsamples
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "eabf", "update_stride": STRIDE}})


def check_forces():
    """The CustomExternalForce expression vs surface.energy_xy / gradient_xy at random points (Reference, double)."""
    system = surface.create_system()
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    rng = np.random.default_rng(1)
    de = df = 0.0
    for _ in range(200):
        x, y, z = rng.uniform(-1.3, 0.9), rng.uniform(-0.7, 1.2), rng.uniform(-0.2, 0.2)
        ctx.setPositions([mm.Vec3(x, y, z)])
        st = ctx.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        F = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[0]
        gx, gy = surface.gradient_xy(x, y)
        de = max(de, abs(e - surface.energy_xy(x, y) - 0.5 * surface.KZ * z * z))
        df = max(df, abs(F[0] + gx), abs(F[1] + gy), abs(F[2] + surface.KZ * z))
    print(f"force check: max |dE| {de:.1e} kJ/mol, max |dF| {df:.1e} kJ/mol/nm over 200 points", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--outdir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--seg", type=int, default=50)
    ap.add_argument("--fullsamples", type=float, default=None, help="default: PLUMED's 500 (decision B4)")
    ap.add_argument("--check-forces", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.check_forces:
        check_forces()
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF, SidecarRunner
    cfg = config(a.seg, a.fullsamples)
    system = surface.create_system()
    pa = PathABias.from_config(cfg, system, None, readout_device="cpu", cuda_graphs=False)
    ea = PathBEABF(pa, cfg.biases[0], system, cuda_graphs=False)
    integ = mm.LangevinMiddleIntegrator(TEMP * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(5000 + a.replica)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    out = os.path.join(a.outdir, f"r{a.replica}")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(out, "state.json")):
        ctx.setPositions([mm.Vec3(START[0], START[1], 0.0)] + ea.dummy_positions(list(START)))
        ctx.setVelocitiesToTemperature(TEMP * u.kelvin, 6000 + a.replica)
    t0, n0 = time.time(), ctx.getStepCount()
    SidecarRunner(ctx, pa, a.seg, out, run_id=f"bv6v2r{a.replica}", checkpoint_every=CK, config=cfg, metad=ea).run(a.steps)
    dt = time.time() - t0
    print(f"replica {a.replica}: reached step {ctx.getStepCount()} in {dt:.1f} s "
          f"({(ctx.getStepCount() - n0) / dt:.0f} steps/s incl. start-up)", flush=True)


if __name__ == "__main__":
    main()
