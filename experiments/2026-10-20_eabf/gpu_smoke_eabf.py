"""A-V5 GPU smoke (docs/design_abf.md): eABF on ala2 phi (periodic, 1D), CUDA mixed, CUDA Graphs, PME (dummy pair in
the NonbondedForce with zero charge / LJ), strict Sidecar 10000 steps, then async 4000 steps. Smoke only: it runs, the
lambda readout follows phi, tables are committed, every sample is counted. Run from the project root:
  PYTHONPATH=src:tests python experiments/2026-10-20_eabf/gpu_smoke_eabf.py
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
import ala2_case  # noqa: E402

N, STRIDE, CK = 25, 2, 8


def run(mode, total):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF, SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import config_from_dict
    ala2 = ala2_case.load()
    cfg = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
        "biases": [{"name": "ea", "kind": "eabf", "cvs": ["phi"], "grid_min": ["-pi"], "grid_max": ["pi"],
                    "grid_bin": [36], "temperature": 300.0, "pace": N * STRIDE, "fullsamples": 20}],
        "sidecar": {"method": "eabf", "update_stride": STRIDE}})
    d = os.path.join(HERE, f"gpu_smoke_{mode}")
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    system = ala2.make_system()
    pa = PathABias.from_config(cfg, system, ala2.topology)
    ea = PathBEABF(pa, cfg.biases[0], system)
    ctx = ala2_case.context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    phi0 = float(pa.evaluate_cvs(ala2.frames[0], ala2.box)[0])
    ctx.setPositions(list(ala2.frames[0] * u.nanometer) + [v * u.nanometer for v in ea.dummy_positions(phi0, ala2.box)])
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    r = SidecarRunner(ctx, pa, N, d, mode=mode, run_id=f"eabf_{mode}", checkpoint_every=CK, config=cfg, metad=ea)
    t0 = time.time()
    r.run(total)
    wall = time.time() - t0
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")
    phi, lam = rows[:, 3], rows[:, 4]
    gap = np.abs(np.mod(phi - lam + np.pi, 2 * np.pi) - np.pi)
    st = json.load(open(os.path.join(d, "state.json")))["sidecar"]["state"]["lanes"]["method"]["method"]
    vers = [json.loads(l) for l in open(os.path.join(d, "bias_versions.jsonl"))]
    gpu = os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip()
    print(f"[{mode}] {total} steps in {wall:.1f} s (incl. start-up; {gpu}); kappa {ea.kappa:.1f} kJ/mol/rad^2, dummy "
          f"mass {2 * ea.mass:.3f}; phi {phi.min():.2f}..{phi.max():.2f}, lambda {lam.min():.2f}..{lam.max():.2f}, "
          f"|phi - lambda| mean {gap.mean():.3f} max {gap.max():.3f} rad; samples counted {st['n_samples']} of "
          f"{len(rows)} rows (lambda bins {sum(1 for c in st['abf']['counts'] if c)}/36, xi bins "
          f"{sum(1 for c in st['czar']['counts'] if c)}/36); table commits {len(vers) - 1}; relaunches "
          f"{r.client.relaunches}", flush=True)


if __name__ == "__main__":
    run("strict", 10000)
    run("async", 4000)
