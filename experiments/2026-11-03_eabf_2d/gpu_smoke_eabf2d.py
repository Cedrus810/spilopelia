"""B-V5 GPU smoke (docs/design_abf_2d.md): eABF on ala2 phi/psi (both periodic, 2D), CUDA mixed, CUDA Graphs, PME (two
dummy pairs in the NonbondedForce with zero charge / LJ), strict Sidecar 10000 steps, then async 4000 steps. Smoke only:
it runs, both lambda readouts follow phi / psi, 2D tables are committed, every sample is counted, the Sidecar's table
solve time. Run from the project root:
  PYTHONPATH=src:tests python experiments/2026-11-03_eabf_2d/gpu_smoke_eabf2d.py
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

N, STRIDE, CK, NB = 25, 2, 8, 36
TAG = os.environ.get("SMOKE_TAG", "")      # output suffix, e.g. "_fulda" (2026-11-04: the 5090 run must not overwrite 181's)


def run(mode, total):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF, SidecarRunner
    from om_sampling.sidecar.methods.eabf import EABFMethod
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import config_from_dict
    ala2 = ala2_case.load()
    cfg = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
        "biases": [{"name": "ea", "kind": "eabf", "cvs": ["phi", "psi"], "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [NB, NB], "temperature": 300.0, "pace": N * STRIDE,
                    "fullsamples": 20}],
        "sidecar": {"method": "eabf", "update_stride": STRIDE}})
    d = os.path.join(HERE, f"gpu_smoke_{mode}{TAG}")
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    system = ala2.make_system()
    pa = PathABias.from_config(cfg, system, ala2.topology)
    ea = PathBEABF(pa, cfg.biases[0], system)
    ctx = ala2_case.context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    s0 = [float(x) for x in pa.evaluate_cvs(ala2.frames[0], ala2.box)[:2]]
    ctx.setPositions(list(ala2.frames[0] * u.nanometer) + [v * u.nanometer for v in ea.dummy_positions(s0, ala2.box)])
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    r = SidecarRunner(ctx, pa, N, d, mode=mode, run_id=f"eabf2d_{mode}", checkpoint_every=CK, config=cfg, metad=ea)
    t0 = time.time()
    r.run(total)
    wall = time.time() - t0
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")
    cv, lam = rows[:, 3:5], rows[:, 5:7]
    gap = np.abs(np.mod(cv - lam + np.pi, 2 * np.pi) - np.pi)
    st = json.load(open(os.path.join(d, "state.json")))["sidecar"]["state"]["lanes"]["method"]["method"]
    vers = [json.loads(l) for l in open(os.path.join(d, "bias_versions.jsonl"))]
    m = EABFMethod(cfg, {})
    m.load(st)
    t1 = time.perf_counter()
    for _ in range(20):
        m.table_values()
    solve_ms = (time.perf_counter() - t1) / 20 * 1e3
    gpu = os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip()
    out = {"mode": mode, "steps": total, "wall_s": round(wall, 1), "gpu": gpu, "kappa": ea.kappa,
           "dummy_mass": [2 * x for x in ea.mass], "phi_range": [float(cv[:, 0].min()), float(cv[:, 0].max())],
           "psi_range": [float(cv[:, 1].min()), float(cv[:, 1].max())],
           "gap_mean_rad": gap.mean(axis=0).tolist(), "gap_max_rad": gap.max(axis=0).tolist(),
           "rows": len(rows), "samples_counted": st["n_samples"],
           "lambda_bins_sampled": sum(1 for c in st["abf"]["counts"] if c), "xi_bins_sampled":
           sum(1 for c in st["czar"]["counts"] if c), "bins": NB * NB, "table_commits": len(vers) - 1,
           "table_values_ms_offline": round(solve_ms, 2), "relaunches": r.client.relaunches}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    res = [run("strict", 10000), run("async", 4000)]
    json.dump(res, open(os.path.join(HERE, f"gpu_smoke{TAG}.json"), "w"), indent=1)
