"""GPU smoke (design N4, second part): path B WT-MetaD on non-periodic distance CVs of ala2, CUDA mixed, CUDA Graphs,
strict Sidecar. Smoke only (plumbing on the GPU), not an ensemble or performance result.

  a. dintra (atoms 1-18, intra-molecule) with upper/lower walls (path A) inside the grid, as the design recommends;
     2000 steps; hills vs `plumed driver` METAD replay of the run's samples.
  b. dcross (CA - water O, cross-molecule, minimum image) with an upper wall: the first path B run on a cross-molecule
     CV (STATUS "not covered"); 2000 steps; hills vs PLUMED.
  c. a grid too narrow for dintra, no walls: must stop with CVOutsideGridError, no Sidecar relaunch.
Run from the project root: PYTHONPATH=src:tests python experiments/2026-10-19_nonperiodic_tables/gpu_smoke_ala2.py
Outputs: experiments/2026-10-19_nonperiodic_tables/gpu_smoke/<case>/ (+ gpu_smoke.log via tee).
"""
import json
import os
import shutil
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
import ala2_case  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gpu_smoke")
N, STRIDE, TOTAL, CK = 25, 2, 2000, 4
PACE = N * STRIDE


def config(ala2, cv, grid, sigma, walls):
    from om_sampling.spec import config_from_dict
    d = ala2.config.to_dict()
    d["cvs"] = [c for c in d["cvs"] if c["name"] == cv]
    d["biases"] = [{"name": "mtd", "kind": "metad", "cvs": [cv], "sigma": [sigma], "height": 1.2, "pace": PACE,
                    "biasfactor": 6.0, "temperature": 300.0, "grid_min": [grid[0]], "grid_max": [grid[1]],
                    "grid_bin": [grid[2]]}]
    for kind, at in walls:
        d["biases"].append({"name": "w" + kind[0], "kind": kind, "cvs": [cv], "kappa": 2000.0, "at": at})
    d["sidecar"] = {"method": "metad", "update_stride": STRIDE}
    return config_from_dict(d)


def setup(ala2, cfg):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    system = ala2.make_system()
    pa = PathABias.from_config(cfg, system, ala2.topology)
    mt = PathBMetaD(pa, cfg.biases[0], system)
    ctx = ala2_case.context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    ctx.setPositions(ala2.frames[0] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, mt, ctx


def outdir(name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(OUT, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def replay(d, cfg, cv):
    from om_sampling.diagnostics.plumed_driver import metad_replay
    samples = [json.loads(l) for l in open(os.path.join(d, "sidecar", "samples.jsonl"))]
    hills = [json.loads(l) for l in open(os.path.join(d, "sidecar", "hills.jsonl"))]
    idx = [c.name for c in cfg.cvs].index(cv)
    steps = [s["step"] for s in samples]
    times = [s["sim_time_ps"] for s in samples]
    x = np.array([[s["cv"][idx]] for s in samples])
    pl = metad_replay(os.path.join(d, "plumed_replay"), steps, times, x, [cv], [0.0], cfg.biases[0], N, times[1] / N)
    dc = float(np.abs(pl["hills"][:, 1] - np.array([h["center"][0] for h in hills])).max())
    h = np.array([r["height"] for r in hills])
    rel = float((np.abs(pl["hills"][:, -1] - h) / h).max())
    return len(hills), dc, rel, float(x.min()), float(x.max()), float(h.min())


def run_case(ala2, name, cv, grid, sigma, walls, expect_stop=False):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.methods.metad import CVOutsideGridError
    cfg = config(ala2, cv, grid, sigma, walls)
    d = outdir(name)
    pa, mt, ctx = setup(ala2, cfg)
    x0 = float(pa.cv_values(ctx)[0])
    r = SidecarRunner(ctx, pa, N, d, run_id=name, checkpoint_every=CK, config=cfg, metad=mt)
    print(f"[{name}] {cv} at start {x0:.4f} nm, grid {grid}, walls {walls}", flush=True)
    try:
        r.run(TOTAL)
    except CVOutsideGridError as e:
        print(f"[{name}] stopped: {e}; relaunches {r.client.relaunches}", flush=True)
        if not expect_stop:
            raise
        from om_sampling.sidecar.state_store import default_workdir, remove_workdir
        remove_workdir(default_workdir(os.path.join(d, "sidecar")))
        return
    if expect_stop:
        raise SystemExit(f"[{name}] expected a stop at the grid edge")
    n, dc, rel, lo, hi, hmin = replay(d, cfg, cv)
    print(f"[{name}] {TOTAL} steps; {cv} range {lo:.4f}..{hi:.4f}; {n} hills, heights down to {hmin:.3f}; vs PLUMED: "
          f"centres max |d| {dc:.1e}, heights max rel d {rel:.1e}; relaunches {r.client.relaunches}", flush=True)


def main():
    ala2 = ala2_case.load()
    os.makedirs(OUT, exist_ok=True)
    # frames: dintra 0.62..0.75 nm, dcross 0.35..1.14 nm (tests/data/ala2_frames.npy)
    run_case(ala2, "a_dintra_walls", "dintra", (0.35, 1.05, 140), 0.02,
             [("lower_wall", 0.5), ("upper_wall", 0.9)])
    run_case(ala2, "b_dcross_wall", "dcross", (0.15, 1.65, 150), 0.04, [("upper_wall", 1.4)])
    pa, _, ctx = setup(ala2, config(ala2, "dintra", (0.0, 2.0, 10), 0.02, []))
    x0 = float(pa.cv_values(ctx)[0])
    del pa, ctx
    run_case(ala2, "c_narrow_grid", "dintra", (round(x0 - 0.01, 4), round(x0 + 0.01, 4), 4), 0.005, [],
             expect_stop=True)


if __name__ == "__main__":
    main()
