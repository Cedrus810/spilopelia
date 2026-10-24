"""GPU smoke: WT-MetaD on the PATHMSD progress s of ala2 (solute, 4 frames), CUDA mixed, CUDA Graphs, strict Sidecar,
2000 steps; hills vs `plumed driver` METAD replay of the run's samples. Also an OPTIMAL rmsd readout in the same CVSet.
Correctness only (the GPU was shared with another job). Run from the project root:
  PYTHONPATH=src:tests python experiments/2026-10-19_rmsd_path/gpu_smoke_path_metad.py
"""
import json
import os
import shutil
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
import ala2_case  # noqa: E402

N, STRIDE, TOTAL, CK = 25, 2, 2000, 4
SOLUTE = list(range(22))


def main():
    from om_sampling.cv import path_cv
    from om_sampling.diagnostics.plumed_driver import metad_replay
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD, SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import CVSpec, config_from_dict
    ala2 = ala2_case.load()
    rnd = lambda x: np.round(np.asarray(x) * 10, 3) / 10
    frames = [rnd(ala2.frames[k][SOLUTE]) for k in (0, 6, 12, 18)]
    lam = 16.4
    cvs = [c.to_dict() for c in path_cv("p", SOLUTE, lam=lam, frames=frames)]
    cvs.append(CVSpec("r", "rmsd", SOLUTE, True, {"type": "optimal", "reference": frames[0]}).to_dict())
    cfg = config_from_dict({
        "cvs": cvs,
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["ps"], "sigma": [0.05], "height": 1.2, "pace": N * STRIDE,
                    "biasfactor": 6.0, "temperature": 300.0, "grid_min": [0.5], "grid_max": [4.5], "grid_bin": [160]},
                   {"name": "lw", "kind": "lower_wall", "cvs": ["ps"], "kappa": 500.0, "at": 1.0},
                   {"name": "uw", "kind": "upper_wall", "cvs": ["ps"], "kappa": 500.0, "at": 4.0}],
        "sidecar": {"method": "metad", "update_stride": STRIDE}})
    d = os.path.join(HERE, "gpu_smoke")
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    system = ala2.make_system()
    pa = PathABias.from_config(cfg, system, ala2.topology)
    mt = PathBMetaD(pa, cfg.biases[0], system)
    ctx = ala2_case.context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    ctx.setPositions(ala2.frames[0] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    r = SidecarRunner(ctx, pa, N, d, run_id="pathmtd", checkpoint_every=CK, config=cfg, metad=mt)
    r.run(TOTAL)
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")
    names = pa.cv_names
    samples = [json.loads(l) for l in open(os.path.join(d, "sidecar", "samples.jsonl"))]
    hills = [json.loads(l) for l in open(os.path.join(d, "sidecar", "hills.jsonl"))]
    i = names.index("ps")
    x = np.array([[s["cv"][i]] for s in samples])
    steps, times = [s["step"] for s in samples], [s["sim_time_ps"] for s in samples]
    pl = metad_replay(os.path.join(d, "plumed_replay"), steps, times, x, ["ps"], [0.0], cfg.biases[0], N, times[1] / N)
    dc = float(np.abs(pl["hills"][:, 1] - np.array([h["center"][0] for h in hills])).max())
    h = np.array([q["height"] for q in hills])
    rel = float((np.abs(pl["hills"][:, -1] - h) / h).max())
    print(f"{TOTAL} steps; ps {rows[:, 3 + i].min():.3f}..{rows[:, 3 + i].max():.3f}, pz {rows[:, 3 + names.index('pz')].min():.4f}.."
          f"{rows[:, 3 + names.index('pz')].max():.4f} nm^2, r {rows[:, 3 + names.index('r')].min():.4f}..{rows[:, 3 + names.index('r')].max():.4f} nm; "
          f"{len(hills)} hills (heights down to {h.min():.3f}); vs PLUMED: centres max |d| {dc:.1e}, heights max rel d {rel:.1e}; "
          f"relaunches {r.client.relaunches}", flush=True)


if __name__ == "__main__":
    main()
