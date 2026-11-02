"""GPU smoke of run.trajectory (2026-11-02): ala2 explicit (PME, periodic), 2D OPES on phi/psi through api.Job on
CUDA, strict, segment 500, a full-system frame every 5000 steps (10 ps); 0 -> 20000, then a new Job resumes to 30000.
Checks: 7 frames on the grid; MDTraj reads the DCD with the ala2 topology; phi/psi computed by MDTraj from the frames
vs the float64 readout in colvar.dat at the same steps; DCD box vs the box of the run.

    PYTHONPATH=src python experiments/2026-11-02_trajectory/smoke_traj.py
"""
import json
import os
from pathlib import Path
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent


def config():
    return {"system": {"loader": "ala2"},
            "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"},
                    {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
            "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["phi", "psi"], "sigma": [0.15, 0.15],
                        "barrier": 20.0, "pace": 500, "temperature": 300.0,
                        "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"], "grid_bin": [210, 110]}],
            "sidecar": {"method": "opes", "update_stride": 1},
            "run": {"platform": "CUDA", "precision": "mixed", "segment_steps": 500, "checkpoint_every": 4,
                    "mode": "strict", "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002,
                    "seed": 20261102, "minimize": {"tolerance": 10.0, "max_steps": 200},
                    "trajectory": {"every_steps": 5000}}}


def main():
    import mdtraj as md
    from om_sampling.runtime import api
    out = HERE / "run_smoke"
    if out.exists():
        shutil.rmtree(out)          # this script's own output only
    api.Job.from_config(config(), outdir=str(out)).run(20000)
    job = api.Job.from_config(config(), outdir=str(out))
    job.run(30000)
    top = md.Topology.from_openmm(job.topology)
    t = md.load_dcd(str(out / "trajectory.dcd"), top=top)
    col = {int(r.split()[0]): [float(x) for x in r.split()[3:5]]
           for r in open(out / "colvar.dat") if not r.startswith("#")}
    steps = [5000 * k for k in range(t.n_frames)]
    _, phi = md.compute_phi(t)
    _, psi = md.compute_psi(t)
    d = lambda a, b: np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    dphi = max(d(phi[k, 0], col[s][0]) for k, s in enumerate(steps))
    dpsi = max(d(psi[k, 0], col[s][1]) for k, s in enumerate(steps))
    res = {"frames": t.n_frames, "atoms": t.n_atoms, "steps": steps,
           "max_dphi_rad": float(dphi), "max_dpsi_rad": float(dpsi),
           "dcd_box_nm": t.unitcell_lengths[0].tolist(), "dcd_angles": t.unitcell_angles[0].tolist(),
           "bytes": os.path.getsize(out / "trajectory.dcd")}
    print(json.dumps(res), flush=True)
    json.dump(res, open(HERE / "smoke_traj.json", "w"), indent=1)


if __name__ == "__main__":
    main()
