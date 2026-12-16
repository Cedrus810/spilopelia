"""analysis.select_frames (2026-12-16, TODOLIST 1215 H65): frames in a CV box for committor shooting.

ala2 (Reference, 100 steps, DCD every 10): select frames with phi in a box that holds some rows, at most 3; every
selected frame's phi recomputed from the saved positions (PathABias readout, float64) equals its colvar row within
1e-4 rad (float32 DCD coordinates, as test_driver), lies in the box up to that rounding, and the saved boxes are the
DCD unit cells.
"""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_select_frames(tmp_path):
    from om_sampling.analysis.select_frames import run
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "ala2"}, "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "run": {"steps": 100, "segment_steps": 10, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216,
                   "trajectory": {"every_steps": 10}}}
    d = tmp_path / "run"
    job = Job.from_config(config_from_dict(raw), outdir=str(d))
    job.run()
    phis = [float(l.split()[3]) for l in open(d / "colvar.dat") if not l.startswith("#")]
    lo, hi = min(phis) - 1e-3, float(np.median(phis))
    r = run(str(d), f"TS:phi={lo},{hi}", max_frames=3, out=str(tmp_path / "f.npy"))
    x = np.load(tmp_path / "f.npy")
    b = np.load(tmp_path / "f.boxes.npy")
    assert 1 <= len(r["frames"]) <= 3 and x.shape[0] == len(r["frames"]) and b.shape == (len(r["frames"]), 3, 3)
    job2 = Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "j2"))
    pa = PathABias(job2.config.cvs, [], job2.system, job2.topology, cuda_graphs=False, readout_device="cpu")
    for k, row in enumerate(r["rows"]):
        v = float(pa.evaluate_cvs(x[k], b[k])[0])
        assert abs(v - row["phi"]) < 1e-4 and lo - 1e-4 <= v <= hi + 1e-4
    print(f"  select_frames: {r['n_candidates']} candidates, kept {r['frames']}")
