"""Export the final coordinates of finished 1D hydration OPES runs (request from session abfe-ibs-64, 2026-11-02).
Read-only on the run directories: rebuild System + path A/B forces from <run>/config.resolved.yaml exactly as api.Job
does (loader, PathABias, PathBMetaD, LangevinMiddle, CUDA + the run's precision), loadCheckpoint(<run>/checkpoint_<step>.chk),
then write <base>/ends/<name>.npz with positions_nm (getState positions as integrated, not re-wrapped), box_nm, step.
Check: the float64 readout of the CVs at the loaded state vs the last colvar.dat row (same step, same quantity).

    PYTHONPATH=src:<base> python export_ends.py <base> <run dir relative to base> [...]
"""
import json
import os
import sys
import time

import numpy as np


def main():
    base, runs = sys.argv[1], sys.argv[2:]
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec.bias import TABLE_KINDS
    from om_sampling.spec.config import load_config
    os.makedirs(os.path.join(base, "ends"), exist_ok=True)
    for rel in runs:
        t0 = time.time()
        run = os.path.join(base, rel)
        cfg = load_config(os.path.join(run, "config.resolved.yaml"))
        st = json.load(open(os.path.join(run, "state.json")))
        job = Job.from_config(cfg, outdir=os.path.join("/nonexistent-outdir", rel))   # build only; nothing is written
        ro = job.run_opts
        pa = PathABias.from_config(cfg, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
        table = [b for b in cfg.biases if b.kind in TABLE_KINDS]
        if table:
            PathBMetaD(pa, table[0], job.system, cuda_graphs=bool(ro["cuda_graphs"]))
        integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                            ro["timestep_ps"] * u.picoseconds)
        ctx = mm.Context(job.system, integ, mm.Platform.getPlatformByName(ro["platform"]), {"Precision": ro["precision"]})
        ctx.loadCheckpoint(open(os.path.join(run, st["checkpoint"]), "rb").read())
        s = ctx.getState(getPositions=True)
        step = int(ctx.getStepCount())
        pos = s.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = np.array([[v.x, v.y, v.z] for v in s.getPeriodicBoxVectors().value_in_unit(u.nanometer)])
        cv = pa.cv_values_from_state(s)
        last = open(os.path.join(run, "colvar.dat")).read().strip().splitlines()[-1].split()
        names = [c.name for c in cfg.cvs]
        col_step, col_cv = int(last[0]), [float(x) for x in last[3:3 + len(names)]]
        name = os.path.basename(os.path.normpath(rel))
        out = os.path.join(base, "ends", f"{name}.npz")
        np.savez(out, positions_nm=np.asarray(pos, dtype=np.float64), box_nm=box, step=np.int64(step))
        print(json.dumps({"run": rel, "out": out, "atoms": int(pos.shape[0]), "step": step, "state_step": st["step"],
                          "colvar_step": col_step, "cv_names": names, "cv_readout": [float(x) for x in cv],
                          "cv_colvar": col_cv, "max_abs_diff": float(np.max(np.abs(np.asarray(cv) - col_cv))),
                          "seconds": round(time.time() - t0, 1)}), flush=True)
        del ctx, integ


if __name__ == "__main__":
    main()
