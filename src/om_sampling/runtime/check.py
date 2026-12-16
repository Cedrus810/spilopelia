"""Pre-flight check of a config before a (GPU, long) run: everything is built and evaluated once on the CPU, nothing
is stepped (2026-12-16, TODOLIST 1215 H82).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.check CONFIG [--out check.json]

Loads the System through the config's loader, resolves every CV against its topology, builds the path A TorchForce
module (PathABias, Reference / CPU readout, cuda_graphs off), and reports at the loader's positions:
  * every CV value (float64 readout) and its period;
  * every static bias's energy (bias.reference.energy at the spec values) and the total;
  * for every table bias (metad / opes / ... with grid_min / grid_max): whether each of its CVs lies inside the grid
    (a non-periodic CV outside the grid stops a path B run at the first boundary), with the margin;
  * the System: particles, forces, periodicity, and the run: block as api.Job parsed it.
--gpu (2026-12-16, TODOLIST 1215 H83): also builds the path A force (static biases) on CUDA in the run's precision
with CUDA Graphs as the run would, and on Reference, and reports both energies and the relative differences of energy
and forces at the loader's positions (numbers only, no pass / fail: mixed precision differs from Reference by its
float32 parts).
Exit status 0 when everything built and every table CV is inside its grid, 1 otherwise (the report is written either
way). Builds nothing on the GPU and starts no Sidecar. No conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np


def gpu_parity(job, cfg, static) -> dict:
    """Path A force energy / forces on CUDA (run precision, graphs as the run) vs Reference at the loader positions."""
    import openmm as mm
    import openmm.unit as u
    from .openmm_torchforce import PathABias
    if not static:
        return {"skipped": "no static biases (no path A force)"}
    if "CUDA" not in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]:
        return {"skipped": "no CUDA platform"}
    xml = mm.XmlSerializer.serialize(job.system)
    res = {}
    for plat, graphs in (("Reference", False), ("CUDA", bool(job.run_opts["cuda_graphs"]))):
        s = mm.XmlSerializer.deserialize(xml)
        pa = PathABias(job.config.cvs, static, s, job.topology, cuda_graphs=graphs, readout_device="cpu")
        s.getForce(pa.force_index).setForceGroup(31)
        props = {"Precision": job.run_opts["precision"]} if plat == "CUDA" else {}
        c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat), props)
        if job.box is not None:
            c.setPeriodicBoxVectors(*job.box)
        c.setPositions(job.positions)
        for _ in range(3):                                  # capture on the first calls; keep the last
            st = c.getState(getEnergy=True, getForces=True, groups={31})
        res[plat] = (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                     st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    (er, fr), (eg, fg) = res["Reference"], res["CUDA"]
    return {"energy_reference": er, "energy_cuda": eg, "precision": job.run_opts["precision"],
            "cuda_graphs": bool(job.run_opts["cuda_graphs"]),
            "energy_rel_diff": abs(eg - er) / max(1.0, abs(er)),
            "force_rel_diff": float(np.abs(fg - fr).max()) / max(1.0, float(np.abs(fr).max()))}


def run(config_path: str, workdir: str | None = None, gpu: bool = False) -> dict:
    import openmm.unit as u
    from ..bias.reference import energy
    from ..spec.bias import STATIC_KINDS, TABLE_KINDS
    from ..spec.config import load_config
    from .api import Job
    from .openmm_torchforce import PathABias
    cfg = load_config(config_path)
    workdir = workdir or os.path.join(os.path.dirname(os.path.abspath(config_path)), "_check")
    base = dataclasses.replace(cfg, biases=tuple(b for b in cfg.biases if b.kind in STATIC_KINDS),
                               extra={k: v for k, v in cfg.extra.items() if k != "sidecar"})
    job = Job.from_config(base, outdir=workdir)
    pa = PathABias(job.config.cvs, [], job.system, job.topology, cuda_graphs=False, readout_device="cpu",
                   add_to_system=False)
    x = job.positions.value_in_unit(u.nanometer) if isinstance(job.positions, u.Quantity) else job.positions
    box = None
    if pa.use_pbc:
        b = job.box
        box = np.asarray(b.value_in_unit(u.nanometer) if isinstance(b, u.Quantity) else
                         [[v.value_in_unit(u.nanometer) for v in vec] if hasattr(vec[0], "value_in_unit") else vec
                          for vec in b], dtype=np.float64)
    vals = [float(v) for v in pa.evaluate_cvs(np.asarray(x, dtype=np.float64), box)]
    cvd = dict(zip(pa.cv_names, vals))
    periods = {c.name: c.period for c in pa.cvs}
    static = [b for b in cfg.biases if b.kind in STATIC_KINDS and b.kind != "abmd"]
    rep_b, ok = [], True
    for b in static:
        rep_b.append({"name": b.name, "kind": b.kind, "energy_kJmol": energy([b], cvd, periods)})
    tables = []
    for b in cfg.biases:
        if b.kind not in TABLE_KINDS or "grid_min" not in b.parameters:
            continue
        for i, cv in enumerate(b.cvs):
            lo, hi = float(b.parameters["grid_min"][i]), float(b.parameters["grid_max"][i])
            v = cvd[cv]
            inside = periods.get(cv, 0.0) > 0 or lo <= v <= hi
            ok &= inside
            tables.append({"bias": b.name, "cv": cv, "value": v, "grid": [lo, hi], "inside": inside,
                           "margin": None if periods.get(cv, 0.0) > 0 else float(min(v - lo, hi - v))})
    ro = {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v))
          for k, v in job.run_opts.items()}
    out = {"config": os.path.abspath(config_path), "ok": bool(ok),
           "system": {"particles": job.system.getNumParticles(), "periodic": bool(pa.use_pbc),
                      "forces": [type(f).__name__ for f in job.system.getForces()]},
           "cvs": [{"name": n, "value": cvd[n], "period": periods[n]} for n in pa.cv_names],
           "static_biases": rep_b, "static_total_kJmol": float(sum(r["energy_kJmol"] for r in rep_b)),
           "table_cvs": tables, "run": ro}
    if gpu:
        out["gpu_parity"] = gpu_parity(job, cfg, static)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gpu", action="store_true", help="also compare the path A force on CUDA with Reference")
    a = ap.parse_args(argv)
    r = run(a.config, gpu=a.gpu)
    txt = json.dumps(r, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    print(txt if not a.out else json.dumps({"ok": r["ok"], "cvs": {c["name"]: c["value"] for c in r["cvs"]}}))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
