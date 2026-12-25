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
Kernel biases (2026-12-22, plan 12-16 ticket T130): for every opes_kernels / kernel_table / lowrank_opes bias on the
native path, "native_kernels" lists the module library this process would load (OM_ES_MOLINK_MODULES) and its version,
the version the bias needs, inputs, kernel dimensions, projection shape, periodic CVs, capacity, the class api.Job
would use ("selected", None if it cannot run) and every reason why not ("problems"). Nothing is reduced or replaced: 9
kernel dimensions are an error, not 8. A config that does not parse is reported the same way ("problems" at the top).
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


def native_kernels(cfg, pa, cvd: dict) -> list:
    """T130: one record per kernel / low-rank bias (module docstring). pa: a built PathABias of the config."""
    from ..bias.kernel_table import KernelTable, periodic_flags
    from . import molink_force as mf
    backend = dict(cfg.extra.get("run") or {}).get("force_backend", "torch")
    byname = {c.name: c for c in pa.cvs}
    out = []
    for b in cfg.biases:
        if b.kind not in ("opes_kernels", "kernel_table", "lowrank_opes"):
            continue
        p, bad, t = b.parameters, [], None
        if b.kind == "lowrank_opes" and backend != "molink":
            continue                                         # TorchForce path: no module involved
        rec = {"bias": b.name, "kind": b.kind, "force_backend": backend, "inputs": len(b.cvs),
               "periodic_cvs": [cv for cv in b.cvs if byname[cv].period > 0], "library": None, "module_version": None}
        A = p.get("projection")
        if b.kind == "kernel_table":
            try:
                t = KernelTable.load(p["file"])
                rec.update(kernels=t.n, file=p["file"], table_version=t.version)
                A = t.A
                t.check_bias(b, pa.cvs)
                rec["value_kJmol"] = float(t.energy([cvd[cv] for cv in t.cvs])[0][0])
            except (OSError, ValueError) as e:
                bad.append(str(e))
        elif b.kind == "opes_kernels":
            try:
                periodic_flags(b.name, b.cvs, byname, A is not None)
            except ValueError as e:
                bad.append(str(e))
        if b.kind == "lowrank_opes":
            d = int(p.get("subspace") or len(b.cvs))
            need = (0, 8, 23) if p.get("subspace") is None else (0, 8, 24)
        else:
            d = len(b.cvs) if A is None else len(A)
            need = mf.kernel_module_version(d, bool(rec["periodic_cvs"]))
            rec["projection_shape"] = None if A is None else [len(A), len(b.cvs)]
            rec["capacity"] = p.get("capacity", None if t is None else max(1, t.n))
        rec.update(kernel_dimensions=d, needs_version=".".join(map(str, need)))
        if backend != "molink":
            bad.append(f"{b.kind} exists only on the native path: set run.force_backend: molink (now {backend})")
        try:
            rec["library"] = mf.module_library("ost_geom_bias")
            have = mf.module_version(rec["library"])
            rec["module_version"] = ".".join(map(str, have))
            if have < need:
                bad.append(f"module {rec['module_version']} is older than {rec['needs_version']}, needed for {d} kernel "
                           f"dimensions{' with angles' if rec['periodic_cvs'] else ''} (choose a build with OM_ES_MOLINK_MODULES)")
        except RuntimeError as e:
            bad.append(str(e))
        if backend == "molink" and not os.environ.get("OM_ES_MOLINK_BUILD"):
            bad.append("OM_ES_MOLINK_BUILD is not set (molink's CUDA plugin build)")
        if b.kind != "lowrank_opes" and not (rec["periodic_cvs"] and A is not None) and rec["capacity"]:
            try:
                mf.OpesKernelsNative.build_config(pa, b.cvs, rec["capacity"], None if A is None else d)
            except (ValueError, KeyError, NotImplementedError) as e:
                bad.append(f"the native module cannot compute these CVs: {e}")
        cls = {"opes_kernels": "PathBKernels", "kernel_table": "KernelTableBias", "lowrank_opes": "PathBLowRankNative"}
        rec.update(selected=None if bad else cls[b.kind], problems=bad)
        out.append(rec)
    return out


def run(config_path: str, workdir: str | None = None, gpu: bool = False) -> dict:
    import openmm.unit as u
    from ..bias.reference import energy
    from ..spec.bias import STATIC_KINDS, TABLE_KINDS
    from ..spec.config import load_config
    from .api import Job
    from .openmm_torchforce import PathABias
    try:
        cfg = load_config(config_path)
    except ValueError as e:
        return {"config": os.path.abspath(config_path), "ok": False, "problems": [str(e)], "cvs": []}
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
    kern = native_kernels(cfg, pa, cvd)
    ok &= all(not r["problems"] for r in kern)
    ro = {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v))
          for k, v in job.run_opts.items()}
    out = {"config": os.path.abspath(config_path), "ok": bool(ok),
           "system": {"particles": job.system.getNumParticles(), "periodic": bool(pa.use_pbc),
                      "forces": [type(f).__name__ for f in job.system.getForces()]},
           "cvs": [{"name": n, "value": cvd[n], "period": periods[n]} for n in pa.cv_names],
           "static_biases": rep_b, "static_total_kJmol": float(sum(r["energy_kJmol"] for r in rep_b)),
           "table_cvs": tables, "native_kernels": kern, "run": ro}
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
    bad = r.get("problems", []) + [f"{k['bias']}: {m}" for k in r.get("native_kernels", []) for m in k["problems"]]
    print(txt if not a.out else json.dumps({"ok": r["ok"], "cvs": {c["name"]: c["value"] for c in r["cvs"]},
                                            **({"problems": bad} if bad else {})}))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
