"""Frozen OPES bias as a static `external` grid bias (2026-12-16, TODOLIST 1215 H69; the OPES counterpart of
sum_hills --external). No OpenMM, no torch.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.analysis.opes_export RUN_DIR --nodes 201[,121] \
        [--out v.npy]

RUN_DIR: an OPES run (opes_metad / opes_explore, one bias of 1 or 2 CVs; opes_dg.load_method). The final bias
V(s) (opes_dg.final_bias: the method's own kernel sum, Zed, epsilon) is evaluated on the nodes of the bias's
grid_min / grid_max box: a non-periodic axis gets --nodes points including both ends, a periodic one --nodes points
without the repeated end (the spec/bias.py external layout). Saved as an array (n_0[, n_1]) indexed [i0, i1]; the
output JSON's "external" entry {kind: external, cvs, file, grid_min, grid_max} reapplies the frozen bias (e.g. for a
static-bias production run or a restraint-free reweighting check). Between nodes the external bias is the Catmull-Rom
interpolant of V, so the node spacing sets how closely it follows V. No conclusions are written.
An opes_kernels run (no grid) is written as a kernel table instead (kind kernel_table, no --nodes): the same function.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .opes_dg import final_bias, load_method


def export_kernels(m, cfg, path: str) -> dict:
    """the final bias of an opes_kernels run as a kernel_table bias (bias/kernel_table.py): the same function, no
    interpolation."""
    from ..bias.kernel_table import KernelTable
    units = {c.name: c.units for c in cfg.cvs}
    KernelTable.from_method(m, [units[cv] for cv in m.bias.cvs]).save(path)
    return {"name": f"{m.bias.name}frozen", "kind": "kernel_table", "cvs": list(m.bias.cvs), "file": os.path.abspath(path)}


def export_grid(m, nodes, periods: dict, path: str) -> dict:
    cvs = list(m.bias.cvs)
    p = m.bias.parameters
    if len(nodes) != len(cvs) or len(cvs) not in (1, 2):
        raise ValueError(f"opes_export: one --nodes value per CV, 1 or 2 CVs (bias has {cvs})")
    axes = []
    for i, cv in enumerate(cvs):
        lo, hi, n = float(p["grid_min"][i]), float(p["grid_max"][i]), int(nodes[i])
        if n < 2:
            raise ValueError("opes_export: --nodes >= 2")
        axes.append(lo + (hi - lo) * np.arange(n) / n if periods.get(cv, 0.0) > 0 else np.linspace(lo, hi, n))
    mesh = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([g.reshape(-1) for g in mesh])
    v = final_bias(m, pts).reshape(mesh[0].shape)
    np.save(path, v)
    return {"name": f"{m.bias.name}frozen", "kind": "external", "cvs": cvs, "file": os.path.abspath(path),
            "grid_min": [float(x) for x in p["grid_min"]], "grid_max": [float(x) for x in p["grid_max"]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--nodes", default=None, help="grid nodes per CV (opes_metad / opes_explore)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    comps, cfg, _ = load_method(a.run_dir)
    if len(comps) != 1:
        raise SystemExit("opes_export: one OPES bias per run (composite runs: export each component's run)")
    if comps[0].bias.kind == "opes_kernels":
        out = a.out or os.path.join(a.run_dir, "kernel_table.npz")
        print(json.dumps({"kernel_table": export_kernels(comps[0], cfg, out)}, indent=1))
        return 0
    if a.nodes is None:
        ap.error("--nodes is needed for a grid export")
    periods = {c.name: c.period for c in cfg.cvs}
    out = a.out or os.path.join(a.run_dir, "opes_bias.npy")
    ext = export_grid(comps[0], [int(x) for x in a.nodes.split(",")], periods, out)
    print(json.dumps({"external": ext}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
