"""MetaD free energy from the final bias (PLUMED sum_hills; 2026-12-16, TODOLIST 1215 H26). No OpenMM, no torch.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.analysis.sum_hills RUN_DIR [--out fes.json]

RUN_DIR: a run with sidecar method metad (analysis.metad_reweight.load). The hills of state.json are summed on the
method's own grid (MetaDMethod.load, PlumedGrid: the bias the MD saw at the end); F = -gamma / (gamma - 1) V
(well-tempered MetaD only, biasfactor gamma > 1); shifted to min 0. Output JSON: the grid axes (node
coordinates, periodic axes without the repeated end node) and F in kJ/mol, row-major with the first CV fastest
(PlumedGrid's layout). No conclusions are written.

--external PATH.npy (2026-12-16, TODOLIST 1215 H58): also saves the final bias V (not F) as an array of shape
(n_0[, n_1]) indexed [i0, i1] (the spec/bias.py external layout: non-periodic axes with both end nodes, periodic axes
without the repeated end) and adds "external" to the output: a ready bias entry {kind: external, cvs, file,
grid_min, grid_max} that reapplies the frozen MetaD bias as a static TorchForce bias (e.g. for a production run).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def run(run_dir, external=None) -> dict:
    from .metad_reweight import load
    from ..sidecar.methods.metad import PlumedGrid
    m, cfg, hills = load(run_dir)                    # well-tempered only (load refuses biasfactor <= 1)
    grid = PlumedGrid(*m.grid_args)
    for rec in sorted(hills, key=lambda r: int(r[0])):
        grid.add_hill(rec[2], m.sigma, rec[3], m.interval)
    v = np.asarray(grid.value, dtype=np.float64)
    fac = m.biasfactor / (m.biasfactor - 1.0)
    F = -fac * v
    F -= F.min()
    axes = [[float(grid.min[k] + grid.dx[k] * i) for i in range(grid.nbin[k])] for k in range(len(grid.nbin))]
    out = {"run_dir": run_dir, "cvs": list(m.bias.cvs), "hills": len(hills), "factor": fac, "axes": axes,
           "F": [float(x) for x in F]}
    if external is not None:
        arr = v.reshape(grid.nbin[::-1]).T                   # first index fastest -> [i0, i1]
        np.save(external, arr)
        gmax = [float(grid.max_domain[k]) if grid.periodic[k] else float(grid.min[k] + grid.dx[k] * (grid.nbin[k] - 1))
                for k in range(grid.d)]
        out["external"] = {"name": f"{m.bias.name}frozen", "kind": "external", "cvs": list(m.bias.cvs),
                           "file": os.path.abspath(external), "grid_min": [float(x) for x in grid.min],
                           "grid_max": gmax}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--external", default=None, help="save the final bias V here (.npy) for an external bias")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    txt = json.dumps(run(a.run_dir, a.external), indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
