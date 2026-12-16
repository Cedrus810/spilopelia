"""3-D occupancy density of selected atoms (e.g. water oxygens) on a grid, written as OpenDX (2026-12-16, TODOLIST
1215 H106). MDTraj.

    PYTHONPATH=src python -m om_sampling.analysis.density TRAJ --top PDB --sel "sel:water name=O" \
        [--align "sel:protein name=CA"] [--center "sel:resname LIG"] [--size-nm 2.0] [--spacing-nm 0.05] \
        [--stride 1] [--out density.dx]

Every frame is first superposed on frame 0 with the --align atoms (optimal rotation + translation; omit for no
fitting), then the --sel atoms are binned on a cubic grid of edge --size-nm and spacing --spacing-nm centred on the
centroid of --center in frame 0 (default: the --align atoms, else the --sel atoms). Periodic images: before fitting,
every --sel atom is put at its minimum image relative to the grid centre of that frame (the --center centroid in the
unfitted frame), so waters wrapped to the far side of the box still count. Output: OpenDX (Angstrom, origin = the
first voxel centre, z index fastest as in the DX convention) of the number density in nm^-3 averaged over frames
(read_dx reads it back in nm); density.json
with the voxel count, frames, mean occupancy, and the maximum density / bulk density ratio when --bulk-nm3 is given
(e.g. 33.4 for water oxygens). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _idx(t, s):
    from ..cv.selection import resolve_entry
    g = resolve_entry(s, t.topology.to_openmm())
    return np.array(list(g) if isinstance(g, tuple) else [g])


def write_dx(path, grid, origin, spacing):
    nx, ny, nz = grid.shape
    with open(path, "w") as f:
        f.write(f"object 1 class gridpositions counts {nx} {ny} {nz}\n")
        f.write(f"origin {origin[0] * 10:.6f} {origin[1] * 10:.6f} {origin[2] * 10:.6f}\n")
        for k in range(3):
            d = [0.0, 0.0, 0.0]
            d[k] = spacing * 10
            f.write(f"delta {d[0]:.6f} {d[1]:.6f} {d[2]:.6f}\n")
        f.write(f"object 2 class gridconnections counts {nx} {ny} {nz}\n")
        f.write(f"object 3 class array type double rank 0 items {grid.size} data follows\n")
        flat = grid.ravel(order="C")                 # z fastest (DX order)
        for i in range(0, flat.size, 3):
            f.write(" ".join(f"{v:.6e}" for v in flat[i:i + 3]) + "\n")
        f.write('attribute "dep" string "positions"\nobject "density" class field\n'
                'component "positions" value 1\ncomponent "connections" value 2\ncomponent "data" value 3\n')


def read_dx(path):
    """(grid, origin nm, spacing nm) of a DX written by write_dx (Angstrom in the file)."""
    lines = open(path).read().splitlines()
    counts = [int(v) for v in lines[0].split()[-3:]]
    origin = np.array([float(v) for v in lines[1].split()[1:]]) / 10
    spacing = float(lines[2].split()[1]) / 10
    vals = []
    for ln in lines[7:]:
        if ln.startswith("attribute"):
            break
        vals += [float(v) for v in ln.split()]
    return np.array(vals).reshape(counts), origin, spacing


def run(traj, top, sel, align=None, center=None, size_nm=2.0, spacing_nm=0.05, stride=1, bulk=None,
        out="density.dx") -> dict:
    import mdtraj as md
    t = md.load(traj, top=top, stride=stride)
    si = _idx(t, sel)
    ai = _idx(t, align) if align else None
    ci = _idx(t, center) if center else (ai if ai is not None else si)
    xyz = t.xyz.astype(np.float64).copy()
    if t.unitcell_vectors is not None:                  # minimum image of --sel atoms about the frame's centre
        for f in range(t.n_frames):
            c = xyz[f, ci].mean(0)
            box = t.unitcell_vectors[f].astype(np.float64)
            d = xyz[f, si] - c
            frac = d @ np.linalg.inv(box)
            d = (frac - np.round(frac)) @ box
            xyz[f, si] = c + d
    if ai is not None:
        ref = xyz[0, ai]
        rc = ref.mean(0)
        for f in range(t.n_frames):
            x = xyz[f, ai]
            xc = x.mean(0)
            u, _, vt = np.linalg.svd((x - xc).T @ (ref - rc))
            dd = np.sign(np.linalg.det(vt.T @ u.T))
            R = vt.T @ np.diag([1.0, 1.0, dd]) @ u.T
            xyz[f] = (xyz[f] - xc) @ R.T + rc
    centre = xyz[0, ci].mean(0)
    n = int(round(size_nm / spacing_nm))
    edges = [centre[k] - 0.5 * n * spacing_nm + spacing_nm * np.arange(n + 1) for k in range(3)]
    H, _ = np.histogramdd(xyz[:, si].reshape(-1, 3), bins=edges)
    rho = H / (t.n_frames * spacing_nm ** 3)
    origin = np.array([e[0] + 0.5 * spacing_nm for e in edges])
    write_dx(out, rho, origin, spacing_nm)
    res = {"frames": int(t.n_frames), "voxels": [n, n, n], "spacing_nm": spacing_nm, "origin_nm": origin.tolist(),
           "atoms_per_frame_in_grid": float(H.sum() / t.n_frames), "max_density_nm3": float(rho.max()), "out": out}
    if bulk:
        res["max_over_bulk"] = float(rho.max() / bulk)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--align", default=None)
    ap.add_argument("--center", default=None)
    ap.add_argument("--size-nm", type=float, default=2.0)
    ap.add_argument("--spacing-nm", type=float, default=0.05)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--bulk-nm3", type=float, default=None)
    ap.add_argument("--out", default="density.dx")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.traj, a.top, a.sel, a.align, a.center, a.size_nm, a.spacing_nm, a.stride, a.bulk_nm3,
                         a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
