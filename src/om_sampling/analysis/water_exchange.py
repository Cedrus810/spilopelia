"""Residence and exchange of water molecules at sites (2026-12-23, TODOLIST 14). MDTraj for the trajectory.

    PYTHONPATH=src python -m om_sampling.analysis.water_exchange TRAJ --top PDB --site "NAME:RADIUS:ENTRY" [--site ...]
        [--point "NAME:RADIUS:x,y,z" --align "sel:..." [--ref PDB]] [--waters "sel:water element=O"]
        [--r-off R] [--gap 0] [--dt-ps X] [--stride 1] [--out exchange.json]

A site is a sphere of RADIUS (nm) about ENTRY (an atom or group, cv.selection syntax: geometric centre, so it moves with
the protein), or about a fixed point given in the coordinates of --ref (default --top) and carried along by the rigid
fit of the --align atoms (e.g. a peak of analysis.density).

Assignment, frame by frame, by the identity of the molecule: a water already holding a site keeps it as long as it is
within --r-off (default RADIUS); the sites left over take waters within RADIUS, nearest pair first. A site holds at most
one water and a water at most one site.

A visit = one water at one site. Absences of up to --gap frames (stride counted) in which the water is at no other site
are bridged ("the same water came back"); --gap 0 gives continuous residence. A visit that starts within the first
gap + 1 frames or ends within the last gap + 1 is marked as cut off, and enters the residence time as such
(_traj.lifetime). exchange[i][j] counts waters going from site i to site j within the gap; the last row / column is
"bulk" (anywhere else). replaced = how often the next visit at a site is by another water. The occupancy of a site says
nothing about exchange: two waters changing places leave it at 1.
Times are in ps with --dt-ps (spacing of the frames in the file), else in frames of the file. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from ._traj import centre, frames, lifetime, mic, select, topology


def assign(d, r_on, r_off, prev) -> np.ndarray:
    """water held by each site (or -1) from distances d (sites, waters) and the holders of the previous frame"""
    occ = np.full(len(d), -1)
    for s, w in enumerate(prev):
        if w >= 0 and d[s, w] <= r_off[s]:
            occ[s] = w
    si, wi = np.nonzero(d <= np.asarray(r_on)[:, None])
    taken = set(occ[occ >= 0].tolist())
    for k in np.argsort(d[si, wi], kind="stable"):
        if occ[si[k]] < 0 and int(wi[k]) not in taken:
            occ[si[k]] = wi[k]
            taken.add(int(wi[k]))
    return occ


def visits(occ, gap=0) -> list:
    """[{water, site, first, last, frames, cut_start, cut_end}] by water, then time; occ (frames, sites) = water or -1"""
    T, out = len(occ), []
    f, s = np.nonzero(occ >= 0)
    w = occ[f, s]
    order = np.lexsort((f, w))
    for k in order:
        a = {"water": int(w[k]), "site": int(s[k]), "first": int(f[k]), "last": int(f[k]), "frames": 1}
        b = out[-1] if out else None
        if b and b["water"] == a["water"] and b["site"] == a["site"] and a["first"] - b["last"] - 1 <= gap:
            b["last"] = a["first"]
            b["frames"] += 1
        else:
            out.append(a)
    for v in out:
        v["cut_start"], v["cut_end"] = v["first"] <= gap, v["last"] >= T - 1 - gap
    return out


def analyse(occ, names, gap=0, dt=1.0) -> dict:
    n = len(names)
    vs = visits(occ, gap)
    M = np.zeros((n + 1, n + 1), dtype=int)
    for i, v in enumerate(vs):
        p = vs[i - 1] if i and vs[i - 1]["water"] == v["water"] else None
        if p is not None and v["first"] - p["last"] - 1 <= gap:
            M[p["site"], v["site"]] += 1
            v["from"], p["to"] = names[p["site"]], names[v["site"]]
        elif not v["cut_start"]:
            M[n, v["site"]] += 1
            v["from"] = "bulk"
        nx = vs[i + 1] if i + 1 < len(vs) and vs[i + 1]["water"] == v["water"] else None
        if not v["cut_end"] and (nx is None or nx["first"] - v["last"] - 1 > gap):
            M[v["site"], n] += 1
            v["to"] = "bulk"
    sites = {}
    for s, name in enumerate(names):
        mine = sorted((v for v in vs if v["site"] == s), key=lambda v: v["first"])
        # a water cut off at the end that has already turned up at another site did leave
        left = [v["cut_start"] and "from" not in v for v in mine]
        right = [v["cut_end"] and "to" not in v for v in mine]
        r = lifetime([v["last"] - v["first"] + 1 for v in mine], left, right, dt)
        sites[name] = {"occupancy": float((occ[:, s] >= 0).mean()), "waters": len({v["water"] for v in mine}),
                       "replaced": sum(a["water"] != b["water"] for a, b in zip(mine, mine[1:])), "residence": r}
    return {"sites": sites, "exchange": {"labels": list(names) + ["bulk"], "counts": M.tolist()}, "visits": vs}


def occupancy(it, sites, r_on, r_off, n_sites_atoms, align=None, points=None):
    """(frame numbers, occ) from an iterator of (k, xyz, box); xyz = site atoms, align atoms, waters in this order;
    sites = lists of local indices, points = fixed points (n, 3) in the frame of align (reference coordinates)"""
    ks, occ, prev = [], [], np.full(len(r_on), -1)
    na = 0 if align is None else len(align)
    for k, x, box in it:
        c = [centre(x[g], box) for g in sites]
        if points is not None:
            y = x[n_sites_atoms:n_sites_atoms + na]
            if box is not None:
                from ..cv.reference import make_whole
                y = make_whole(y, box)
            y0, r0 = y.mean(0), align.mean(0)
            u, _, vt = np.linalg.svd((align - r0).T @ (y - y0))
            R = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
            c += [R @ (p - r0) + y0 for p in points]
        w = x[n_sites_atoms + na:]
        d = np.linalg.norm(mic(w[None] - np.array(c)[:, None], box), axis=-1)
        prev = assign(d, r_on, r_off, prev)
        ks.append(k)
        occ.append(prev)
    return np.array(ks), np.array(occ)


def run(traj, top, sites, points=(), align=None, ref=None, waters="sel:water element=O", r_off=None, gap=0, dt_ps=None,
        stride=1) -> dict:
    t = topology(top)
    omm = t.to_openmm()
    groups = [select(e, omm) for _, _, e in sites]
    wi = select(waters, omm)
    ai, ref_xyz = np.zeros(0, dtype=int), None
    if points:
        import mdtraj as md
        if align is None:
            raise ValueError("--point needs --align (the atoms that carry the point along)")
        ai = select(align, omm)
        ref_xyz = np.asarray(md.load(ref or top).xyz[0], dtype=np.float64)[ai]
    names = [s[0] for s in sites] + [p[0] for p in points]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"sites need distinct names, got {names}")
    r_on = np.array([float(s[1]) for s in list(sites) + list(points)])
    off = r_on if r_off is None else np.full(len(r_on), float(r_off))
    if np.any(off < r_on):
        raise ValueError("--r-off is smaller than a site's radius")
    n0, loc = 0, []
    for g in groups:
        loc.append(np.arange(n0, n0 + len(g)))
        n0 += len(g)
    atoms = np.concatenate(groups + [ai, wi]).astype(int)
    ks, occ = occupancy(frames(traj, top, atoms, stride), loc, r_on, off, n0, ref_xyz,
                        np.array([p[2] for p in points], dtype=float) if points else None)
    out = analyse(occ, names, gap, stride * (dt_ps or 1.0))
    for v in out["visits"]:
        a = t.atom(int(wi[v["water"]]))
        v.update(atom=int(a.index), residue=int(a.residue.index), first=int(ks[v["first"]]), last=int(ks[v["last"]]),
                 site=names[v["site"]])
        del v["water"]
    return {"traj": str(traj), "frames": len(ks), "stride": stride, "gap": gap, "time_unit": "ps" if dt_ps else "frames",
            "radius": r_on.tolist(), "r_off": off.tolist(), **out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--site", action="append", default=[], help='"NAME:RADIUS:ENTRY"')
    ap.add_argument("--point", action="append", default=[], help='"NAME:RADIUS:x,y,z" (nm, in --ref)')
    ap.add_argument("--align", default=None)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--waters", default="sel:water element=O")
    ap.add_argument("--r-off", type=float, default=None)
    ap.add_argument("--gap", type=int, default=0)
    ap.add_argument("--dt-ps", type=float, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    pts = [p.split(":", 2) for p in a.point]
    r = run(a.traj, a.top, [s.split(":", 2) for s in a.site], [(n, r_, [float(v) for v in x.split(",")]) for n, r_, x in pts],
            a.align, a.ref, a.waters, a.r_off, a.gap, a.dt_ps, a.stride)
    txt = json.dumps(r, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
