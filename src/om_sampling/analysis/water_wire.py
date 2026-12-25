"""Water wires of any length between two groups: connectivity, shortest chain, where the chain breaks, lifetimes (2026-12-23,
TODOLIST 16). MDTraj. The biasable counterpart is the CV kind `water_wire` (spec/cv.py).

    PYTHONPATH=src python -m om_sampling.analysis.water_wire TRAJ --top PDB --a "sel:..." --b "sel:..." --radius R
        [--cutoff 0.35] [--angle 30] [--waters "sel:water element=O"] [--dt-ps X] [--stride 1] [--out wire.json]

Per frame: nodes = the atoms of A, the atoms of B (e.g. donor and acceptor oxygens) and the waters no farther than --radius (nm)
from the straight segment between the two centres. Two nodes are linked when they are within --cutoff (nm; 0.35 = the usual O-O
limit of a hydrogen bond, Luzar and Chandler 1996), and with --angle also a hydrogen of one of them must point to the other
(H-O...O <= angle, degrees; hydrogens from the topology's bonds, a water's from its residue).
  hops      links of the shortest chain from A to B (1 = direct contact, hops - 1 waters), null if not connected; ties: the shorter length
  gap       the smallest possible longest link over all chains (nm), by distance alone; connected without --angle <=> gap <= cutoff
  break_at  middle of that longest link along the axis, 0 = A, 1 = B, and its two atoms: where the wire is broken, or weakest
lifetime: stretches of connected frames (_traj.lifetime: cut-off stretches count with the time seen). A chain of short distances says
where water is, not that a proton moves along it. Times in ps with --dt-ps (spacing of the frames in the file), else frames of the
file. No conclusions are written.
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys

import numpy as np

from ._traj import centre, frames, lifetime, mic, runs, select, topology


def widest(D, src, dst):
    """(smallest possible longest link, that link (i, j)) between node sets src and dst; D = distances (inf: no link)"""
    n = len(D)
    best, link, done = np.full(n, np.inf), np.full((n, 2), -1), np.zeros(n, dtype=bool)
    best[src] = 0.0
    is_dst = np.zeros(n, dtype=bool)
    is_dst[dst] = True
    while True:
        c = int(np.argmin(np.where(done, np.inf, best)))
        if done[c] or not np.isfinite(best[c]):
            return np.inf, (-1, -1)
        if is_dst[c]:
            return float(best[c]), (int(link[c][0]), int(link[c][1]))
        done[c] = True
        v = np.maximum(best[c], D[c])
        m = ~done & (v < best)
        own = D[c] >= best[c]
        best[m] = v[m]
        link[m & own] = np.column_stack([np.full(n, c), np.arange(n)])[m & own]
        link[m & ~own] = link[c]


def shortest(D, ok, src, dst):
    """node list of the chain with the fewest links (then the smallest length), or None"""
    dst = set(int(d) for d in dst)
    cost, prev, heap = {int(s): (0, 0.0) for s in src}, {}, [(0, 0.0, int(s)) for s in src]
    heapq.heapify(heap)
    while heap:
        h, l, c = heapq.heappop(heap)
        if (h, l) > cost[c]:
            continue
        if c in dst:
            p = [c]
            while p[-1] in prev:
                p.append(prev[p[-1]])
            return p[::-1]
        for q in np.flatnonzero(ok[c]):
            w = (h + 1, l + float(D[c, q]))
            q = int(q)
            if w < cost.get(q, (np.inf, 0.0)):
                cost[q], prev[q] = w, c
                heapq.heappush(heap, (*w, q))
    return None


def frame(xa, xb, xw, box, radius, cutoff, hyd=None, angle=None) -> dict:
    """one frame; hyd(node index in A + B + W) -> hydrogen positions (n, 3); indices returned are in A + B + W"""
    a, na, nb = centre(xa, box), len(xa), len(xb)
    ab = mic(centre(xb, box) - a, box)
    L2 = float(ab @ ab)
    mid = a + 0.5 * ab
    rel = mic(np.vstack([xa, xb, xw]) - mid, box)
    s = (rel @ ab) / L2 + 0.5
    off = rel - (np.clip(s, 0.0, 1.0) - 0.5)[:, None] * ab
    keep = np.concatenate([np.arange(na + nb), na + nb + np.flatnonzero((off[na + nb:] ** 2).sum(1) <= radius * radius)])
    p = rel[keep]
    D = np.linalg.norm(mic((p[None] - p[:, None]).reshape(-1, 3), box), axis=1).reshape(len(p), len(p))
    np.fill_diagonal(D, np.inf)
    D[:na, :na] = np.inf
    D[na:na + nb, na:na + nb] = np.inf
    ok = D <= cutoff
    if angle is not None:
        lim = np.cos(np.radians(angle))
        for i, j in zip(*np.nonzero(np.triu(ok))):
            good = False
            for u, v in ((i, j), (j, i)):
                h = hyd(int(keep[u]))
                if len(h):
                    e, f = mic(h - (p[u] + mid), box), mic(p[v] - p[u], box)
                    good |= bool(((e @ f) >= lim * np.linalg.norm(e, axis=1) * np.linalg.norm(f)).any())
            ok[i, j] = ok[j, i] = good
    src, dst = np.arange(na), na + np.arange(nb)
    path = shortest(D, ok, src, dst)
    gap, (i, j) = widest(D, src, dst)
    return {"hops": None if path is None else len(path) - 1, "chain": None if path is None else [int(keep[k]) for k in path], "gap": gap,
            "break_at": float(0.5 * (s[keep[i]] + s[keep[j]])), "break_link": [int(keep[i]), int(keep[j])], "waters_near": len(keep) - na - nb}


def run(traj, top, a, b, radius, cutoff=0.35, angle=None, waters="sel:water element=O", dt_ps=None, stride=1) -> dict:
    t = topology(top)
    omm = t.to_openmm()
    A, B, W = select(a, omm), select(b, omm), select(waters, omm)
    if set(A) & set(B):
        raise ValueError("A and B share atoms")
    W = np.array([w for w in W if w not in set(A) | set(B)], dtype=int)
    heavy = np.concatenate([A, B, W])
    H = [[] for _ in heavy]
    if angle is not None:
        byatom = {}
        for x, y in t.bonds:
            for o, h in ((x, y), (y, x)):
                if h.element is not None and h.element.symbol == "H":
                    byatom.setdefault(o.index, []).append(h.index)
        for k, i in enumerate(heavy):
            at = t.atom(int(i))
            H[k] = byatom.get(int(i)) or ([h.index for h in at.residue.atoms if h.element is not None and h.element.symbol == "H"] if k >= len(A) + len(B) else [])
    flat = np.array([h for g in H for h in g], dtype=int)
    start = np.cumsum([0] + [len(g) for g in H]) + len(heavy)
    na, nb = len(A), len(B)
    rows = []
    for k, x, box in frames(traj, top, np.concatenate([heavy, flat]).astype(int), stride):
        r = frame(x[:na], x[na:na + nb], x[na + nb:len(heavy)], box, radius, cutoff, lambda i: x[start[i]:start[i + 1]], angle)
        r["chain"] = None if r["chain"] is None else [int(heavy[i]) for i in r["chain"]]
        r["break_link"] = [int(heavy[i]) for i in r["break_link"]]
        rows.append({"frame": k, **r})
    if not rows:
        raise ValueError(f"{traj}: no frames")
    dt = stride * (dt_ps or 1.0)
    on = np.array([r["hops"] is not None for r in rows])
    st = runs(on)
    hops = [r["hops"] for r in rows if r["hops"] is not None]
    broken = [r["break_at"] for r in rows if r["hops"] is None]
    return {"traj": str(traj), "frames": len(rows), "cutoff": cutoff, "angle": angle, "radius": radius, "time_unit": "ps" if dt_ps else "frames",
            "connected_fraction": float(on.mean()), "hops_histogram": {str(h): hops.count(h) for h in sorted(set(hops))},
            "gap_mean": float(np.mean([r["gap"] for r in rows])), "break_histogram_10": np.histogram(broken, bins=10, range=(0.0, 1.0))[0].tolist(),
            "lifetime": lifetime([b_ - a_ + 1 for a_, b_ in st], [a_ == 0 for a_, _ in st], [b_ == len(on) - 1 for _, b_ in st], dt), "per_frame": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--cutoff", type=float, default=0.35)
    ap.add_argument("--angle", type=float, default=None)
    ap.add_argument("--waters", default="sel:water element=O")
    ap.add_argument("--dt-ps", type=float, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = run(a.traj, a.top, a.a, a.b, a.radius, a.cutoff, a.angle, a.waters, a.dt_ps, a.stride)
    txt = json.dumps(r, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
        print(json.dumps({k: v for k, v in r.items() if k != "per_frame"}))
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
